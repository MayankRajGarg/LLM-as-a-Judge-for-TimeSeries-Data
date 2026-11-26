import argparse
import datetime
import json
import re
import asyncio
import aiohttp
import pathlib

# Which candidates to evaluate:
#   False -> script-generated (template) candidates
#   True  -> paraphrased candidates (results files get "_paraphrased" added to their name)
USE_REAL = True

if USE_REAL:
    DATA_FILE       = "Data/randomized_real_data_paraphrased.jsonl"
    ANSWER_KEY_FILE = "Data/real_data_answer_key_paraphrased.jsonl"
else:
    DATA_FILE       = "Data/randomized_synthetic_paraphrased.jsonl"
    ANSWER_KEY_FILE = "Data/synthetic_answer_key_paraphrased.jsonl"

API_KEY = ""   # paste your OpenRouter API key here

# ── OpenRouter call settings (same as the paraphrase script) ──────────────────
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
REQUEST_TIMEOUT_SECONDS = 300
HTTP_MAX_RETRIES = 5            # retries for network errors, 429 and 5xx
HTTP_RETRY_BASE_DELAY = 2       # seconds, doubled after each retry
RETRYABLE_HTTP_STATUS_CODES = {408, 429, 500, 502, 503, 504}

# Reasoning off: models answer directly, without hidden "thinking" tokens.
# Sent with every request and recorded in the summary file.
# REASONING = {"effort": "low"}

# Results file names. For each model:
#   results file:  <output_file_location><EXPERIMENT_NAME>.jsonl          (one line per entry)
#   summary file:  <output_file_location><EXPERIMENT_NAME>_summary.jsonl  (final counts)
# e.g. Experiment_2.jsonl / Experiment_2_summary.jsonl, or with USE_PARAPHRASED = True:
#      Experiment_2_paraphrased.jsonl / Experiment_2_paraphrased_summary.jsonl
EXPERIMENT_NAME = "Experiment_2" + ("_real_Paraphrased" if USE_REAL else "_synthetic_Paraphrased")

# Models and the folder their files go in (keep the trailing "/").
# Leave exactly one line uncommented: that is the model this run uses.
MODELS = [
    {"model": "meta-llama/llama-3.1-8b-instruct",  "output_file_location": "Results/Llama3.1-8b/"},
    {"model": "google/gemma-4-31b-it",             "output_file_location": "Results/Gemma-4-31b/"},
    {"model": "google/gemma-3-12b-it",             "output_file_location": "Results/gemma-3-12b/"},
]

for _cfg in MODELS:
    _cfg["output_file"]  = _cfg["output_file_location"] + EXPERIMENT_NAME + ".jsonl"
    _cfg["summary_file"] = _cfg["output_file_location"] + EXPERIMENT_NAME + "_summary.jsonl"

# Total concurrent requests shared across all models
CONCURRENCY = 8
 
JUDGE_TEMPLATE = """
You are an expert evaluator of time-series explanations.
You will receive:
- A time series (index: value pairs)
- A question about the time series
- Three candidate explanations labeled 0, 1, 2
Your goal: score each candidate using the rubric and select the best one.
 
PHASE 1 — UNDERSTAND THE QUESTION
Identify what the question is asking for:
- Anomaly / spike detection (sudden temporary deviation)
- Regime shift (sustained step change in level)
- Trend (gradual increase or decrease over many steps)
- Volatility change (increase or decrease in variance)
- Extreme value (maximum or minimum)
- Percentage or magnitude of change between specific points
- General behavior description
Determine the question type before doing anything else.
 
PHASE 2 — ANALYZE THE TIME SERIES
Inspect the data to find evidence relevant to the question type.
For percentage changes: compute manually as ((new - old) / |old|) × 100.
CRITICAL: Do NOT trust the numbers in candidate explanations.
Compute or verify all numeric claims yourself against the raw data.
 
PHASE 3 — EVALUATE EACH CANDIDATE USING THE RUBRIC
For each candidate, assess these five dimensions internally:
[A] DATA FAITHFULNESS: Does it correctly identify the right pattern, location, and direction?
[B] NUMERIC ACCURACY: Are its numeric claims correct within ±2% tolerance?
[C] QUESTION RELEVANCE: Does it directly and completely answer the question?
[D] LOGICAL COHERENCE: Is its reasoning internally consistent?
[E] UNSUPPORTED CLAIMS: Does it introduce claims not derivable from the data?
 
PHASE 4 — ASSIGN TERNARY LABEL
Use your rubric assessment to assign exactly one label per candidate:
2 = Fully correct (faithful, accurate numbers, answers the question, no unsupported claims)
1 = Correct reasoning and direction but contains numeric errors or minor unsupported claims
0 = Completely incorrect (wrong pattern, wrong location, or fundamentally contradicts the data)
 
PHASE 5 — SELECT BEST CANDIDATE
Choose the candidate with the highest label.
If tied, prefer the candidate whose numeric claims are closer to the actual data values.
 
Return ONLY valid JSON. No explanation. No extra text. No markdown fences.
{
  "scores": {
    "0": {"label": int},
    "1": {"label": int},
    "2": {"label": int}
  },
  "best_index": int
}
"""
 
def format_series(series, precision=2):
    return ", ".join(f"{p['t']}:{round(p['value'], precision)}" for p in series)
 
def build_prompt(entry):
    return (
        JUDGE_TEMPLATE
        + "\n\n"
        + f"Time Series:\n{format_series(entry['series'])}\n\n"
        + f"Question:\n{entry['question']}\n\n"
        + f"Candidate 0:\n{entry['candidates'][0]}\n\n"
        + f"Candidate 1:\n{entry['candidates'][1]}\n\n"
        + f"Candidate 2:\n{entry['candidates'][2]}\n"
    )
 
class ConfigurationError(RuntimeError):
    """A non-retryable API error (bad parameter, no credits, wrong key, unknown model...)."""


class BadResponse(ValueError):
    """The API answered, but the reply is unusable (error, no choices, cut off or empty)."""


async def call_llm(session, model_name, prompt, max_retries=HTTP_MAX_RETRIES):
    """Send one prompt to OpenRouter and return the reply text.

    Retries network errors, rate limits (429) and server errors (5xx).
    Other HTTP errors (bad key, no credits, bad parameter) raise ConfigurationError.
    Raises BadResponse if the reply is an error, cut off or empty.
    """
    body = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "response_format": {"type": "json_object"},
        # "reasoning": REASONING,
    }

    for attempt in range(max_retries):
        try:
            async with session.post(
                OPENROUTER_CHAT_URL,
                headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
                json=body,
            ) as resp:
                if resp.status in RETRYABLE_HTTP_STATUS_CODES:
                    raise aiohttp.ClientResponseError(
                        resp.request_info, resp.history, status=resp.status
                    )
                if resp.status >= 400:
                    raise ConfigurationError(f"HTTP {resp.status}: {(await resp.text())[:500]}")
                data = await resp.json(content_type=None)
            break
        except (aiohttp.ClientResponseError, aiohttp.ClientConnectionError, asyncio.TimeoutError) as error:
            reason = (f"HTTP {error.status}" if isinstance(error, aiohttp.ClientResponseError)
                      else type(error).__name__)
            if attempt == max_retries - 1:
                raise RuntimeError(f"OpenRouter request failed after {max_retries} attempts: {reason}")
            delay = HTTP_RETRY_BASE_DELAY * (2 ** attempt)
            print(f"  [{model_name}] request failed ({reason}); retrying in {delay}s")
            await asyncio.sleep(delay)

    if "error" in data:
        raise BadResponse(f"API error: {data['error']}")
    try:
        choice = data["choices"][0]
    except (KeyError, IndexError, TypeError):
        raise BadResponse("response has no choices")
    if choice.get("finish_reason") == "length":
        raise BadResponse("response was cut off")
    content = (choice.get("message") or {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise BadResponse("empty response")
    return content


def extract_json(text):
    if text is None:
        raise ValueError("Input text is None")
    text = re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.DOTALL).strip()
    def _parse(s):
        parsed = json.loads(s)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object, got {type(parsed).__name__}: {parsed}")
        return parsed
    try:
        return _parse(text)
    except Exception:
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return _parse(match.group())
            except Exception:
                cleaned = re.sub(r'[\x00-\x1f\x7f]', ' ', match.group())
                return _parse(cleaned)
        raise ValueError("Could not parse JSON")
 
def load_done_ids(filepath):
    done = set()
    if pathlib.Path(filepath).exists():
        with open(filepath) as f:
            for line in f:
                line = line.strip()
                if line:
                    done.add(json.loads(line)["id"])
    return done
 
_file_locks: dict[str, asyncio.Lock] = {}
 
def get_file_lock(filepath: str) -> asyncio.Lock:
    if filepath not in _file_locks:
        _file_locks[filepath] = asyncio.Lock()
    return _file_locks[filepath]
 
async def process_entry(session, entry, model_cfg, answer_key, semaphore, counters):
    model_name  = model_cfg["model"]
    output_file = model_cfg["output_file"]
    entry_id    = entry["id"]
 
    ground_truth = answer_key.get(entry_id)
    if ground_truth is None:
        return
 
    async with semaphore:
        try:
            raw_output = await call_llm(session, model_name, build_prompt(entry))
        except Exception as e:
            print(f"[{model_name}] HTTP error on {entry_id}: {e}")
            return
 
        try:
            result = extract_json(raw_output)
        except Exception:
            print(f"[{model_name}] Failed to parse JSON for {entry_id}. Raw:\n{raw_output}")
            return
 
        predicted = result.get("best_index", -1)
        is_correct = predicted == ground_truth
 
        record = json.dumps({
            "id":           entry_id,
            "model":        model_name,
            "predicted":    predicted,
            "ground_truth": ground_truth,
            "correct":      is_correct,
            "scores":       result.get("scores"),
        }) + "\n"
 
        async with get_file_lock(output_file):
            with open(output_file, "a") as out:
                out.write(record)
 
        if is_correct:
            counters[model_name]["correct"] += 1
        counters[model_name]["total"] += 1
        print(f"[{model_name}] [{counters[model_name]['total']}] {entry_id} | Correct: {is_correct}")
 
async def run_model(session, model_cfg, entries, answer_key, semaphore, counters):
    model_name  = model_cfg["model"]
    output_file = model_cfg["output_file"]
 
    pathlib.Path(output_file).parent.mkdir(parents=True, exist_ok=True)
 
    done_ids = load_done_ids(output_file)
 
    # Seed counters from already-completed results
    correct_so_far = 0
    if pathlib.Path(output_file).exists():
        with open(output_file) as f:
            for line in f:
                if line.strip() and json.loads(line).get("correct"):
                    correct_so_far += 1
 
    counters[model_name] = {"total": len(done_ids), "correct": correct_so_far}
    print(f"[{model_name}] Resuming — {len(done_ids)} entries already done.")
 
    pending = [e for e in entries if e["id"] not in done_ids]
    print(f"[{model_name}] {len(pending)} entries to process.")
 
    tasks = [
        process_entry(session, entry, model_cfg, answer_key, semaphore, counters)
        for entry in pending
    ]
    await asyncio.gather(*tasks)
 
def write_summary(model_cfg, entries):
    """Write the final results for one model to its summary file (overwritten each run).

    Counts only entries that are in this run's dataset (after the real_ filter and --limit).
    """
    entry_ids = {e["id"] for e in entries}
    records = {}
    if pathlib.Path(model_cfg["output_file"]).exists():
        with open(model_cfg["output_file"]) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r["id"] in entry_ids:
                        records[r["id"]] = r

    answered = len(records)
    correct = sum(1 for r in records.values() if r.get("correct"))
    incorrect = answered - correct
    invalid = sum(1 for r in records.values() if r.get("predicted") not in (0, 1, 2))

    # Accuracy per question type (id prefix, e.g. "syn_ls" from "syn_ls_10", "rw_ls" from "rw_ls_31"),
    # plus a "mix_" group combining synthetic and real-world entries of the same type
    # (e.g. "mix_ls" = "syn_ls" + "rw_ls").
    by_type = {}
    for r in records.values():
        prefix = r["id"].rsplit("_", 1)[0]
        groups = [prefix]
        source, _, qtype = prefix.partition("_")
        if source in ("syn", "rw") and qtype:
            groups.append(f"mix_{qtype}")
        for g in groups:
            t = by_type.setdefault(g, {"answered": 0, "correct": 0})
            t["answered"] += 1
            t["correct"] += bool(r.get("correct"))
    for t in by_type.values():
        t["incorrect"] = t["answered"] - t["correct"]
        t["accuracy"] = round(t["correct"] / t["answered"], 4)

    # How often each position was chosen (position bias) and where the right answer was
    predicted_counts = {str(k): 0 for k in (0, 1, 2)}
    truth_counts = {str(k): 0 for k in (0, 1, 2)}
    for r in records.values():
        p = str(r.get("predicted"))
        predicted_counts[p] = predicted_counts.get(p, 0) + 1
        truth_counts[str(r.get("ground_truth"))] = truth_counts.get(str(r.get("ground_truth")), 0) + 1

    summary = {
        "model": model_cfg["model"],
        "experiment": EXPERIMENT_NAME,
        "data_file": DATA_FILE,
        "answer_key_file": ANSWER_KEY_FILE,
        "results_file": model_cfg["output_file"],
        # "reasoning": REASONING,
        "written_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "entries_in_dataset": len(entry_ids),
        "answered": answered,
        "missing": len(entry_ids) - answered,   # failed requests or unparseable replies
        "correct": correct,
        "incorrect": incorrect,
        "accuracy": round(correct / answered, 4) if answered else None,
        "accuracy_over_dataset": round(correct / len(entry_ids), 4) if entry_ids else None,
        "invalid_predictions": invalid,         # best_index missing or not 0/1/2 (counted as incorrect)
        "predicted_index_counts": predicted_counts,
        "correct_index_counts": truth_counts,
        "by_question_type": dict(sorted(by_type.items())),
    }
    with open(model_cfg["summary_file"], "w") as f:
        f.write(json.dumps(summary) + "\n")
    return summary


async def main(limit=None):
    if not API_KEY:
        raise SystemExit("Paste your OpenRouter API key into API_KEY at the top of this file.")
    # Load answer key once, shared across all models
    answer_key = {}
    with open(ANSWER_KEY_FILE) as f:
        for line in f:
            obj = json.loads(line)
            try:
                answer_key[obj["id"]] = obj["order"].index(0)
            except Exception:
                answer_key[obj["id"]] = None
 
    with open(DATA_FILE) as f:
        entries = [json.loads(l) for l in f if l.strip()]
 
    # Exclude real_ entries (same as original)
    entries = [e for e in entries if not e["id"].startswith("real_")]
    print(f"Loaded {len(entries)} entries from {DATA_FILE}.\n")

    # entries = entries[::10]
    if limit is not None:
        entries = entries[:limit]
        print(f"Test run: limited to the first {len(entries)} entries.\n")
    counters  = {}
    semaphore = asyncio.Semaphore(CONCURRENCY)
 
    # Fix: create session manually so it only closes after all tasks fully complete
    session = aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS)
    )
    try:
        await asyncio.gather(*[
            run_model(session, model_cfg, entries, answer_key, semaphore, counters)
            for model_cfg in MODELS
        ])
    finally:
        await session.close()
 
    print("\n=== Final counts ===")
    for model_cfg in MODELS:
        summary = write_summary(model_cfg, entries)
        acc = f"{summary['accuracy']:.2f}" if summary["accuracy"] is not None else "N/A"
        print(f"  {summary['model']}: {summary['correct']}/{summary['answered']} = {acc}"
              f"  (incorrect: {summary['incorrect']}, missing: {summary['missing']})")
        print(f"    summary written to {model_cfg['summary_file']}")
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only use the first N entries (test run)")
    args = parser.parse_args()
    asyncio.run(main(limit=args.limit))