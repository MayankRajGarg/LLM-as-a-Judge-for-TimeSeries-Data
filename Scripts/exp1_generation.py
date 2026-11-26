import argparse
import json
import re
import asyncio
import aiohttp
import pathlib

API_KEY   = ""   # paste your OpenRouter API key here
DATA_FILE = "Data/mixed_data_subset.jsonl"

# ── OpenRouter call settings (same as the other experiment scripts) ───────────
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
REQUEST_TIMEOUT_SECONDS = 300
HTTP_MAX_RETRIES = 5            # retries for network errors, 429 and 5xx
HTTP_RETRY_BASE_DELAY = 2       # seconds, doubled after each retry
RETRYABLE_HTTP_STATUS_CODES = {408, 429, 500, 502, 503, 504}

# Reasoning off: models answer directly, without hidden "thinking" tokens.
# REASONING = {"effort": "none"}

# Results file for each model: <output_file_location><EXPERIMENT_NAME>.jsonl
EXPERIMENT_NAME = "Experiment_1"

# Models and the folder their file goes in (keep the trailing "/").
# Leave exactly one line uncommented: that is the model this run uses.
MODELS = [
    #{"model": "openai/gpt-6.2-sol",             "output_file_location": "Results/GPT6.2Sol/",     "max_series_len": None},
    #{"model": "anthropic/claude-haiku-5.5",     "output_file_location": "Results/Haiku5.5/",      "max_series_len": None},
    #{"model": "anthropic/claude-sonnet-5.5",    "output_file_location": "Results/Sonnet5.5/",     "max_series_len": None},
    #{"model": "anthropic/claude-opus-5.5",      "output_file_location": "Results/Opus5.5/",       "max_series_len": None},
    #{"model": "deepseek/deepseek-v4-pro-0813",  "output_file_location": "Results/DeepSeekV4Pro/", "max_series_len": None},
]

for _cfg in MODELS:
    _cfg["output_file"] = _cfg["output_file_location"] + EXPERIMENT_NAME + ".jsonl"

# Max total concurrent requests across ALL models (tune to stay within rate limits)
CONCURRENCY = 15

GENERATE_TEMPLATE = """You are an expert analyst of time-series data.
You will receive:
- A time series (index: value pairs)
- A question about the time series

Your goal: write a concise explanation that directly answers the question.

PHASE 1 — UNDERSTAND THE QUESTION
Identify what the question is asking for:
- Anomaly / spike detection (sudden temporary deviation)
- Regime shift (sustained step change in level)
- Trend (gradual increase or decrease over many steps)
- Volatility change (increase or decrease in variance)
- Extreme value (maximum or minimum)
- Percentage or magnitude of change between specific points
- General behavior description

PHASE 2 — ANALYZE THE TIME SERIES
Inspect the data carefully to find evidence relevant to the question.
For percentage changes: compute manually as ((new - old) / |old|) × 100.
For anomalies: identify the exact index t and verify the value deviates sharply and returns afterward.
For regime shifts: identify where the mean level changes and stays changed.
For trends: assess direction and approximate rate across the full series.

PHASE 3 — WRITE THE EXPLANATION
Write a single concise explanation that:
- Directly answers the question
- References the specific time index and values from the data
- Includes any relevant numeric quantities (percentage change, magnitude, etc.)
- Does not introduce claims not supported by the data

Return ONLY valid JSON. No extra text. No markdown fences.
{"explanation": "your explanation here"}
"""

def format_series(series, precision=2):
    return ", ".join(f"{p['t']}:{round(p['value'], precision)}" for p in series)

def build_prompt(entry):
    return (
        GENERATE_TEMPLATE
        + "\n\n"
        + f"Time Series:\n{format_series(entry['series'])}\n\n"
        + f"Question:\n{entry['question']}\n"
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
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                # Clean up unescaped control characters and retry
                cleaned = re.sub(r'[\x00-\x1f\x7f]', ' ', match.group())
                return json.loads(cleaned)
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

# File write lock per output path so concurrent tasks don't interleave writes
_file_locks: dict[str, asyncio.Lock] = {}

def get_file_lock(filepath: str) -> asyncio.Lock:
    if filepath not in _file_locks:
        _file_locks[filepath] = asyncio.Lock()
    return _file_locks[filepath]

async def process_entry(session, entry, model_cfg, semaphore, counters):
    model_name  = model_cfg["model"]
    output_file = model_cfg["output_file"]
    entry_id    = entry["id"]

    async with semaphore:
        try:
            raw_output = await call_llm(session, model_name, build_prompt(entry))
        except Exception as e:
            print(f"[{model_name}] HTTP error on {entry_id}: {e}")
            return

        try:
            result = extract_json(raw_output)
        except Exception:
            print(f"[{model_name}] Failed to parse JSON for {entry_id}. Raw: {raw_output[:200]}")
            return

        explanation = result.get("explanation")
        if not explanation:
            print(f"[{model_name}] Missing explanation for {entry_id}")
            return

        record = json.dumps({
            "id":          entry_id,
            "model":       model_name,
            "question":    entry["question"],
            "explanation": explanation,
        }) + "\n"

        async with get_file_lock(output_file):
            with open(output_file, "a") as out:
                out.write(record)

        counters[model_name] += 1
        print(f"[{model_name}] [{counters[model_name]}] Processed {entry_id}")

async def run_model(session, model_cfg, entries, counters, semaphore):
    model_name     = model_cfg["model"]
    output_file    = model_cfg["output_file"]
    max_series_len = model_cfg["max_series_len"]

    pathlib.Path(output_file).parent.mkdir(parents=True, exist_ok=True)

    done_ids = load_done_ids(output_file)
    print(f"[{model_name}] Resuming — {len(done_ids)} entries already done.")
    counters[model_name] = len(done_ids)

    # Filter to only entries this model still needs to process
    pending = []
    skipped = 0
    for entry in entries:
        if entry["id"] in done_ids:
            continue
        if max_series_len is not None and len(entry["series"]) > max_series_len:
            skipped += 1
            continue
        pending.append(entry)

    if skipped:
        print(f"[{model_name}] Skipped {skipped} entries exceeding max series length {max_series_len}.")
    print(f"[{model_name}] {len(pending)} entries to process.")

    tasks = [
        process_entry(session, entry, model_cfg, semaphore, counters)
        for entry in pending
    ]
    await asyncio.gather(*tasks)

async def main(limit=None):
    if not API_KEY:
        raise SystemExit("Paste your OpenRouter API key into API_KEY at the top of this file.")

    with open(DATA_FILE) as f:
        entries = [json.loads(l) for l in f if l.strip()]

    print(f"Loaded {len(entries)} entries from {DATA_FILE}.\n")
    if limit is not None:
        entries = entries[:limit]
        print(f"Test run: limited to the first {len(entries)} entries.\n")

    counters = {}
    # One shared pool — when a model finishes early its slots flow to remaining models
    semaphore = asyncio.Semaphore(CONCURRENCY)

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS)
    ) as session:
        # All models share one semaphore pool — freed slots flow to whichever model still has work
        await asyncio.gather(*[
            run_model(session, model_cfg, entries, counters, semaphore)
            for model_cfg in MODELS
        ])

    print("\n=== Final counts ===")
    for model_cfg in MODELS:
        name = model_cfg["model"]
        print(f"  {name}: {counters.get(name, 0)} total explanations")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only use the first N entries (test run)")
    args = parser.parse_args()
    asyncio.run(main(limit=args.limit))