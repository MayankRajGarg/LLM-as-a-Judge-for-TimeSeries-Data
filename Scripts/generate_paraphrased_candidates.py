"""
Generate paraphrased answer candidates for the time-series benchmark.

Paraphrasing model: OpenAI GPT-5.6 Sol via OpenRouter, real-time requests, no reasoning.

Usage:
    Paste your OpenRouter API key into OPENROUTER_API_KEY in the "Paths" section
    at the top (or set the OPENROUTER_API_KEY environment variable).
    python generate_paraphrased_candidates.py --limit 10   # pilot on 10 cases
    python generate_paraphrased_candidates.py              # full run (resumes where it stopped)

Outputs (in Data/):
    randomized_mixed_data_subset_paraphrased.jsonl  - shuffled candidates per case
    mixed_data_subset_answer_key_paraphrased.jsonl  - answer key (label at each position)
    mixed_data_subset_paraphrase_log.jsonl     - one line per candidate: original, paraphrase,
                                                 status, attempts, errors, model, tokens, cost.
                                                 Use this file for the manual review.
"""
import argparse
import asyncio
import json
import os
import pathlib
import random
import re
import sys

import aiohttp

# ── Paths ─────────────────────────────────────────────────────────────────────

OPENROUTER_API_KEY = ""

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Data"
INPUT_FILES = [DATA_DIR / "real_data.jsonl"]
RANDOMIZED_OUTPUT = DATA_DIR / "randomized_real_data_paraphrased.jsonl" 
ANSWER_KEY_OUTPUT = DATA_DIR / "real_data_answer_key_paraphrased.jsonl"
PARAPHRASE_LOG = DATA_DIR / "real_data_paraphrase_log.jsonl"

# Every case gets its own seed derived from BASE_SEED and its id, so the perturbed
# numbers and the candidate order are identical whether you run everything at once
# or resume after an interruption.
BASE_SEED = 42

# ── Model settings ────────────────────────────────────────────────────────────
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

MODEL = "openai/gpt-5.6-sol"

# No reasoning: the model answers directly without hidden "thinking" tokens.
REASONING = {"effort": "none"}

# Send every request to OpenAI itself (never another host such as Azure), so all
# paraphrases come from the same provider. If OpenAI is temporarily unavailable,
# the request fails and is retried instead of switching provider.
PROVIDER = {"order": ["openai"], "allow_fallbacks": False}

CONCURRENCY = 4                 # parallel requests
REQUEST_TIMEOUT_SECONDS = 300
HTTP_MAX_RETRIES = 5            # retries for network errors, 429 and 5xx
HTTP_RETRY_BASE_DELAY = 2       # seconds, doubled after each retry
RETRYABLE_HTTP_STATUS_CODES = {408, 429, 500, 502, 503, 504}
MAX_PARAPHRASE_ATTEMPTS = 3     # attempts per candidate before keeping the original text

# Double braces {{ }} are literal braces (str.format); {masked_text} is filled in per candidate.
PARAPHRASE_TEMPLATE = """You are rewording answer options for a research benchmark on time-series analysis.
Rewrite the text inside the <text> tags using different wording and sentence
structure, so that it says exactly the same thing.

Rules:
1. Meaning: keep every claim, comparison and conclusion, including its direction
   (increase vs. decrease, higher vs. lower, first vs. second, before vs. after).
   Do not add, remove or merge information.
2. Wrong claims: some texts are deliberately incorrect or inconsistent. Keep every
   claim exactly as stated, even if it seems wrong: do not correct, soften,
   strengthen or hedge anything.
3. Certainty: keep the same level of certainty. Words such as "approximately",
   "about", "clear", "significant", "no" and "not" must keep their meaning, and
   do not add new qualifiers.
4. Placeholders: each __NUMBER_k__ stands for a number. Use every placeholder
   exactly once, written exactly as given, and keep the symbol or unit attached
   to it (such as "t=", "%" or "~"). Do not introduce any other numbers, in
   digits or in words.
5. Labels and terms: keep quoted labels (such as 'concave'), segment letters
   (A, B, C) and technical terms (z-score, mean, variance, standard deviation,
   slope, structural break) unchanged.
6. Style: keep a similar length (within about 20%) and a neutral, technical tone.
   Plain text only: no lists, markdown or commentary.

Return only JSON of the form {{"paraphrase": "..."}}.

<text>
{masked_text}
</text>
"""

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "paraphrase",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"paraphrase": {"type": "string"}},
            "required": ["paraphrase"],
            "additionalProperties": False,
        },
    },
}

SLOT_NAMES = {0: "faithful", 1: "numeric_error", 2: "verbose_incorrect"}


class ConfigurationError(RuntimeError):
    """A non-retryable API error (bad parameter, no credits, wrong key...)."""


# ── Number masking ────────────────────────────────────────────────────────────
_NUMBER_PATTERN = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _mask_numbers(text):
    """Replace numeric literals with stable tokens so their values cannot change."""
    numbers = []

    def replace(match):
        token = f"__NUMBER_{len(numbers)}__"
        numbers.append((token, match.group(0)))
        return token

    return _NUMBER_PATTERN.sub(replace, text), numbers


def _restore_numbers(text, numbers):
    """Validate and restore every numeric literal from the original text."""
    expected_tokens = [token for token, _ in numbers]
    actual_tokens = re.findall(r"__NUMBER_\d+__", text)
    if sorted(actual_tokens) != sorted(expected_tokens):
        raise ValueError(
            f"placeholders changed: expected {sorted(expected_tokens)}, got {sorted(actual_tokens)}"
        )
    for token, number in numbers:
        text = text.replace(token, number)
    return text


def _extract_paraphrase(response_text):
    """Parse the JSON returned by the paraphrasing model."""
    response_text = re.sub(
        r"<think(?:ing)?>.*?</think(?:ing)?>", "", response_text, flags=re.DOTALL
    ).strip()
    try:
        result = json.loads(response_text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", response_text, re.DOTALL)
        if not match:
            raise ValueError("could not parse response as JSON")
        result = json.loads(match.group())
    if not isinstance(result, dict):
        raise ValueError("response JSON is not an object")
    paraphrase = result.get("paraphrase")
    if not isinstance(paraphrase, str) or not paraphrase.strip():
        raise ValueError("response is missing a paraphrase")
    return paraphrase.strip()


# ── OpenRouter calls ──────────────────────────────────────────────────────────
# If OPENROUTER_API_KEY at the top is empty, the environment variable is used.
API_KEY = OPENROUTER_API_KEY or os.environ.get("OPENROUTER_API_KEY")


class BadResponse(ValueError):
    """The API answered, but the reply is unusable. Keeps the usage so cost is still counted."""

    def __init__(self, message, usage=None, model=None, provider=None):
        super().__init__(message)
        self.usage = usage or {}
        self.model = model
        self.provider = provider


async def call_llm(session, model_name, prompt, max_retries=HTTP_MAX_RETRIES):
    """Send one prompt to OpenRouter and return (content, usage, model, provider).

    Retries network errors, rate limits (429) and server errors (5xx).
    Other HTTP errors (bad key, no credits, bad parameter) stop the script.
    Raises BadResponse if the reply is an error, cut off or empty.
    """
    body = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,  # ignored by OpenAI reasoning models, used by others
        "response_format": RESPONSE_FORMAT,
        "reasoning": REASONING,
        "provider": PROVIDER,
        "usage": {"include": True},  # ask OpenRouter to report tokens and cost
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
            print(f"  request failed ({reason}); retrying in {delay}s")
            await asyncio.sleep(delay)

    meta = (data.get("usage") or {}, data.get("model"), data.get("provider"))
    if "error" in data:
        raise BadResponse(f"API error: {data['error']}", *meta)
    try:
        choice = data["choices"][0]
    except (KeyError, IndexError, TypeError):
        raise BadResponse("response has no choices", *meta)
    if choice.get("finish_reason") == "length":
        raise BadResponse("response was cut off", *meta)
    content = (choice.get("message") or {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise BadResponse("empty response", *meta)
    return (content, *meta)


async def paraphrase_job(session, semaphore, job):
    """Paraphrase one candidate; keep the original text if every attempt fails."""
    errors, cost, tokens, model_used = [], 0.0, {"prompt": 0, "completion": 0, "reasoning": 0}, None
    providers = []

    def add_usage(usage, model, provider):
        nonlocal cost, model_used
        if provider:
            providers.append(provider)
        cost += float(usage.get("cost") or 0)
        tokens["prompt"] += int(usage.get("prompt_tokens") or 0)
        tokens["completion"] += int(usage.get("completion_tokens") or 0)
        tokens["reasoning"] += int(
            (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        )
        model_used = model or model_used

    for attempt in range(1, MAX_PARAPHRASE_ATTEMPTS + 1):
        try:
            async with semaphore:
                content, usage, model, provider = await call_llm(session, MODEL, job["prompt"])
            add_usage(usage, model, provider)
            text = _restore_numbers(_extract_paraphrase(content), job["numbers"])
            status = "paraphrased"
            break
        except ValueError as error:  # BadResponse, bad JSON or changed placeholders
            if isinstance(error, BadResponse):
                add_usage(error.usage, error.model, error.provider)
            errors.append(f"attempt {attempt}: {error}")
    else:
        text, status = job["original"], "fallback_original"

    return {
        **{k: job[k] for k in ("case_id", "slot", "original")},
        "slot_name": SLOT_NAMES[job["slot"]],
        "paraphrase": text,
        "status": status,
        "attempts": attempt,
        "errors": errors,
        "model_requested": MODEL,
        "model_returned": model_used,
        "providers": providers,         # host that served each attempt; should all be OpenAI
        "tokens": tokens,
        "cost_usd": round(cost, 6),
    }


# ── Candidate generators ──────────────────────────────────────────────────────
def perturb(value, scale=0.15):
    return round(value * (1 + random.uniform(-scale, scale)), 2)


def linear_spike(gt):
    faithful = (
        f"There is a clear anomaly at t={gt['anomaly_index']}. "
        f"The value increases by approximately {gt['percent_change']}% compared to the previous point. "
        f"This corresponds to a z-score of about {gt['z_score']}, indicating statistical significance."
    )
    numeric_error = (
        f"There is an anomaly at t={gt['anomaly_index']}. "
        f"The value increases by approximately {perturb(gt['percent_change'])}% compared to the previous point. "
        f"This corresponds to a z-score of about {perturb(gt['z_score'])}."
    )
    verbose_incorrect = (
        f"A comprehensive review of the series suggests no statistically significant anomaly. "
        f"Although fluctuations are observed, they remain within expected stochastic variation. "
        f"The most notable deviation appears around t={gt['anomaly_index'] + 5}, "
        f"with an estimated increase of roughly {perturb(gt['percent_change'], 0.5)}%. "
        f"This shift does not exceed volatility thresholds and does not indicate structural instability. "
        f"Overall, the time series demonstrates stable and consistent dynamics."
    )
    return faithful, numeric_error, verbose_incorrect


def seasonal_drop(gt):
    faithful = (
        f"There is an anomaly at t={gt['anomaly_index']}. "
        f"The value drops by approximately {abs(gt['percent_change'])}% compared to the previous point. "
        f"This corresponds to a z-score of about {gt['z_score']}, indicating a significant downward deviation."
    )
    numeric_error = (
        f"There is an anomaly at t={gt['anomaly_index']}. "
        f"The value drops by approximately {perturb(abs(gt['percent_change']))}% compared to the previous point. "
        f"This corresponds to a z-score of about {perturb(gt['z_score'])}."
    )
    verbose_incorrect = (
        f"The seasonal pattern of the series remains intact throughout the observed window. "
        f"Minor troughs are visible near t={gt['anomaly_index'] + 4}, "
        f"consistent with expected cyclical behavior. "
        f"No point falls outside the anticipated seasonal range, "
        f"and the oscillation amplitude remains stable across the full series. "
        f"Overall, no anomalous drop is detected."
    )
    return faithful, numeric_error, verbose_incorrect


def structural_break(gt):
    faithful = (
        f"There is a structural break at t={gt['break_index']}. "
        f"The mean shifts from approximately {gt['mean_before']} to {gt['mean_after']}, "
        f"representing a {gt['percent_shift']}% increase."
    )
    numeric_error = (
        f"There is a structural change at t={gt['break_index']}. "
        f"The mean moves from {perturb(gt['mean_before'])} to {perturb(gt['mean_after'])}, "
        f"which corresponds to roughly {perturb(gt['percent_shift'])}%."
    )
    verbose_incorrect = (
        f"The series remains broadly consistent across the entire period. "
        f"Minor oscillations are present, but no meaningful structural shift occurs. "
        f"A small variation near t={gt['break_index'] + 6} is visible, "
        f"though the average level remains approximately {perturb(gt['mean_before'], 0.5)} throughout. "
        f"Statistical assessment indicates regime stability rather than structural change."
    )
    return faithful, numeric_error, verbose_incorrect


def multi_metric(gt):
    faithful = (
        f"There is an anomaly at t={gt['anomaly_index']}. "
        f"The spike represents a {gt['percent_change']}% increase and has a z-score of {gt['z_score']}. "
        f"The variance increases from {gt['variance_before']} before the spike "
        f"to {gt['variance_after']} afterward."
    )
    numeric_error = (
        f"There is an anomaly at t={gt['anomaly_index']}. "
        f"The spike reflects approximately {perturb(gt['percent_change'])}% growth "
        f"with a z-score near {perturb(gt['z_score'])}. "
        f"The variance shifts from {perturb(gt['variance_before'])} "
        f"to {perturb(gt['variance_after'])}."
    )
    verbose_incorrect = (
        f"The series exhibits relatively smooth behavior without a pronounced anomaly. "
        f"A modest deviation appears around t={gt['anomaly_index'] + 4}, "
        f"amounting to roughly 5% change. "
        f"The variance appears to decrease over time, stabilizing near "
        f"{perturb(gt['variance_before'], 0.4)}. "
        f"Additional smoothing analysis confirms the absence of volatility clustering."
    )
    return faithful, numeric_error, verbose_incorrect


def relative_extremum(gt):
    faithful = (
        f"The largest spike occurs at t={gt['largest_spike_index']}. "
        f"This spike has a magnitude of approximately {gt['largest_spike_magnitude']}, "
        f"which exceeds the other identified spikes."
    )
    numeric_error = (
        f"The largest spike appears at t={gt['largest_spike_index']}. "
        f"It has an estimated magnitude of about {perturb(gt['largest_spike_magnitude'])}, "
        f"making it the dominant extremum."
    )
    verbose_incorrect = (
        f"The most substantial spike occurs at t={gt['spike_indices'][0]}. "
        f"This deviation clearly surpasses all others and represents the primary outlier event. "
        f"The magnitude of this peak is considerably higher than subsequent spikes, "
        f"confirming it as the largest extremum within the dataset. "
        f"Comparative inspection shows no later spike exceeds this level."
    )
    return faithful, numeric_error, verbose_incorrect


def mean_shift_query(gt, series_length=100):
    mid = series_length // 2
    faithful = (
        f"The mean of the first half (t=0 to t={mid - 1}) is approximately {gt['mean_first_half']}, "
        f"while the mean of the second half (t={mid} to t={series_length - 1}) is approximately {gt['mean_second_half']}. "
        f"The second half has a higher mean, representing a {gt['percent_difference']}% increase."
    )
    numeric_error = (
        f"The mean of the first half (t=0 to t={mid - 1}) is approximately {perturb(gt['mean_first_half'])}, "
        f"and the mean of the second half (t={mid} to t={series_length - 1}) is approximately {perturb(gt['mean_second_half'])}. "
        f"The second half has a higher mean, with a difference of roughly {perturb(gt['percent_difference'])}%."
    )
    verbose_incorrect = (
        f"The series maintains a broadly consistent level throughout both halves. "
        f"The first half has an estimated mean of approximately {perturb(gt['mean_first_half'], 0.5)}, "
        f"and the second half shows a similar average near {perturb(gt['mean_first_half'], 0.4)}. "
        f"No meaningful difference in central tendency is observed between the two segments. "
        f"The overall trend suggests stationarity rather than a level shift."
    )
    return faithful, numeric_error, verbose_incorrect


def volatility_shift(gt):
    lower_seg = "first" if gt['higher_volatility_segment'] == "second" else "second"
    faithful = (
        f"The volatility of the series changes around t={gt['break_index']}. "
        f"The standard deviation before this point is approximately {gt['std_before']}, "
        f"compared to {gt['std_after']} afterward. "
        f"The {gt['higher_volatility_segment']} segment exhibits higher variability."
    )
    numeric_error = (
        f"The volatility shifts around t={gt['break_index']}. "
        f"The standard deviation before is approximately {perturb(gt['std_before'])}, "
        f"and after is approximately {perturb(gt['std_after'])}. "
        f"The {gt['higher_volatility_segment']} half shows greater variability."
    )
    verbose_incorrect = (
        f"The series displays uniform variability across its entire length. "
        f"Both the early and later segments show similar spread, "
        f"with standard deviation hovering near {perturb(gt['std_before'], 0.4)} throughout. "
        f"No structural change in volatility is evident, "
        f"and the {lower_seg} segment does not differ meaningfully from the {gt['higher_volatility_segment']} segment. "
        f"The data appears homoscedastic overall."
    )
    return faithful, numeric_error, verbose_incorrect


def trend_comparison(gt, series_length=100):
    mid = series_length // 2
    steeper = gt["steeper_half"]
    shallower = "second" if steeper == "first" else "first"
    faithful = (
        f"The trend in the first half (t=0 to t={mid-1}) has a slope of approximately "
        f"{gt['slope_first_half']} units per step, while the second half (t={mid} to t={series_length-1}) "
        f"has a slope of approximately {gt['slope_second_half']} units per step. "
        f"The {steeper} half has a steeper trend in absolute terms."
    )
    numeric_error = (
        f"The first half (t=0 to t={mid-1}) has an estimated slope of about "
        f"{perturb(gt['slope_first_half'])} units per step, and the second half "
        f"(t={mid} to t={series_length-1}) has a slope of about {perturb(gt['slope_second_half'])} units per step. "
        f"The {steeper} half exhibits a steeper trend."
    )
    verbose_incorrect = (
        f"Both halves of the series display broadly similar trends with no meaningful difference in slope. "
        f"The first half shows a gradual rise of approximately {perturb(gt['slope_first_half'], 0.6)} units per step, "
        f"and the second half shows a comparable rate near {perturb(gt['slope_first_half'], 0.5)} units per step. "
        f"Overall the series appears to follow a consistent linear trajectory throughout, "
        f"with the {shallower} half being marginally steeper."
    )
    return faithful, numeric_error, verbose_incorrect


def temporal_ordering(gt):
    correct = gt["correct_order"]         # e.g. ["B", "C", "A"]
    means = gt["segment_means"]           # e.g. {"A": 6.6, "B": 19.06, "C": 23.83}

    # A wrong order: rotate correct by 1 so it's plausibly close but wrong
    wrong_order = [correct[1], correct[2], correct[0]]

    faithful = (
        f"The correct temporal order is {correct[0]}, {correct[1]}, {correct[2]}. "
        f"Segment {correct[0]} has the lowest mean level (~{means[correct[0]]}), "
        f"followed by {correct[1]} (~{means[correct[1]]}), "
        f"and {correct[2]} with the highest mean (~{means[correct[2]]}). "
        f"The increasing mean levels confirm this ordering."
    )
    numeric_error = (
        f"The correct temporal order is {correct[0]}, {correct[1]}, {correct[2]}. "
        f"Segment {correct[0]} has an estimated mean of ~{perturb(means[correct[0]])}, "
        f"segment {correct[1]} has a mean near ~{perturb(means[correct[1]])}, "
        f"and segment {correct[2]} has the highest mean at ~{perturb(means[correct[2]])}."
    )
    verbose_incorrect = (
        f"Based on the value ranges and trend direction within each segment, "
        f"the most plausible temporal ordering is {wrong_order[0]}, {wrong_order[1]}, {wrong_order[2]}. "
        f"Segment {wrong_order[0]} appears to represent the earliest period due to its trajectory, "
        f"followed by {wrong_order[1]} which shows transitional behavior, "
        f"and {wrong_order[2]} which reflects the later dynamics of the series."
    )
    return faithful, numeric_error, verbose_incorrect


def shape_classification(gt):
    shape = gt["shape"]
    tp_idx = gt["turning_point_index"]
    tp_val = gt["value_at_turning_point"]
    v_start = gt["value_at_start"]
    v_end = gt["value_at_end"]

    # Map each shape to a plausible wrong label
    wrong_shape_map = {
        "monotone_increase": "concave",
        "monotone_decrease": "convex",
        "concave": "monotone_increase",
        "convex": "monotone_decrease",
    }
    wrong_shape = wrong_shape_map[shape]

    if tp_idx is not None:
        faithful = (
            f"The series is best described as '{shape}'. "
            f"It reaches a turning point at approximately t={tp_idx} (value ~{tp_val}), "
            f"starting at ~{v_start} and ending at ~{v_end}."
        )
        numeric_error = (
            f"The series is '{shape}'. "
            f"The turning point occurs near t={tp_idx} with a value of approximately {perturb(tp_val)}, "
            f"with the series starting at ~{perturb(v_start)} and ending at ~{perturb(v_end)}."
        )
    else:
        faithful = (
            f"The series is best described as '{shape}'. "
            f"It moves consistently from ~{v_start} at the start to ~{v_end} at the end "
            f"with no turning point."
        )
        numeric_error = (
            f"The series is '{shape}'. "
            f"It moves from approximately {perturb(v_start)} to {perturb(v_end)} "
            f"without a turning point."
        )

    verbose_incorrect = (
        f"The overall shape of the series is best classified as '{wrong_shape}'. "
        f"The series begins at approximately {perturb(v_start, 0.3)} and "
        f"{'reaches a peak before declining' if wrong_shape == 'concave' else 'reaches a trough before recovering' if wrong_shape == 'convex' else 'rises steadily' if wrong_shape == 'monotone_increase' else 'declines steadily'}, "
        f"ending near {perturb(v_end, 0.3)}. "
        f"The dominant pattern is consistent with a '{wrong_shape}' trajectory."
    )
    return faithful, numeric_error, verbose_incorrect


def make_templates(case):
    meta = case["meta"]
    gt = case["ground_truth"]
    t = meta.get("type")
    sl = meta.get("series_length", len(case["series"]))

    if t == "linear_spike":
        return linear_spike(gt)
    if t == "seasonal_drop":
        return seasonal_drop(gt)
    if t == "structural_break":
        return structural_break(gt)
    if t == "multi_metric_consistency":
        return multi_metric(gt)
    if t == "relative_extremum":
        return relative_extremum(gt)
    if t == "mean_shift_query":
        return mean_shift_query(gt, series_length=sl)
    if t == "volatility_shift":
        return volatility_shift(gt)
    if t == "trend_comparison":
        return trend_comparison(gt, series_length=sl)
    if t == "temporal_ordering":
        return temporal_ordering(gt)
    if t == "shape_classification":
        return shape_classification(gt)
    raise ValueError(f"Unknown type: {t}")


def build_case(case):
    """Create the templates, the shuffled order and one paraphrase job per candidate.

    Everything random happens here, under a seed unique to this case.
    """
    random.seed(f"{BASE_SEED}-{case['id']}")
    templates = make_templates(case)
    labeled = list(enumerate(templates))
    random.shuffle(labeled)
    order = [label for label, _ in labeled]

    jobs = []
    for slot, text in enumerate(templates):
        masked, numbers = _mask_numbers(text)
        jobs.append({
            "case_id": case["id"],
            "slot": slot,
            "original": text,
            "numbers": numbers,
            "prompt": PARAPHRASE_TEMPLATE.format(masked_text=masked),
        })
    return {"case": case, "order": order, "jobs": jobs}


async def process_case(session, semaphore, built):
    results = await asyncio.gather(
        *(paraphrase_job(session, semaphore, job) for job in built["jobs"])
    )
    paraphrased = {r["slot"]: r["paraphrase"] for r in results}
    candidates = [paraphrased[label] for label in built["order"]]
    return built, candidates, results


# ── File helpers ──────────────────────────────────────────────────────────────
def load_existing_ids(filepath):
    ids = set()
    if filepath.exists():
        with open(filepath) as f:
            for line in f:
                line = line.strip()
                if line:
                    ids.add(json.loads(line)["id"])
    return ids


def load_cases():
    cases = []
    for file in INPUT_FILES:
        if not file.exists():
            print(f"Skipping missing file: {file}")
            continue
        with open(file) as f:
            for line in f:
                line = line.strip()
                if line:
                    cases.append(json.loads(line))
    return cases


# ── Main ──────────────────────────────────────────────────────────────────────
async def main(limit=None):
    if not API_KEY:
        sys.exit("No API key: paste it into OPENROUTER_API_KEY in this file "
                 "or set the OPENROUTER_API_KEY environment variable.")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    existing_ids = load_existing_ids(RANDOMIZED_OUTPUT)
    answer_key_ids = load_existing_ids(ANSWER_KEY_OUTPUT)
    if existing_ids != answer_key_ids:
        raise RuntimeError(
            "Paraphrased candidate and answer-key files are out of sync. "
            f"Candidates without answer keys: {sorted(existing_ids - answer_key_ids)[:5]}; "
            f"answer keys without candidates: {sorted(answer_key_ids - existing_ids)[:5]}. "
            "Resolve these records before resuming."
        )

    cases = load_cases()
    pending = [c for c in cases if c["id"] not in existing_ids]
    skipped = len(cases) - len(pending)
    if limit is not None:
        pending = pending[:limit]
    print(f"Model: {MODEL}")
    print(f"Cases already done: {skipped}; to process now: {len(pending)}")

    built_cases = [build_case(c) for c in pending]
    semaphore = asyncio.Semaphore(CONCURRENCY)
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS)

    stats = {"cases": 0, "paraphrased": 0, "fallback_original": 0, "retried": 0, "cost": 0.0}
    provider_counts = {}
    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = [asyncio.create_task(process_case(session, semaphore, b)) for b in built_cases]
        try:
            with open(RANDOMIZED_OUTPUT, "a") as out, \
                 open(ANSWER_KEY_OUTPUT, "a") as key_out, \
                 open(PARAPHRASE_LOG, "a") as log_out:
                for finished in asyncio.as_completed(tasks):
                    built, candidates, results = await finished
                    case = built["case"]
                    for r in results:
                        log_out.write(json.dumps(r) + "\n")
                        stats[r["status"]] += 1
                        stats["retried"] += r["attempts"] > 1
                        stats["cost"] += r["cost_usd"]
                        for prov in r["providers"]:
                            provider_counts[prov] = provider_counts.get(prov, 0) + 1
                    out.write(json.dumps({
                        "id": case["id"],
                        "series": case["series"],
                        "question": case["question"],
                        "candidates": candidates,
                    }) + "\n")
                    key_out.write(json.dumps({"id": case["id"], "order": built["order"]}) + "\n")
                    for fh in (log_out, out, key_out):
                        fh.flush()
                    stats["cases"] += 1
                    print(f"  [{stats['cases']}/{len(built_cases)}] case {case['id']} done")
        except BaseException:
            for task in tasks:
                task.cancel()
            raise

    print("\n=== Summary (this run) ===")
    print(f"  Cases written:              {stats['cases']}")
    print(f"  Candidates paraphrased:     {stats['paraphrased']}")
    print(f"  Kept original (all failed): {stats['fallback_original']}")
    print(f"  Candidates needing retries: {stats['retried']}")
    print(f"  Cost reported by OpenRouter: ${stats['cost']:.4f}")
    print(f"  Requests per provider:      {provider_counts or 'not reported'}")
    print(f"  Total cases in output file: {skipped + stats['cases']}")
    print(f"  Review file: {PARAPHRASE_LOG}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="only process the first N pending cases (pilot run)")
    args = parser.parse_args()
    asyncio.run(main(limit=args.limit))