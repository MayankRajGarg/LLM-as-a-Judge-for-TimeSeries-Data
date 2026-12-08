# TSQueryBench

**Can an LLM judge a time-series explanation better than it can write one?**

TSQueryBench is a benchmark of 1,300 time series (500 synthetic, 800 real S&P 500 stock series) built to test LLMs on two jobs:

1. **Writing:** explain a time series in answer to a question (*"Is there an anomaly? If yes, identify when and quantify the change."*).
2. **Judging:** evaluate explanations written by someone else, either by ranking three candidates or by grading a single one.

Every series comes with ground truth computed by fixed rules, so every explanation can be checked number by number. The judges see only the raw series, the question and the candidate explanations. There is no reference answer and no few-shot examples.

This repository contains the data, the code to build the benchmark, the experiment scripts and all model outputs. It accompanies the blog post *LLMs Talk Big, But Judge Well*.

---

## Key findings

- **Models judge far better than they write.** On real stock data, models wrote a fully correct explanation only **4–19%** of the time, but picked the correct explanation out of three **52–80%** of the time (chance is 33%).
- **Rewording barely matters.** Paraphrasing the candidate explanations changed ranking accuracy by at most a few points for the frontier models, so the judges are reading the numbers, not the template wording.
- **Real data hurts grading more than picking.** Moving from synthetic to real series lowered ranking accuracy by about 6 points on average, but lowered single-answer grading by about 20 points.

---

## The benchmark

### Query types

Each series is paired with one of 10 question types:

| | | |
|---|---|---|
| linear spike | structural break | seasonal drop |
| multi-metric consistency | relative extremum | mean shift |
| volatility shift | trend comparison | temporal ordering |
| shape classification | | |

Series come in four lengths: 100, 200, 300 and 500 points.

### Candidate explanations

For every series we build three candidate explanations from the ground truth:

| Candidate | What it is |
|---|---|
| **Correct** | Uses the exact ground-truth figures (e.g. *up 451.5%*). |
| **Marginally incorrect** | Right idea, but each figure nudged up or down slightly (e.g. *up 470.4%*). |
| **Incorrect** | Confidently wrong: claims nothing happened, puts the event at the wrong time, or gets the direction wrong. |

Candidates are first built from templates. Each one is then **paraphrased** by an LLM, and code checks that every number in the paraphrase matches the original, so judges cannot rely on recognising template sentences. Candidate order is shuffled for every series to avoid position bias.

### Experiments

| # | Task | Script | What the model does |
|---|---|---|---|
| 1 | **Writing** | `Scripts/exp1_generation.py` | Writes its own explanation; humans check every number against the ground truth. |
| 2 | **Ranking** | `Scripts/exp2_ranking.py` | Sees all three candidates and ranks them from most to least correct. |
| 3 | **Scoring** | `Scripts/exp3_scoring.py` | Sees one candidate and labels it correct, partially correct or incorrect. |

Judges in experiments 2 and 3 follow a short rubric: does the explanation match the data, are the figures correct, does it answer the question, is it logical, and does it invent information. All experiments are zero-shot with structured JSON output.

### Models

| Group | Models | Data |
|---|---|---|
| Open models | LLaMA-3.1 8B, Gemma-3 12B, Gemma-4 31B | Full benchmark (500 synthetic + 800 real) |
| Frontier models | GPT-6.2 Sol, Claude Haiku 5.5, DeepSeek-V4-Pro | 260-series subset (100 synthetic + 160 real), same split by query type and length |

All models are called through [OpenRouter](https://openrouter.ai) with reasoning turned off.

---

## Repository structure

```
.
├── Data/
│   ├── synthetic.jsonl                              # 500 synthetic series + ground truth
│   ├── real_data.jsonl                              # 800 real S&P 500 series + ground truth
│   ├── randomized_synthetic_paraphrased.jsonl       # shuffled paraphrased candidates (synthetic)
│   ├── randomized_real_data_paraphrased.jsonl       # shuffled paraphrased candidates (real)
│   ├── synthetic_answer_key_paraphrased.jsonl       # which position holds which candidate
│   ├── real_data_answer_key_paraphrased.jsonl
│   ├── synthetic_paraphrase_log.jsonl               # original vs paraphrase for every candidate
│   └── real_data_paraphrase_log.jsonl
├── Results/
│   ├── Results_for_Complete_Data/                   # open models on the full benchmark
│   │   └── <model>/Experiment_{2,3}_{synthetic,real}_Paraphrased[_summary].jsonl
│   └── Results_on_Subset/                           # all six models on the 260-series subset
│       └── <model>/Experiment_{1,2,3}[_paraphrased][_summary].jsonl
├── Scripts/
│   ├── synthetic_data.py                            # generate the synthetic series
│   ├── RealDataCollection.ipynb                     # collect and label the real S&P 500 series
│   ├── realDataSeparate/                            # per-query-type real datasets + combine script
│   ├── generate_candidates.py                       # build the three template candidates
│   ├── generate_paraphrased_candidates.py           # paraphrase candidates and verify numbers
│   ├── exp1_generation.py                           # Experiment 1: writing
│   ├── exp2_ranking.py                              # Experiment 2: ranking
│   ├── exp3_scoring.py                              # Experiment 3: scoring
│   ├── exp4_multianomaly.py                         # extra: multi-anomaly detection
│   ├── multianomaly_synthetic_data.py               # data for the multi-anomaly experiment
│   └── e1_eval_helper.py, e2_eval_helper.py         # helpers for analysing results
├── Utils/
│   └── stats.py                                     # percent change, z-score, slope
├── requirements.txt
└── LICENSE
```

Each `*_summary.jsonl` file holds the final accuracy counts for one model and one experiment.

---

## Setup

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
```

The real-data notebook needs a few extra packages:

```bash
pip install pandas yfinance matplotlib scikit-learn statsmodels ruptures
```

The experiment and paraphrasing scripts call models through OpenRouter. Paste your OpenRouter API key into the `API_KEY` variable at the top of each script. `generate_paraphrased_candidates.py` also reads the `OPENROUTER_API_KEY` environment variable.

---

## Reproducing the results

Run every script from the repository root, because paths such as `Data/...` are relative to it.

### 1. Build the data (optional: the finished data is already in `Data/`)

```bash
python Scripts/synthetic_data.py                     # -> Data/synthetic.jsonl
# Real data: run Scripts/RealDataCollection.ipynb    # -> Data/real_data.jsonl
python Scripts/generate_candidates.py                # template candidates
python Scripts/generate_paraphrased_candidates.py    # paraphrased candidates + log
```

### 2. Run the experiments

Each experiment script is configured at the top of the file:

- **`MODELS`**: the model(s) to run and the folder their results go in. Leave uncommented only the model(s) you want.
- **`USE_REAL`** (experiments 2 and 3): `True` for the real S&P 500 data, `False` for the synthetic data.
- **`CONCURRENCY`**: how many requests to send at once; lower it if you hit rate limits.

```bash
python Scripts/exp1_generation.py     # Experiment 1: writing
python Scripts/exp2_ranking.py        # Experiment 2: ranking
python Scripts/exp3_scoring.py        # Experiment 3: scoring
```

Add `--limit N` to try a script on the first N entries before a full run. Runs resume where they stopped: entries already in the results file are skipped.

---

## License

MIT. See [LICENSE](LICENSE) for details.
