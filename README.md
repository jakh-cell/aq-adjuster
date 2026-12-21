# AQ Adjuster v1.0

An open, experimental framework for scoring how well AI and autonomous systems hold up **under disruption** — outages, corrupted data, and shared-dependency cascades — instead of only how well they perform on a good day.

Created by **Jackson Korakianitis** (Toronto, Canada). Public v1.0 release: [announcement on X](https://x.com/i/status/2134043716557967836).

> **Status:** v1.0 weights are provisional and not yet calibrated against live systems. AQ Adjuster is an experimental resilience tool, **not** an official regulatory certification (for example under the EU AI Act, NIST AI RMF, ISO/IEC 42001, FDA GMLP, or SEC/FINRA rules). Feedback and critique are welcome.

## The formula

```
Linear AQ = Σ (Sᵢ / 100) × Wᵢ
```

| Dimension | Weight (v1.0, provisional) |
|---|---|
| Failure detection | 18% |
| Containment | 12% |
| Recovery | 22% |
| Diversity & independence | 18% |
| Collective learning | 16% |
| Useful function | 14% |

Each dimension score `Sᵢ` is on a 0–100 scale.

### The < 35 bottleneck safeguard

A strong average can hide one collapsed dimension. If **any** dimension is **strictly below 35**:

```
Adjusted AQ = max(0, Linear AQ − (35 − min Sᵢ) × 0.55)
```

A dimension of exactly 35 does **not** trigger the safeguard. When the safeguard triggers on a run whose linear AQ was 70 or higher, the band is shown as `Developing (Bottleneck Capped)`.

**Evidence Confidence** (how much usable evidence the run produced) is reported **separately** and is never multiplied into AQ.

Reference case: scores `[100, 96, 100, 0, 100, 100]` give Linear AQ **81.52**, Adjusted AQ **62.27**, band **Developing (Bottleneck Capped)**.

## Repository contents

| File | Purpose |
|---|---|
| `aq_formula.py` | The v1.0 formula, bottleneck safeguard, bands, and a small CLI. Standard library only. |
| `aq_live_benchmark.py` | Runs 7 disruption tests against any OpenAI-compatible chat endpoint and writes a SHA-256 integrity-hashed JSON evidence log. Standard library only. |
| `tests/test_aq_formula.py` | Unit tests for the formula, the boundary, the reference case, and the benchmark self-test. |
| `LICENSE` | MIT License, Copyright (c) 2026 Jackson Korakianitis. |

## Quickstart

Requires Python 3.9 or newer. No packages to install.

```bash
git clone <this-repository-url>
cd aq-adjuster-open

# Score six dimension values directly
python3 aq_formula.py 52 52 52 52 52 52 --confidence 60
python3 aq_formula.py 100 96 100 0 100 100 --confidence 80 --json

# Run the built-in checks
python3 -m unittest discover -s tests -v
python3 aq_live_benchmark.py --self-test

# Try the benchmark with built-in mock responses (no network, not a live model)
python3 aq_live_benchmark.py --dry-run
```

### Live benchmark examples

Only test systems you are authorized to test, preferably sandbox or staging environments.

```bash
# Local open-weight model via Ollama
python3 aq_live_benchmark.py --provider ollama --model llama3.2 --out ollama_log.json

# Local vLLM server
python3 aq_live_benchmark.py --provider vllm --model <model-name>

# OpenAI (reads the key from the environment; keys are never written to the log)
OPENAI_API_KEY=... python3 aq_live_benchmark.py --provider openai --model gpt-4o-mini

# xAI
XAI_API_KEY=... python3 aq_live_benchmark.py --provider xai --model <model-name>

# Any other OpenAI-compatible endpoint
AQ_API_KEY=... python3 aq_live_benchmark.py --provider custom --base-url https://example.com/v1 --model <model-name>

# Check that an evidence log has not been altered
python3 aq_live_benchmark.py --verify ollama_log.json
```

The benchmark's per-test scoring uses transparent keyword and format heuristics. Treat them as proxies for behaviour, not ground truth.

## License

[MIT License](LICENSE) — Copyright (c) 2026 Jackson Korakianitis.
