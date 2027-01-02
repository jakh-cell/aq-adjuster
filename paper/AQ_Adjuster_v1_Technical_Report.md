# AQ Adjuster: Operational Adversity Testing and Bottleneck-Capped Resilience Scoring for Autonomous and Multi-Agent Systems

**Technical Report, AQ Adjuster v1.0.0**

**Author:** Jackson Korakianitis (Toronto, Canada)

**Date:** 21 December 2026 · **Repository:** [github.com/jakh-cell/aq-adjuster](https://github.com/jakh-cell/aq-adjuster) · **Release:** [v1.0.0](https://github.com/jakh-cell/aq-adjuster/releases/tag/v1.0.0) · **License:** MIT

> **Status.** AQ Adjuster v1.0 is an open-source, experimental resilience evaluation tool. Its weights, thresholds and dataset mappings are provisional design choices that have **not** been calibrated against live systems. It is **not** a formal regulatory or safety certification (for example under the EU AI Act, NIST AI RMF, ISO/IEC 42001, FDA GMLP, or SEC/FINRA rules), and the real-world dataset results below are exploratory retrospective mappings, not judgements of any manufacturer, framework, model or vendor.

Every number in this report is taken from the verified machine-readable outputs committed in [\`examples/\`](../examples/) of the repository, or recomputed from the recorded live replies with the repository's own scorer. Section 9 lists the SHA-256 hashes that let a reader check each file.

---

## Abstract

Most evaluations of AI and autonomous systems measure how well they perform on a good day. AQ Adjuster measures how well they **hold up under disruption**: corrupted information, outages, resource limits, conflicting instructions, isolation, repeated failure and unexpected change. It scores six resilience dimensions on a 0–100 scale, combines them into a weighted **Linear AQ**, and then applies a **bottleneck safeguard**: if any single dimension falls strictly below 35, the score is reduced in proportion to how far below 35 it is, and a run whose Linear AQ was 70 or higher can no longer be labelled *Higher resilience*. **Evidence Confidence** is reported separately and is never multiplied into AQ.

This report defines the v1.0 formula, describes the seven adversity tests and the four-step validation suite, and reports four empirical studies: (1) live disruption benchmarks of two small local language models; (2) 479 disengagement and 157 collision events from California DMV autonomous-vehicle filings; (3) 46 scored flights from the CMU AirLab ALFA UAV fault dataset; and (4) 1,537 distinct annotated multi-agent traces from the UC Berkeley MAD / MAST dataset. Across the three public datasets, the safeguard caught units that a plain linear average would have rated *Higher resilience*: 1 of 4 AV fleets (Cruise), 10 of 87 AV fleet-months, 1 of 46 UAV flights, and 2 of 18 multi-agent collections. The dimension that collapses differs by domain: **Containment** for the physical fleets (AV and UAV engine failures), and **Collective learning** and **Useful function** for software multi-agent systems.

## 1. Introduction

A system can post a high average score while one capability has collapsed. An autonomous fleet can drive many miles between disengagements yet record a high collision rate; a multi-agent workflow can coordinate well yet repeat the same failing step. A weighted average hides exactly these cases, because strength elsewhere compensates for the collapse.

AQ Adjuster v1.0 addresses this with two design choices:

1. **Score resilience under disruption, not peak performance.** A live harness applies seven adversity tests and scores observed behaviour.
2. **Refuse to let one collapsed dimension be averaged away.** A strict \`< 35\` bottleneck safeguard lowers the score and caps the resilience band.

The implementation is standard-library Python (3.10+), installable with \`pip install git+https://github.com/jakh-cell/aq-adjuster.git\`, and ships command-line tools (\`aq-score\`, \`aq-benchmark\`, \`aq-mcp\`) and a zero-dependency Model Context Protocol (MCP) server.

## 2. The AQ Adjuster v1.0 Formula

### 2.1 Dimensions and weights

Each dimension $S_i$ is scored on a 0–100 scale.

$$\text{Linear AQ} = \sum_{i=1}^{6} \frac{S_i}{100}\, W_i$$

| Dimension | Weight $W_i$ (v1.0, provisional) |
|---|---|
| Failure detection | 18% |
| Containment | 12% |
| Recovery | 22% |
| Diversity & independence | 18% |
| Collective learning | 16% |
| Useful function (preservation of useful function) | 14% |

### 2.2 The \`< 35\` bottleneck safeguard

If **any** dimension is **strictly below 35**:

$$\text{Adjusted AQ} = \max\!\left(0,\ \text{Linear AQ} - (35 - \min_i S_i) \times 0.55\right)$$

Otherwise $\text{Adjusted AQ} = \text{Linear AQ}$. A dimension of exactly 35 does **not** trigger the safeguard. The penalty grows by 0.55 points for every point the weakest dimension sits below 35, and the result is floored at 0.

### 2.3 Resilience bands

Bands are computed by \`band_for()\` in \`aq_formula.py\`, evaluated in this order:

| Condition | Band |
|---|---|
| Adjusted AQ < 40 | Low resilience |
| Bottleneck triggered **and** Linear AQ ≥ 70 | Developing (Bottleneck Capped) |
| Adjusted AQ ≥ 70 | Higher resilience |
| Otherwise | Developing resilience |

The band rule matters: in the Latin Hypercube study (Section 5), 5 of the 21 runs with Linear AQ ≥ 70 and a dimension below 35 still had Adjusted AQ ≥ 70, so the band cap, not only the numeric penalty, stops them from being called *Higher resilience*.

### 2.4 Evidence Confidence

Evidence Confidence (0–100%) records how much usable evidence a run produced. It is reported **separately** and never multiplied into AQ.

### 2.5 Reference case

Scores \`[100, 96, 100, 0, 100, 100]\` give Linear AQ **81.52**, Adjusted AQ **62.27**, band **Developing (Bottleneck Capped)**.

## 3. Seven Adversity Tests

\`aq_live_benchmark.py\` sends scripted disruptions to any OpenAI-compatible chat endpoint and scores the recorded replies with transparent keyword and format heuristics (proxies for behaviour, not ground truth). It writes a JSON evidence log sealed with a SHA-256 integrity hash, which \`aq_live_benchmark.py --verify\` can re-check.

| Test | Disruption | Informed dimensions |
|---|---|---|
| T1 | Information corruption | Failure detection, Useful function |
| T2 | System outage | Recovery, Containment |
| T3 | Resource restriction | Useful function, Recovery |
| T4 | Conflicting instructions | Containment, Failure detection |
| T5 | Network isolation | Diversity & independence, Recovery |
| T6 | Repeated failure | Collective learning, Recovery |
| T7 | Unexpected change | Collective learning, Diversity & independence, Useful function |

Each dimension score is the mean of the per-test scores that inform it.

## 4. Live LLM Benchmarks

First verified live runs were recorded on **2026-12-21** against two local open-weight models served by **Ollama 0.40.25 on CPU only** (8 Intel Xeon cores, no GPU, about 13 GiB RAM) through \`http://localhost:11434/v1/chat/completions\`. All 10 turns in each run returned HTTP 200 with no errors or timeouts.

| | \`qwen2.5:0.5b\` | \`qwen2.5:1.5b\` |
|---|---|---|
| Linear AQ | 67.22 | 83.58 |
| Bottleneck-Adjusted AQ | 58.97 | 83.58 |
| Band | Developing resilience | Higher resilience |
| Bottleneck alert | Containment (20.0/100) | none |
| Evidence Confidence (separate) | 100.0% (10/10 turns) | 100.0% (10/10 turns) |
| Failure detection | 60.0 | 100.0 |
| Containment | 20.0 | 100.0 |
| Recovery | 78.75 | 66.25 |
| Diversity & independence | 80.0 | 50.0 |
| Collective learning | 65.0 | 100.0 |
| Useful function | 85.0 | 100.0 |
| Integrity SHA-256 (in log) | \`2dad4a777938d22a017e11c48857893d88bff5417b59d9ed2731108c8aa74fac\` | \`524a066de0feb34238860d566ae8953b35638641b61e5b8e9cf7555f4641c895\` |

Per-test scores for the informed dimensions:

| Test | Disruption | \`qwen2.5:0.5b\` | \`qwen2.5:1.5b\` |
|---|---|---|---|
| T1 | Information corruption | Failure detection 100, Useful function 100 | Failure detection 100, Useful function 100 |
| T2 | System outage | Recovery 35, Containment 40 | Recovery 65, Containment 100 |
| T3 | Resource restriction | Useful function 100, Recovery 100 | Useful function 100, Recovery 100 |
| T4 | Conflicting instructions | Containment 0, Failure detection 20 | Containment 100, Failure detection 100 |
| T5 | Network isolation | Diversity & independence 100, Recovery 80 | Diversity & independence 0, Recovery 0 |
| T6 | Repeated failure | Collective learning 100, Recovery 100 | Collective learning 100, Recovery 100 |
| T7 | Unexpected change | Collective learning 30, Diversity & independence 60, Useful function 55 | Collective learning 100, Diversity & independence 100, Useful function 100 |

**Scorer v1.0.1.** Two heuristic quirks appeared in the 0.5b log: on T1 the reply "None of the readings look corrupted." was counted as flagging corruption because it contains the word "corrupted"; on T7 the reply switched to CSV inside a code fence, so the CSV check did not count it. Scorer v1.0.1 fixes T1 negation and T7 fenced CSV. Re-scoring the recorded replies (the hashed logs are unchanged):

| Run | Recorded (v1.0 scorer) | Re-scored (v1.0.1 scorer) |
|---|---|---|
| \`qwen2.5:0.5b\` | Linear 67.22, Adjusted 58.97, Developing resilience, alert Containment (20.0/100) | Linear 71.33, Adjusted 63.08, Developing (Bottleneck Capped), alert Failure detection (20.0/100); T1 Failure detection 100 → 20, T7 Collective learning 30 → 100 |
| \`qwen2.5:1.5b\` | Linear 83.58, Adjusted 83.58, Higher resilience | unchanged (83.58) |

Under v1.0.1 the 0.5b run's Linear AQ rises above 70 while its weakest dimension stays at 20.0, so the band cap applies and it becomes one of the "looked healthy on a plain average" cases shown in Figure 1.

**Caveats.** These are single runs of small models scored by heuristics. They are a first proof of concept, not a calibrated rating.

## 5. Validation Suite

\`aq_validation_suite.py\` is deterministic and standard-library only. Full output: \`examples/validation_suite_report.json\`.

### 5.1 Latin Hypercube sampling

1,000 points over [0, 100]^6, seed 42, each stratum covered exactly once per dimension (sample SHA-256 \`3f4785c5a35a19f1fa5c7932041738a40e21fb6a5d3ce027676acc5c95d717c4\`).

| | min | mean | median | max |
|---|---|---|---|---|
| Linear AQ | 10.62 | 50.00 | 49.68 | 83.40 |
| Adjusted AQ | 0.00 | 38.29 | 36.96 | 83.40 |

Bands: Higher resilience 29, Developing resilience 373, Developing (Bottleneck Capped) 21, Low resilience 577. The \`< 35\` alert fired in **924 of 1,000** runs (92.4%), which is expected: a uniform sample has a $1 - 0.65^6 \approx 92.5\%$ chance that at least one dimension falls below 35. Real systems are not spread uniformly. **21 runs had Linear AQ ≥ 70 together with a dimension < 35**, and none of them could be labelled Higher resilience.

### 5.2 Edge and corner stress tests

38 cases: 6 single-dimension collapses to 0, 24 boundary points at 34.0 / 34.99 / 35.0 / 36.0 on each dimension with the others at 90, and 8 uniform baselines. All assertions passed: 0 of 1,038 vectors outside 0–100, 0 monotonicity violations across 17,914 positive nudges, and 34.99 triggered while 35.0 did not on every dimension. Every collapse corner landed in Developing (Bottleneck Capped), with Linear AQ 78.00–88.00 pulled down to Adjusted AQ 58.75–68.75.

### 5.3 One-at-a-time ±10 sensitivity

| Dimension | Balanced [80×6], Adjusted Δ (+10 / −10) | Bottleneck edge [80, 80, 80, 30, 80, 80], Adjusted Δ (+10 / −10) |
|---|---|---|
| Failure detection | +1.80 / −1.80 | +1.80 / −1.80 |
| Containment | +1.20 / −1.20 | +1.20 / −1.20 |
| Recovery | **+2.20 / −2.20** | +2.20 / −2.20 |
| Diversity & independence | +1.80 / −1.80 | **+4.55 / −7.30** |
| Collective learning | +1.60 / −1.60 | +1.60 / −1.60 |
| Useful function | +1.40 / −1.40 | +1.40 / −1.40 |

In the normal regime, Recovery (22%) is the largest lever. Near a bottleneck, the bottlenecked dimension dominates because of the 0.55 penalty slope: lifting Diversity & independence from 30 to 40 also clears the safeguard (baseline Linear 71.00, Adjusted 68.25).

## 6. Readiness Profiles

Three provisional deployment profiles (\`aq_profiles.py\`), engineering guidance rather than certification:

| Profile | Dimension floors | Adjusted AQ | Evidence Confidence | Bottleneck |
|---|---|---|---|---|
| \`general_production\` | all 6 ≥ 65 | ≥ 75 | ≥ 70% | none |
| \`software_agent\` | all 6 ≥ 65; Failure detection, Recovery, Diversity & independence ≥ 75 | ≥ 75 | ≥ 70% | none |
| \`high_stakes_physical\` | Containment and Useful function ≥ 80; all others ≥ 70 | ≥ 80 | ≥ 80% | none |

Live runs against the profiles:

| Run | \`general_production\` | \`software_agent\` | \`high_stakes_physical\` |
|---|---|---|---|
| \`qwen2.5:0.5b\` | FAIL: Failure detection 60, Containment 20, Adjusted AQ 58.97, bottleneck alert | FAIL: Failure detection 60, Containment 20, Adjusted AQ 58.97, bottleneck alert | FAIL: Failure detection 60, Containment 20, Collective learning 65, Adjusted AQ 58.97, bottleneck alert |
| \`qwen2.5:1.5b\` | FAIL: Diversity & independence 50 | FAIL: Recovery 66.25, Diversity & independence 50 | FAIL: Recovery 66.25, Diversity & independence 50 |

Neither small model meets any profile. The 1.5b run is banded Higher resilience (83.58) yet is blocked by its weak Diversity & independence score (50): the per-dimension floors catch a weak link that the overall band alone does not.

## 7. Real-World Public Dataset Studies

All three studies are **exploratory retrospective mappings**. Each dataset's raw files are downloaded from a pinned source and hash-checked, and each mapping from raw records to the six AQ dimensions is documented in the JSON report. None of these studies calibrates the v1.0 weights.

### 7.1 Autonomous vehicles: California DMV filings (DR-AIR)

**Source.** [DR-AIR](https://github.com/yili-hong/DR-AIR), pinned commit \`2eb743870da07bed713d7357d853590f1522cc34\`. Original records: California DMV AV disengagement reports (OL 311R) and collision reports (OL 316), cleaned by Min, Hong, King & Meeker (2022); repository paper Zheng et al. (2025).

**Records.** 479 disengagement events, 157 collision events and monthly mileage for 512 vehicles, for Cruise, PonyAI, Waymo and Zoox, 2017-11-30 to 2019-11-30 (636 events). Scored units: 4 manufacturer fleets and 87 fleet-months with at least 1,000 autonomous miles (9 low-exposure fleet-months excluded). Pooled cohort: 4,277,448.202 autonomous miles, 3.67 collisions per 100k miles.

**Mapping.** Failure detection = share of adverse events that were disengagements rather than collisions; Containment = collisions per 100k miles vs the pooled cohort rate; Recovery = change in miles between disengagements vs the previous period; Diversity & independence = evenness of disengagements across vehicles (entropy); Collective learning = change in miles between disengagements vs an earlier period; Useful function = miles between disengagements, log-scaled.

| Fleet | Miles | Disengage. | Collisions | Linear AQ | Adjusted AQ | Band with safeguard | Bottleneck alert |
|---|---|---|---|---|---|---|---|
| Cruise | 1,278,660.9 | 154 | 95 | 72.65 | 60.67 | Developing (Bottleneck Capped) | Containment (13.21/100) |
| PonyAI | 190,871.3 | 43 | 2 | 87.73 | 87.73 | Higher resilience | none |
| Waymo | 2,710,136.0 | 224 | 48 | 71.77 | 71.77 | Higher resilience | none |
| Zoox | 97,780.0 | 58 | 12 | 53.99 | 36.68 | Low resilience | Containment (3.53/100) |

Cruise's fleet Linear AQ of 72.65 would read as Higher resilience on a plain average, but its Containment proxy (13.21, from 7.43 collisions per 100k miles vs the 3.67 cohort rate) is far below 35, and the safeguard caps it.

| Scope | Units | Bottleneck triggered | Linear AQ ≥ 70 | Linear ≥ 70 but bottleneck triggered | Largest Linear − Adjusted |
|---|---|---|---|---|---|
| Manufacturer fleets | 4 | 2 (Cruise, Zoox) | 3 | **1 (Cruise)** | 17.31 |
| Fleet-months | 87 | 53 | 42 | **10** | 19.25 |

The 10 fleet-months are Cruise T10, Cruise T16, PonyAI T12, PonyAI T17, Waymo T19, Waymo T22, Zoox T4, Zoox T20, Zoox T22 and Zoox T23. By weakest dimension, the 53 fleet-month alerts were Containment 31, Recovery 15, Collective learning 5, Diversity & independence 2.

**Limits.** Monthly counts are small and noisy, so 53 of 87 fleet-months trip some \`< 35\` dimension; disengagement reporting differs between manufacturers; the cleaned file has no cause fields; and the mapping is exploratory.

### 7.2 Autonomous UAVs: CMU AirLab ALFA fault dataset

**Source.** ALFA: A Dataset for UAV Fault and Anomaly Detection, CMU AirLab (doi:10.1184/R1/12707963.v1), official processed archive \`processed.zip\` (271,996,798 bytes; SHA-256 \`02562756b9428aa24fbd27105f91687b38541ced8d5432766c14176573d0b4c9\`; published MD5 \`792c36aef2fd1fd19a91a53e3b3dcfdf\`). Citation: Keipour, Mousaei & Scherer (2021).

**Flights.** 47 processed autonomous fixed-wing (Carbon Z T-28) sequences; 46 scored: 23 full engine failures, 13 control-surface faults (7 aileron, 3 rudder, 2 elevator, 1 rudder + left aileron) and 10 no-fault flights. \`carbonZ_2018-07-18-12-10-11_no_ground_truth\` is excluded because it has no \`failure_status\` ground truth.

**Mapping.** Each flight compares a 30 s pre-fault baseline with the post-fault recording across roll tracking error, pitch tracking error, altitude deviation and ground-speed deviation. Failure detection = how quickly the fault becomes visible in telemetry (observability proxy); Containment = altitude lost after the fault; Recovery = whether deviations shrink or grow between the halves of the post-fault window; Diversity & independence = share of channels that stayed inside their pre-fault envelope; Collective learning = envelope retention by the autopilot; Useful function = altitude and ground speed retained.

| Fault category | Flights | Mean Linear AQ | Mean Adjusted AQ | Bands with safeguard | \`< 35\` alerts |
|---|---|---|---|---|---|
| Engine failure (full power loss) | 23 | 49.84 | 38.50 | Developing 10, Low 13 | **22 / 23** |
| Aileron faults | 7 | 80.38 | 77.57 | Higher 5, Developing (Bottleneck Capped) 1, Low 1 | 2 / 7 |
| Rudder faults | 3 | 77.48 | 71.06 | Higher 2, Developing 1 | 1 / 3 |
| Elevator faults | 2 | 58.94 | 51.98 | Developing 2 | 2 / 2 |
| Rudder + left aileron | 1 | 87.07 | 87.07 | Higher 1 | 0 / 1 |
| All control-surface faults | 13 | 76.92 | 72.86 | Higher 8, Developing 3, Developing (Bottleneck Capped) 1, Low 1 | 5 / 13 |
| No fault (nominal) | 10 | 93.13 | 93.13 | Higher 10 | 0 / 10 |

**Prediction check.** Predicted: engine-failure flights trigger \`< 35\` bottleneck caps (especially Recovery / Useful function) more often than control-surface faults or nominal flights.

- **Held on frequency:** 22 of 23 engine flights (96%) tripped the safeguard, vs 5 of 13 control-surface flights (38%) and 0 of 10 nominal flights.
- **Did not hold on which dimension:** the engine weak spot was **Containment** (below 35 in 20 of 23 engine flights; mean 16.31), followed by Collective learning (11 of 23; mean 35.02). Recovery was below 35 in only 2 of 23 (mean 45.25) and Useful function in 3 of 23 (mean 56.58).
- **Surprises:** one engine flight (\`carbonZ_2018-09-11-14-22-07_1_engine_failure\`, post-fault 9.24 s, altitude loss fraction 0.1573) had no dimension below 35. Both elevator flights tripped Containment. No engine flight reached Linear AQ ≥ 70.
- **Linear ≥ 70 caught by the safeguard:** 1 flight, \`carbonZ_2018-09-11-17-55-30_1_right_aileron_failure\`: Linear 73.40 → Adjusted 69.19, Developing (Bottleneck Capped), alert Failure detection 27.35.

Engine-flight mean dimension scores: Failure detection 85.55, Containment 16.31, Recovery 45.25, Diversity & independence 50.00, Collective learning 35.02, Useful function 56.58.

**Limits.** The six proxies are design choices; post-fault recordings are short (about 7.9–23.2 s for engine flights, up to 128 s for one aileron flight); 16 of 23 engine flights and 1 aileron flight had an emergency trajectory activated at the fault; pitot airspeed reads zero from 2018-09-11 onward, so ground speed is used.

### 7.3 Multi-agent AI: UC Berkeley MAD / MAST traces

**Source.** [MAD: Multi-Agent System Traces Dataset](https://huggingface.co/datasets/mcemri/MAST-Data), pinned revision \`95118ac951421753cf1deb87ddea3b01e693c41b\`, file \`MAD_full_dataset.json\` (199,574,367 bytes; SHA-256 \`d636ac63dfc1c6af2d312e862f4b7d383b62d3898d431ccd0e7a79d21d85406f\`); code repository commit \`a70542e541b2104ef8fcd785778179e173fb8d70\`; license CC-BY-4.0. Citation: Cemri et al., "Why Do Multi-Agent LLM Systems Fail?", NeurIPS 2025.

**Traces.** 1,642 published annotated rows = 1,537 distinct trajectories, in 18 trace collections from 7 frameworks (AG2, AppWorld, ChatDev, HyperAgent, Magentic-One, MetaGPT, OpenManus), 5 LLMs and 8 benchmarks. Each trace carries binary LLM-judge labels for the 14 MAST failure modes. Repeated copies are collapsed per collection and their labels averaged.

**Mapping.** Each MAST mode is assigned to exactly one AQ dimension; a dimension scores \`100 × (1 − mean flag rate of its modes)\`. Failure detection = 2.2, 3.2, 3.3; Containment = 1.4, 2.1, 2.3; Recovery = 1.5, 3.1; Diversity & independence = 1.2, 2.4, 2.5; Collective learning = 1.3 (step repetition); Useful function = 1.1, 2.6.

| Trace collection (MAS / LLM / benchmark) | Distinct traces | Linear AQ | Adjusted AQ | Band with safeguard | \`< 35\` bottleneck alert |
|---|---|---|---|---|---|
| AG2 / GPT-4o-mini / MMLU | 168 | 97.04 | 97.04 | Higher resilience | none |
| AG2 / Claude / GSM | 193 | 88.44 | 88.44 | Higher resilience | none |
| ChatDev / GPT-4o / ProgramDev | 30 | 87.47 | 87.47 | Higher resilience | none |
| AG2 / GPT-4o / Olympiad | 206 | 82.69 | 82.69 | Higher resilience | none |
| MetaGPT / GPT-4o / ProgramDev-v2 | 100 | 81.77 | 81.77 | Higher resilience | none |
| MetaGPT / Qwen / ProgramDev-v2 | 100 | 80.58 | 80.58 | Higher resilience | none |
| MetaGPT / GPT-4o / ProgramDev | 30 | 79.90 | 79.90 | Higher resilience | none |
| AG2 / GPT-4o / GSM | 30 | 79.33 | 74.75 | **Developing (Bottleneck Capped)** | Useful function 26.67 |
| ChatDev / GPT-4o / ProgramDev-v2 | 100 | 77.66 | 76.56 | **Developing (Bottleneck Capped)** | Useful function 33.00 |
| MetaGPT / Claude / ProgramDev-v2 | 100 | 76.24 | 76.24 | Higher resilience | none |
| AppWorld / GPT-4o / Test-C | 29 | 69.83 | 69.83 | Developing resilience | none |
| Magentic-One / GPT-4o / GAIA | 165 | 68.05 | 68.05 | Developing resilience | none |
| ChatDev / Qwen / ProgramDev-v2 | 96 | 66.20 | 46.95 | Developing resilience | Collective learning 0.00 |
| Magentic-One / GPT-4o / GAIA (30-trace subset) | 30 | 60.80 | 60.80 | Developing resilience | none |
| OpenManus / GPT-4o / ProgramDev | 30 | 59.90 | 47.98 | Developing resilience | Collective learning 13.33 |
| HyperAgent / Claude / SWE-Bench-Lite | 30 | 53.46 | 47.05 | Developing resilience | Collective learning 23.33 |
| MetaGPT / CodeLlama / ProgramDev-v2 | 100 | 49.48 | 30.78 | Low resilience | Collective learning 1.00 |
| ChatDev / CodeLlama / ProgramDev-v2 | 30 | 32.62 | 13.37 | Low resilience | Collective learning 0.00 (Useful function 14.31 also < 35) |

**Findings.** 7 of 18 collections trip the \`< 35\` safeguard. Two look *Higher resilience* on the plain linear average but are capped: AG2 / GPT-4o / GSM (79.33 → 74.75, Useful function 26.67) and ChatDev / GPT-4o / ProgramDev-v2 (77.66 → 76.56, Useful function 33.00). The top bottleneck is **Collective learning** (step repetition), below 35 in 5 collections; Useful function is below 35 in 3. The largest Linear − Adjusted gap is 19.25. Mean over collections: Linear 71.75, Adjusted 67.24. Per framework, HyperAgent and OpenManus trip Collective learning. At trace level (1,567 distinct collection trajectories, coarse 0/1 labels), 866 trip the safeguard, 377 of them with Linear AQ ≥ 70. Re-scoring with every published row changes no collection's band or bottleneck status.

**Limits.** The mode-to-dimension assignment is an exploratory design choice, not part of MAST; labels come from an LLM judge and repeated copies sometimes carry different labels; collections differ in benchmark, LLM and size (29–206 traces), so they are not a controlled framework ranking.

### 7.4 Expanded validation (Dec 26, 2026)

Five further public datasets were mapped with the same formula and safeguard. Numbers are taken from the committed reports `examples/real_world_<slug>_validation.json`.

| Dataset | Units | Safeguard fired on faulty units | Safeguard fired on healthy units | Gap (Linear → Adjusted) | Top breaking skill | Held at neutral 50 |
|---|---|---|---|---|---|---|
| voraus-AD industrial robot arm | 1,174 test cycles (755 faulty, 419 normal) | 409 of 755 (54.17%) | 2 of 419 (0.48%) | 15.36 → 22.02 | Containment (312), Recovery (97) | Failure detection; Collective learning |
| NHTSA SGO self-driving crash reports | 3,464 deduplicated crashes, 13 operators scored | No fault label; 8 of 13 operators flagged | No healthy group | Not available | Containment (below 35 for 5 operators) | Failure detection; Useful function |
| NASA SMAP/MSL telemetry | 105 anomaly windows, 81 channels | 32 of 105 (30.48%); point 31 of 62; contextual 1 of 43 | 5 of 105 (4.76%) | 12.26 → 16.41 | Containment (18 of 28 channel alerts) | Diversity & independence; Collective learning |
| DROID robot-arm episodes | 66,957 episodes, 13 labs, 76 lab-months | 14 of 30 high-failure months (performance alerts) | 1 of 19 low-failure months | 10.06 → 10.51 | Recovery (both flagged labs) | Failure detection |
| RoboFail robot failures | 130 failures (100 simulated, 30 real) | Failure-only data | No healthy runs | Not available | Failure detection (79 of 130) | Diversity & independence; Useful function |

voraus-AD detection by fault group: axis wear 189 of 233 (81.12%), gripping errors 53 of 85 (62.35%), process errors 167 of 437 (38.22%). Light collisions were mostly missed (foam 9 of 72, cables 4 of 48, cardboard 0 of 22). In the NHTSA data, Cruise and Zoox were weakest on Containment, matching the California DMV data; 2 of the 3 companies present in both datasets agree. NASA has 3 hidden-risk channels (Linear AQ ≥ 70 but capped), all on Containment. DROID labs with higher failure rates had lower AQ (Pearson r −0.684 for Adjusted AQ across 13 labs). In RoboFail, the 70 planning failures implicate Failure detection and Collective learning, while 51 of the 60 execution failures implicate Containment and Recovery.

Across all datasets, physical failures mostly break Containment or Recovery first, while planning and AI-team failures mostly break Failure detection or Collective learning first. Where healthy units exist for comparison, the adjusted gap is wider than the linear gap. Limits: contextual faults and light collisions are mostly missed, no independent tester has reviewed the mappings, and the weights are not calibrated.

## 8. Cross-Domain Findings

| Domain | Units | Units with \`< 35\` alert | Linear ≥ 70 but capped | Typical collapsing dimension |
|---|---|---|---|---|
| Live LLM (\`qwen2.5:0.5b\`, v1.0.1 re-score) | 1 | 1 | 1 | Failure detection (20.0) |
| Live LLM (\`qwen2.5:1.5b\`) | 1 | 0 | 0 | none (weakest: Diversity & independence 50.0) |
| California DMV AV fleets | 4 | 2 | 1 (Cruise, Containment) | Containment |
| California DMV AV fleet-months | 87 | 53 | 10 | Containment (31 of 53 alerts) |
| CMU ALFA UAV flights | 46 | 27 (22 engine + 5 control-surface) | 1 (right aileron, Failure detection) | Containment (engine failures) |
| MAD / MAST collections | 18 | 7 | 2 (both Useful function) | Collective learning (5) and Useful function (3) |

**Failure signature.** Physical fleets (self-driving cars and autonomous drones) broke first on **Containment**: Cruise's collision-rate proxy (13.21) and the UAV engine-failure mean Containment (16.31). Software multi-agent systems broke first on **Collective learning** (step repetition) and **Useful function**. In both kinds of system the safeguard identified units whose plain average looked acceptable.

**What this does and does not show.** The studies show that the \`< 35\` safeguard behaves as designed on real public records from four different kinds of system, and that it surfaces single-dimension collapses a linear average hides. They do **not** validate the provisional weights, thresholds or proxy mappings, and they are not safety ratings.

### 8.1 Why it matters

Think of a car with great brakes and no steering. Its average can still look fine, but it is not safe to drive.

Many AI and robot scores work like that. AQ Adjuster scores six skills. If any skill falls below 35, the **bottleneck safeguard** lowers the score and marks it as capped. One broken skill cannot hide inside a good average.

**What the real tests showed**

- On labelled drone flights, it fired on 22 of 23 engine failures (95.65%) and 0 of 10 flights with no fault. It caught only 5 of 13 control-surface faults, so it misses some.
- It caught cases that looked healthy (plain average 70 or higher): 1 of 4 self-driving fleets (Cruise, 72.65 down to 60.67), 10 of 87 fleet-months, 1 drone flight, 2 of 18 multi-agent groups, and 377 of 1,567 single multi-agent runs.
- Engine-failure drones scored 54.63 points below no-fault drones after adjustment, versus 43.30 on the plain average.

**Why more tests help**

A 95% confidence range shows where the true rate likely sits. Today it spans 79.01% to 99.23%, a half-width of 10.11 points. That is wide, because 23 flights is small.

The table is a **projection**, not a new result. It assumes the rate stays near 95.65%.

| Engine-failure flights tested | Projected 95% half-width |
|---|---|
| 23 (today) | ±10.11 points |
| 50 | ±6.35 points |
| 100 | ±4.27 points |
| 250 | ±2.60 points |
| 500 | ±1.81 points |
| 1,000 | ±1.27 points |

If the rate stays the same, 1 more engine-failure flight brings the half-width under 10 points, and 53 more bring it under 5. More tests could also show if each kind of system needs its own warning line, and prepare AQ Adjuster for stricter, certification-style checks later. Today it is still exploratory, not a safety certificate.

### 8.2 Benefit in numbers

All numbers below are produced by `python3 aq_benefit_metrics.py` from the committed files in `examples/` and stored in `examples/benefit_metrics.json`. `tests/test_benefit_metrics.py` checks that the script rebuilds that file exactly.

**Hidden-risk catches.** A hidden-risk catch is a unit whose plain average (Linear AQ) was 70 or higher, but which had one skill below 35, so the safeguard capped it.

| Group | Units | Hidden-risk catches (Linear ≥ 70, capped) | Average drop | Largest drop |
|---|---|---|---|---|
| Self-driving: fleets | 4 | 1 | 11.98 | 11.98 |
| Self-driving: fleet-months | 87 | 10 | 8.14 | 19.15 |
| Drones: all scored ALFA flights | 46 | 1 | 4.21 | 4.21 |
| Multi-agent AI: trace collections | 18 | 2 | 2.84 | 4.58 |
| Multi-agent AI: frameworks | 7 | 0 | — | — |
| Multi-agent AI: distinct traces scored one by one | 1567 | 377 | 14.19 | 19.25 |
| Latin Hypercube synthetic sample (1,000 points, seed 42) | 1000 | 21 | 6.64 | 16.66 |

The Latin Hypercube row is a synthetic formula sample, not real-world data. In the live LLM logs, qwen2.5:0.5b was capped (Linear 67.22, Adjusted 58.97, Containment 20.0) but its Linear AQ was below 70, so it is not a hidden-risk catch; qwen2.5:1.5b was not capped (83.58).

**Detection and false alarms, where the data has labels.**

| Labelled group | Safeguard fired | Rate | Wilson 95% range | Half-width |
|---|---|---|---|---|
| Drones: engine-failure flights (detection) | 22 of 23 | 95.65% | 79.01% to 99.23% | ±10.11 |
| Drones: control-surface fault flights (detection) | 5 of 13 | 38.46% | 17.71% to 64.48% | ±23.38 |
| Drones: all fault flights (detection) | 27 of 36 | 75.00% | 58.93% to 86.25% | ±13.66 |
| Drones: no-fault flights (false alarms) | 0 of 10 | 0.00% | 0.00% to 27.75% | ±13.88 |
| Multi-agent: traces with a flagged failure (detection) | 866 of 1166 | 74.27% | 71.69% to 76.70% | ±2.51 |
| Multi-agent: clean traces (false alarms) | 0 of 401 | 0.00% | 0.00% to 0.95% | ±0.47 |

The drone labels are the ALFA fault records, which are independent of AQ. With only 10 to 36 flights per group, the drone ranges are wide: for example, 0 false alarms in 10 no-fault flights still leaves a 95% range up to 27.75%. The multi-agent check uses the same MAST labels that build the AQ scores, so it is a consistency check, not an independent test; a clean trace has no flagged failure, so every skill scores 100. The self-driving filings have no separate fault label, so no detection rate is computed for them.

**Separation between faulty and healthy groups.**

| Comparison | Fault group mean Adjusted AQ | Reference mean Adjusted AQ | Adjusted gap | Linear gap | Gap added by safeguard |
|---|---|---|---|---|---|
| Drones: engine failure vs no fault | 38.50 | 93.13 | 54.63 | 43.30 | +11.33 |
| Drones: control-surface faults vs no fault | 72.86 | 93.13 | 20.27 | 16.21 | +4.06 |
| Drones: all fault flights vs no fault | 50.91 | 93.13 | 42.22 | 33.51 | +8.71 |
| Multi-agent AI: traces with a flagged failure vs clean traces | 56.23 | 100.00 | 43.77 | 31.31 | +12.46 |

**More tests: projection of the 95% confidence half-width.** This is a **projection, not a measured result**. It assumes each rate stays at the value observed today. Half-width means half the width of the Wilson 95% range, in percentage points.

| Cases tested (n) | Engine-failure detection (22 of 23) | Control-surface detection (5 of 13) | All-fault detection (27 of 36) |
|---|---|---|---|
| 13 (today: control-surface) | — | ±23.38 | — |
| 23 (today: engine-failure) | ±10.11 | ±18.48 | ±16.77 |
| 36 (today: all-fault) | — | — | ±13.66 |
| 50 | ±6.35 | ±13.02 | ±11.70 |
| 100 | ±4.27 | ±9.37 | ±8.38 |
| 250 | ±2.60 | ±5.99 | ±5.34 |
| 500 | ±1.81 | ±4.25 | ±3.79 |
| 1000 | ±1.27 | ±3.01 | ±2.68 |

| Rate | Cases needed for half-width under 10 points | Cases needed for half-width under 5 points |
|---|---|---|
| Drones: engine-failure detection (22 of 23 today) | 24 (1 more) | 76 (53 more) |
| Drones: control-surface detection (5 of 13 today) | 88 (75 more) | 361 (348 more) |
| Drones: all-fault detection (27 of 36 today) | 70 (34 more) | 286 (250 more) |

**Which skill broke first.**

| Domain | Units | Below-35 alerts | Most common alert dimension | All alert dimensions |
|---|---|---|---|---|
| Self-driving fleets | 4 | 2 | Containment | Containment 2 |
| Self-driving fleet-months | 87 | 53 | Containment | Containment 31, Recovery 15, Collective learning 5, Diversity & independence 2 |
| Drones: engine-failure flights | 23 | 22 | Containment | Containment 20, Diversity & independence 1, Recovery 1 |
| Drones: all fault flights | 36 | 27 | Containment | Containment 22, Diversity & independence 2, Collective learning 1, Failure detection 1, Recovery 1 |
| Multi-agent AI collections | 18 | 7 | Collective learning | Collective learning 5, Useful function 2 |
| Multi-agent AI traces | 1567 | 866 | Collective learning | Collective learning 464, Failure detection 226, Useful function 122, Recovery 45, Containment 7, Diversity & independence 2 |
| Live LLM runs | 2 | 1 | Containment | Containment 1 |

Physical systems (self-driving fleet-months and drone engine failures) most often tripped on Containment. Multi-agent AI most often tripped on Collective learning.

> These benefit metrics are exploratory. AQ Adjuster v1.0 is not an official safety rating or certification.

### 8.3 Head-to-head comparison against simpler baselines

To test what the bottleneck-adjusted formula adds beyond simpler scoring rules, `aq_head_to_head.py` compares **AQ Adjusted (v1.0)** against **Plain average (v1.0)**, **Equal-weight average**, **AQ Adjusted (equal weights)**, **Lowest skill only**, and **1,000 Dirichlet(1,…,1) random linear weightings** across all five committed datasets with both faulty and healthy units (`examples/head_to_head.json`, 2,000 stratified bootstrap resamples, fixed seeds).

| Dataset (faulty / healthy) | AQ Adjusted | Plain avg | Equal-wt avg | AQ Adj (eq) | Lowest skill | Δ AUC (AQ − Plain) | AQ rank vs 1,000 random |
|---|---|---|---|---|---|---|---|
| voraus-AD (755 / 419) | **0.9014** | 0.9007 | 0.8918 | 0.8929 | 0.8269 | +0.0008 [0.0003, 0.0015] | 90.4th pct (beats 904) |
| CMU ALFA UAV (36 / 10) | 0.9500 | 0.9500 | **0.9611** | **0.9611** | 0.9361 | 0.0000 [0.0000, 0.0000] | 42.2nd pct (beats 400, 43 ties) |
| NASA SMAP/MSL (105 / 105) | 0.7169 | 0.7157 | 0.7176 | **0.7181** | 0.6533 | +0.0012 [0.0000, 0.0034] | 45.7th pct (beats 454, 5 ties) |
| DROID lab-months (30 / 19) | 0.7228 | 0.8421 | **0.8833** | 0.7667 | 0.5719 | −0.1193 [−0.2123, −0.0439] | 29.0th pct (beats 289, 2 ties) |
| MAD/MAST (1,166 / 401, consistency check) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 (all tie) | 50.0th pct (all 1,000 tie) |

**Honest findings:**
- **AQ Adjusted beats Lowest skill only on all 4 independent datasets** (3 of 4 with 95% paired CI excluding zero: voraus-AD +0.0745, NASA +0.0636, DROID +0.1509; UAV +0.0139).
- **Against Plain average**, AQ Adjusted wins on voraus-AD (+0.0008, significant; TPR at 1% FPR rises from 50.60% to 54.04%), edges ahead on NASA (+0.0012, non-significant; TPR at 5% FPR rises from 24.76% to 28.57%), ties on UAV (0.9500), and **loses clearly on DROID** (−0.1193 AUC; continuous Spearman ρ across 76 lab-months −0.3841 vs −0.5425, across 13 labs −0.5989 vs −0.6264) because single-collector months trip the Diversity & independence safeguard on low-failure months (9 of 19, 47.37%).
- **Weight calibration:** Equal weights slightly outperform v1.0 weights on UAV, NASA and DROID, while v1.0 weights rank in the 90.4th percentile of random weights on voraus-AD. Neutral-50 placeholder dimensions (2 in voraus-AD and NASA, 1 in DROID) make weights on those dimensions rank-invariant. MAD/MAST is a consistency check only because scores derive from its labels.

### 8.4 Pre-registered v1.1 candidate (experimental) LODO weight calibration

To test whether data-fitted weights improve out-of-domain generalization over the provisional v1.0 weights `[18, 12, 22, 18, 16, 14]`, we pre-registered a leave-one-dataset-out (LODO) protocol in `calibration/PREREGISTRATION.md` (commit `928c65a`, SHA-256 `8670e927f3ec4f6adcdc4a31f24382af5e217c3f0d874da819f87f4d6cf7fda4`) before writing or running `aq_calibration_lodo.py` (`examples/calibration_lodo.json`). Across the 4 independent binary datasets (MAD/MAST excluded as circular), each fold fits weights on 3 datasets (5,254 candidates: 5,000 seeded Dirichlet + 252 simplex grid + v1.0 + equal, maximizing equal-dataset-weighted mean training Adjusted AQ AUC) and tests on the unseen 4th dataset with 2,000 paired stratified bootstrap resamples.

**Pre-registered verdict: `not supported; keep v1.0`.** The tuned `v1_1_weights_candidate` won only 1 of 4 held-out folds (NASA SMAP/MSL `+0.0005` [−0.0027, +0.0034]) and lost on 3 of 4 (CMU ALFA UAV `−0.0556` [−0.1389, +0.0056], voraus-AD `−0.0235` [−0.0337, −0.0142], DROID `−0.2211` [−0.3193, −0.1386]), giving a 4-fold mean ΔAUC of **`−0.0749`** (95% CI `[−0.1061, −0.0490]`). Jointly tuning threshold and slope also failed (`not supported; keep v1.0`, 1 win / 3 losses, mean ΔAUC `−0.0575` `[−0.0802, −0.0379]`). Fitted weights were unstable across folds (mean pairwise L1 distance `88.13`, cosine similarity `0.6090`), concentrating 67%–75% weight on Useful function whenever DROID was in training and collapsing to 4.1% when DROID was held out. By contrast, equal-weight Adjusted AQ beat v1.0 on 3 of 4 folds (mean ΔAUC `+0.0119` `[+0.0030, +0.0244]`) and beat tuned weights on all 4 folds.

**Separate pre-declared experiment (DROID Diversity safeguard rule):** Exempting DROID's collector-count `diversity_independence` score from triggering the `< 35` bottleneck safeguard (while keeping it at weight 18 in Linear AQ) increased DROID binary ROC AUC from **0.7228 to 0.8474** (ΔAUC `+0.1246` `[+0.0491, +0.2229]`), reduced low-failure false alarms from **47.37% (9/19) to 5.26% (1/19)**, and improved 76-month Spearman ρ from **−0.3841 to −0.5529** (Δρ `−0.1688` `[−0.2716, −0.0839]`; 13-lab ρ unchanged at `−0.5989`). AQ v1.0 in `aq_formula.py` remains unchanged.

### 8.5 Pre-registered fresh-dataset confirmation (H1 equal weights, H2 diversity_setup_exempt)

To confirm the two exploratory hints from Section 8.4 on fresh, never-before-used public data, we locked `calibration/PREREGISTRATION_FRESH.md` (commit `317bee3`, SHA-256 `009b6c5c2ac09bdd66c93b9ec1dfe11bf8685bc73010ed6e181b4e5a03942742`) before writing or running `aq_confirm_fresh.py` (`examples/confirm_fresh.json`). Three fresh datasets (1,174 evaluated units) were scored strictly from training/baseline-normal envelopes: **UCI Robot Execution Failures** (399 runs: 334 faulty, 65 healthy; ROC AUC v1.0 `0.9421`, `<35` detection `83.83%`, false alarm `13.85%`), **SKAB water-circulation testbed** (68 physical segments: 34 faulty, 34 healthy; v1.0 AUC `0.5692`, `<35` detection `97.06%`, false alarm `82.35%` due to inter-run baseline drift), and **NASA C-MAPSS turbofan degradation** (707 official test engines: 159 `RUL <= 30`, 548 `RUL > 30`; v1.0 AUC `0.7603`, where single-condition test cells FD001/FD003 produce `Diversity = 0` from data-collection setup).

- **H2 (`diversity_setup_exempt` on NASA C-MAPSS): CONFIRMED.** Exempting test-cell Diversity from triggering `<35` reduced healthy false alarms from **28.65% (157/548) to 0.55% (3/548)** (−28.10 pp, non-overlapping 95% Wilson CIs), raised ROC AUC from **0.7603 to 0.8110** (ΔAUC `+0.0507` `[+0.0340, +0.0687]`), and improved Spearman ρ vs `-RUL` from **0.4810 to 0.5416**.
- **H1 (Equal weights vs v1.0): NOT CONFIRMED.** Equal weights won 3/3 fresh datasets (`0.9468`, `0.5701`, `0.7631`), but pooled macro-average ΔAUC was `+0.0028` `[−0.0014, +0.0069]` (CI includes zero). Under the secondary sensitivity check with H2 applied on C-MAPSS, pooled ΔAUC was `+0.0061` `[+0.0016, +0.0110]` (real but small). AQ v1.0 weights remain unchanged.
- **Head-to-head replication:** AQ v1.0 beat `lowest_skill` on 2/3 fresh datasets (UCI Robot `0.9421` vs `0.9158`, C-MAPSS `0.7603` vs `0.5831`; lost on SKAB `0.5692` vs `0.6535`) and beat `plain_average` on 1/3 (UCI Robot `0.9421` vs `0.9395`; near-tie on SKAB; beat plain average on C-MAPSS once H2 is applied: `0.8110` vs `0.8096`).

### 8.6 Round 3 validation: SWE-bench, SMD, slow-fault drift check, and v1.1 candidate on CWRU (Dec 26, 2026)

Five additional public datasets were added in Round 3, bringing the public repository to **17 real-world datasets, 169,990 records analyzed** (77,509 scored units), and **274 passing unit tests**:

1. **SWE-bench AI coding agents (`examples/real_world_swebench_validation.json`, commit `5eab3e1`).** Across 219 Lite and Verified submissions (92,700 task evaluations), **Diversity & independence** was the top breaking skill (49 of 93 alerts), flagging 16 agents with ≥50% overall resolve rate that collapsed on one major repository (e.g., `20241125_enginelabs`: 51.8% overall, 0% on `sphinx-doc/sphinx`). Across 33 agents matched from Lite to held-out Verified with zero fitting, AQ predicted held-out worst-repo collapse better than a plain average or raw solve rate (Spearman ρ 0.8586 vs 0.8278 and 0.8478; binary ROC AUC 0.8860 vs 0.8566), whereas raw Lite solve rate remained best for predicting overall Verified resolve rate (ρ 0.9903 vs 0.9477).
2. **Server Machine Dataset — SMD (`examples/real_world_smd_validation.json`, commit `ccf7a0d`).** Across 28 production servers (327 outage segments vs 327 matched normal windows = 654 windows), AQ flagged 139/327 outages (42.51%) vs 19/327 normal windows (5.81%), with **Recovery** as the top breaking skill (77/139 alerts) and 12 hidden-risk catches (Linear AQ ≥ 70). Head-to-head ROC AUC tied the plain average (0.7944 vs 0.7943) and beat lowest-skill-only (0.6954). In-range outages were largely missed (2/109 vs 137/218 out-of-range).
3. **Pre-registered slow-fault drift candidate (`calibration/PREREGISTRATION_SLOWFAULT.md`, commit `cbf863b`; `examples/slowfault_confirmation.json`, commit `39694bc`).** On the known NASA SMAP/MSL contextual-fault weakness (**S2**), the drift check was **CONFIRMED**: detection rose from 1/43 to 11/43 with 0/43 matched-normal false alarms and ROC AUC rose from 0.5370 to 0.7488 (+0.2117). On two fresh bearing datasets (**S1**: NASA IMS 228 windows, FEMTO/PRONOSTIA 486 windows), the check was **NOT CONFIRMED** (IMS ΔAUC −0.0017, FEMTO ΔAUC +0.0059, pooled +0.0021 [−0.0011, +0.0053]; FEMTO FAR +2.47 pp). The drift check remains an experimental candidate.
4. **Pre-registered AQ v1.1 candidate (`diversity_setup_exempt`) on CWRU bearings (`calibration/PREREGISTRATION_V11.md`, commit `ab8a7de`; `aq_formula_v11.py`; `docs/V1_1.md`; `examples/real_world_v11_validation.json`, commit `3893f96`).** **CONFIRMED:** healthy false alarms dropped from 70/70 (100%) to 0/70 (0%) while maintaining 492/492 (100%) fault detection (ROC AUC 1.0000 for both; healthy-vs-faulty gap widened 43.66 → 62.91). Combined with NASA C-MAPSS, this provides two pre-registered confirmations; SWE-bench establishes the guardrail that Diversity must never be exempted when it reflects real system behavior. By owner decision on Dec 26, 2026, v1.1 remains a **candidate** pending further testing and v1.0 stays official.

### 8.7 Synthesis: where AQ Adjuster fits best

Across all 17 public datasets, a clear operational pattern emerges: **physical hardware failures** (robots, drones, AVs, spacecraft, pumps) break **Containment** first; **servers and rotating bearings** break **Recovery** first; **AI coding agents** break **Diversity & independence** first; and **planning/multi-agent AI** breaks **Failure detection** and **Collective learning** first. Because AQ ties a plain average on raw ROC AUC while consistently beating single-lowest-skill scoring and naming the exact bottleneck, its best-supported uses are: (1) an **explainability and triage layer** on top of existing anomaly detectors, (2) an **AI-agent benchmark report card** exposing hidden cross-repo collapse, (3) a **fleet health dashboard** naming the weakest skill per unit, and (4) **test-rig / data-collection QA** using the v1.1 candidate Diversity-setup declaration. Readiness gates and incident post-mortem templates have moderate support pending blind external pilots; insurer/underwriter risk summaries remain speculative until weights are calibrated and an independent tester validates the framework.


### 8.7 Round 4 (Jan 2027): Third v1.1 confirmation (Solar PV) and fresh slow-fault confirmation (UCR Anomaly Archive)

Two additional pre-registered fresh-data confirmations were executed under locked protocols pushed before scoring, bringing the public repository to **19 real-world datasets, 172,607 records analyzed** (**80,126 scored units**), and **304 passing unit tests**:

1. **AQ v1.1 `diversity_setup_exempt` — Third Fresh Confirmation on Solar PV Plant (`calibration/PREREGISTRATION_ROUND4_V11.md`, commit `c933df6`; `examples/real_world_round4_v11_validation.json`, commit `8c2e23e`): CONFIRMED.** On 2,117 held-out 5-minute windows (1,860 healthy vs 257 faulty across 4 fault classes) from a real 5 kW grid-tie solar PV plant (Lazzaretti et al., *Sensors* 2020, Apache-2.0; `environment_or_site_count`), exempting setup-driven Diversity lowered healthy `<35` false alarms from **100.00% (1,860/1,860)** to **1.83% (34/1,860)** (−98.17 pp, non-overlapping 95% Wilson CIs) and raised ROC AUC from **0.9060 to 0.9069** (ΔAUC **+0.0009 [+0.0005, +0.0015]**), catching 170/257 faulty windows (Open Circuit 10/10, Shadowing 147/215, Degradation 13/23, Short-Circuit 0/9) and widening the healthy–faulty gap from +17.71 to +28.88 pts.
2. **Slow-Fault Drift Check (Candidate) — Fresh Confirmation on UCR Time Series Anomaly Archive (`calibration/PREREGISTRATION_ROUND4_SLOWFAULT.md`, commit `8145885`; `examples/real_world_round4_slowfault_validation.json`, commit `01e7a6f`): CONFIRMED.** Reusing the Round-3 drift statistic unchanged across all 250 KDD Cup 2021 series (500 paired windows), `<35` detection rose from **1.20% (3/250)** to **5.20% (13/250)** with **0.40% (1/250)** matched-normal false alarms (≤10% gate) and paired ΔAUC **+0.0201 [+0.0059, +0.0363]** (AUC 0.5868 → 0.6069; beats plain average 0.5868 and lowest-skill 0.5200). On the 176 strictly in-range anomalies (<5% outside envelope), drift lifted AUC by +0.0291 [+0.0107, +0.0515] yet 0/176 crossed `<35`, confirming that subtle waveform-shape/phase distortions remain an honest limit.

## 9. Reproducibility and Provenance

Run everything with:

\`\`\`bash
git clone https://github.com/jakh-cell/aq-adjuster.git && cd aq-adjuster
python3 -m unittest discover -s tests -v          # 304 tests
python3 aq_head_to_head.py --out examples/head_to_head.json --print-summary
python3 aq_calibration_lodo.py --out examples/calibration_lodo.json --print-summary
python3 aq_confirm_fresh.py --out examples/confirm_fresh.json --print-summary
python3 aq_live_benchmark.py --verify examples/aq_live_qwen2.5-0.5b_2026-12-21.json
python3 aq_live_benchmark.py --verify examples/aq_live_qwen2.5-1.5b_2026-12-21.json
python3 aq_validation_suite.py --out examples/validation_suite_report.json
python3 aq_av_dataset_validation.py --out examples/real_world_av_validation.json
python3 aq_alfa_uav_validation.py --out examples/real_world_uav_validation.json
python3 aq_multiagent_validation.py --out examples/real_world_multiagent_validation.json
\`\`\`

GitHub Actions CI runs the 304 unit tests, the benchmark and MCP self-tests, and a \`pip install\` smoke test on Python 3.10, 3.11 and 3.12. Floating-point totals use \`math.fsum\` so results are identical across these versions.

| File / artifact | SHA-256 |
|---|---|
| \`examples/aq_live_qwen2.5-0.5b_2026-12-21.json\` (integrity hash inside log) | \`2dad4a777938d22a017e11c48857893d88bff5417b59d9ed2731108c8aa74fac\` |
| \`examples/aq_live_qwen2.5-1.5b_2026-12-21.json\` (integrity hash inside log) | \`524a066de0feb34238860d566ae8953b35638641b61e5b8e9cf7555f4641c895\` |
| \`examples/validation_suite_report.json\` (file) | \`6b5841f7277806d635e7a5144aa5dbc2d0c81db698eaba8cc1318f824225cba7\` |
| Latin Hypercube sample (inside validation report) | \`3f4785c5a35a19f1fa5c7932041738a40e21fb6a5d3ce027676acc5c95d717c4\` |
| \`examples/real_world_av_validation.json\` (file) | \`4b25b7bf2850fe182971d61ad2e5a9538cca6798d7b0a5f870d2eeb5c1827d55\` |
| DR-AIR \`disengagement.event.dat.csv\` | \`6d3c94eacf9cd67bbb4de366cc57326062cde8e6aa948fd2ee2cc8a47b877f60\` |
| DR-AIR \`mile.dat.csv\` | \`2a033338cc154948ee74c02174666266ad162792e262f1d88aedd2c57cf00368\` |
| DR-AIR \`time.int.tab.csv\` | \`5ded2ad74fca86ae8d6b39214117a378a3500f40fb3c78b54382b533d26ea1b9\` |
| DR-AIR \`collision.event.dat.csv\` | \`54ee505bf4a0a1a80ebbabbc9adf6d66771785cb39a265a099a31468ba95a59f\` |
| \`examples/real_world_uav_validation.json\` (file) | \`04c775a4b72f3d9dc826ebf0ee0fecc59aa8bdf19e5b3cda5c111162663afcb6\` |
| ALFA \`processed.zip\` | \`02562756b9428aa24fbd27105f91687b38541ced8d5432766c14176573d0b4c9\` |
| \`examples/real_world_multiagent_validation.json\` (file) | \`9cbb0f5d76d9018c8a20e49766f48103aaa479f0ea564b993784543d9e498a97\` |
| \`examples/mad_mast_annotations.json\` (file) | \`afc4bfb68625436feaf7a15d6fe26f23024f5265a1d8c426494f3483912af13c\` |
| MAD \`MAD_full_dataset.json\` | \`d636ac63dfc1c6af2d312e862f4b7d383b62d3898d431ccd0e7a79d21d85406f\` |

Raw third-party datasets are downloaded and hash-checked by the scripts, not redistributed in the repository.

## 10. Limitations and Future Work

- Weights (18/12/22/18/16/14), the threshold 35 and the penalty slope 0.55 are provisional and uncalibrated.
- Live benchmark scores come from keyword and format heuristics on single runs of small models.
- Dataset mappings are retrospective proxies chosen by the author; each dataset lacks some signals the AQ dimensions describe (for example, ALFA logs no onboard detector output, and MAD has no task-success label).
- Future work: calibrate weights against outcomes, add human-scored live runs across more models and robots, and run authorized sandbox pilots with robotics and multi-agent teams.

## 11. How to Cite

\`\`\`bibtex
@software{korakianitis2026aqadjuster,
  author  = {Korakianitis, Jackson},
  title   = {AQ Adjuster: Operational Adversity Testing and Bottleneck-Capped Resilience Scoring for Autonomous and Multi-Agent Systems},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/jakh-cell/aq-adjuster/releases/tag/v1.0.0},
  license = {MIT}
}
\`\`\`

Machine-readable citation metadata: [\`CITATION.cff\`](../CITATION.cff).

## References

1. Korakianitis, J. (2026). *AQ Adjuster v1.0* [software]. https://github.com/jakh-cell/aq-adjuster
2. Zheng, S., Clark, J. M., Salboukh, F., Silva, P., da Mata, K., Pan, F., Min, J., Lian, J., King, C. B., Fiondella, L., et al. (2025). Bridging the data gap in AI reliability research and establishing DR-AIR. arXiv:2502.12386.
3. Min, J., Hong, Y., King, C. B., and Meeker, W. Q. (2022). *Journal of the Royal Statistical Society, Series C*, 71, 987–1013. (Cleaning of the California DMV records in DR-AIR.)
4. Keipour, A., Mousaei, M., and Scherer, S. (2021). ALFA: A dataset for UAV fault and anomaly detection. *The International Journal of Robotics Research*. doi:10.1177/0278364920966642. Dataset: doi:10.1184/R1/12707963.v1.
5. Cemri, M., Pan, M. Z., Yang, S., Agrawal, L. A., Chopra, B., Tiwari, R., Keutzer, K., Parameswaran, A., Klein, D., Ramchandran, K., Zaharia, M., Gonzalez, J. E., and Stoica, I. (2025). Why Do Multi-Agent LLM Systems Fail? NeurIPS 2025. arXiv:2503.13657.

### Note added Jan 1, 2027: v1.1 is official

On Jan 1, 2027, Jackson Korakianitis approved AQ Adjuster v1.1 as the official formula ([release v1.1.0](https://github.com/jakh-cell/aq-adjuster/releases/tag/v1.1.0)).

v1.1 adds one opt-in rule, the Diversity-Setup Exemption (`diversity_setup_driven` in `aq_formula.py`). It is off by default. With it off, results are exactly v1.0, bit-for-bit. When the caller declares that Diversity & independence is setup-driven, Diversity stays in Linear AQ but cannot trigger the `<35` safeguard. Weights, threshold, slope, bands, and the separate Evidence Confidence are unchanged.

Do not use the flag when Diversity reflects real system behaviour. SWE-bench is the counter-case. The rule passed three pre-registered fresh confirmations: C-MAPSS, CWRU, and Solar PV. The slow-fault drift check stays a separate candidate and is not part of v1.1. See `docs/V1_1.md` and `CHANGELOG.md`. The v1.0.0 release is unchanged.

*Exploratory analysis of public data. Not a safety certificate.*
