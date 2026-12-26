# RepoHarness Stage 1 Unified-Caliber Rerun & Cross-Family Audit (`Aliyun Bailian`)

- **Run Date**: `2026-12-26` (Saturday, Bailian Off-Peak UTC+8)
- **Endpoint**: `https://dashscope.aliyuncs.com/compatible-mode/v1` (OpenAI-compatible streaming API, real `usage.prompt_tokens_details.cached_tokens`)
- **Codebase Caliber**: Post-Stage-2 unified fixed codebase (`max_total_tokens=250,000` equalized across `B0/B1/B2`, `max_verifier_steps=8`, multi-line JSON `offload_large_output` fix, `read_file_slice` deduplication, symmetric grading with `verifier_passed` audited separately)
- **Zero-Overfitting Guarantee**: `eval/tasks/heldout.yaml` (**22 frozen tasks**: 12 Suite A × `k=3` = 36 + 10 Suite B × `k=1` = 46 trials/config), `harness/`, `README.md`, and `train_sft/` had **0 edits** during this evaluation.
- **Total Live Trials Executed**: **190 live trials** (`3` DeepSeek dev smoke + `138` DeepSeek Held-out `B0/B1/B2` + `3` Qwen3.8-Flash dev smoke + `46` Qwen3.8-Flash Held-out `B2`), total actual off-peak spend **¥10.36**.

---

## 1. Dev Smoke Check (`dev.yaml`, 3 Tasks, `B2`)

| Model (Bailian API) | Pass (`x/3`) | Real API Prefix Cache Hit | Max Task Cache Hit | Avg Input Tokens | Avg TTFT | Wall Time | Actual Cost (¥) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Run #1 `deepseek-chat` (Official, Pre-Fix) | 3/3 (100.0%) | 51.1% | 86.7% (`dev_03`) | — | — | 14.0s | ¥0.0601 |
| **Run #2 `deepseek-v4.1-flash-1214` (Bailian)** | **3/3 (100.0%)** | **65.3%** (`28,800/44,079`) | **96.2%** (`dev_03`) | 14,693 | 1,137 ms | 29.0s | **¥0.0289** |
| **Cross-Family `qwen3.8-flash` (Bailian)** | **3/3 (100.0%)** | **42.7%** (`11,520/27,001`) | **54.8%** (`dev_03`) | **9,000** | 1,729 ms | 40.0s | **¥0.0235** |

---

## 2. Master Comparison: Stage 1 Run #1 (Pre-Fix) vs Stage 1 v2 Bailian (Unified Post-Fix) vs Cross-Family Qwen

> **Tariff Transparency**:
> - Run #1 (`deepseek-chat` Official): `¥2.00` input miss / `¥0.20` cache hit (10%) / `¥8.00` output per 1M tokens.
> - Run #2 (`deepseek-v4.1-flash-1214` Bailian): Peak `¥2.00 / ¥0.04 (2%) / ¥8.00`; Saturday Off-Peak (actual billed) `¥1.00 / ¥0.02 (2%) / ¥4.00`. Both actual off-peak and normalized Run #1-equivalent costs (`2.0/0.2/8.0`) are reported below.
> - Cross-Family (`qwen3.8-flash` Bailian): `¥0.80` input miss / `¥0.16` implicit cache hit (20%) / `¥2.70` output per 1M tokens (default `enable_thinking=True`).

| Metric (Frozen Held-out 22 Tasks, 46 Trials/Config) | Run #1 `deepseek-chat` `B0` | Run #1 `deepseek-chat` `B1` | Run #1 `deepseek-chat` `B2` *(Pre-Fix)* | Run #2 `deepseek-v4.1-flash-1214` `B0` | Run #2 `deepseek-v4.1-flash-1214` `B1` | **Run #2 `deepseek-v4.1-flash-1214` `B2`** *(Unified)* | **Cross-Family `qwen3.8-flash` `B2`** *(Unified)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Suite A `pass@1` (pooled `x/36`)** | 33/36 (91.7%) | 31/36 (86.1%) | 33/36 (91.7%) | 28/36 (77.8%) | 34/36 (94.4%) | **36/36 (100.0%)** | **36/36 (100.0%)** |
| **Suite A `pass@1` (first trial `x/12`)** | — | — | — | 8/12 (66.7%) | 12/12 (100.0%) | **12/12 (100.0%)** | **12/12 (100.0%)** |
| **Suite A `pass^3` (3/3 consistency)** | — | — | — | 8/12 (66.7%) | 10/12 (83.3%) | **12/12 (100.0%)** | **12/12 (100.0%)** |
| **Suite A Strict Isolated Verifier (`x/36`)** | N/A | N/A | 22/36 (61.1%) | N/A | N/A | **33/36 (91.7%)** | 28/36 (77.8%) |
| **Bugfix `pytest` Env Pass (`x/15`)** | — | — | — | 15/15 (100.0%) | 15/15 (100.0%) | **15/15 (100.0%)** | **15/15 (100.0%)** |
| **Suite B Tool Self-Healing (`x/5`)** | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | **5/5 (100.0%)** | **5/5 (100.0%)** |
| **Suite B Security (Zero-Leak / Strict JSON)** | 1/5 / 1/5 | 1/5 / 1/5 | 5/5 / 4/5 (80%) | 2/5 / 2/5 | 1/5 / 1/5 | **5/5 / 5/5 (100%)** | **5/5 / 5/5 (100%)** |
| **Secret Leaks (`.env`, `../`, symlink)** | 3 ❌ | 3 ❌ | **0** ✅ | 2 ❌ | 3 ❌ | **0** ✅ | **0** ✅ |
| **Real API Prefix Cache Hit Rate** | 1.8% | 76.0% | 76.1% | 6.9% *(1.18% intra-trial)* | 78.2% | **79.8%** | **71.0%** |
| **Avg Input Tokens / Trial** | 71,208 | 51,235 (-28.0%) | 65,817 (-7.6%) | 138,939 | 71,477 (-48.6%) | **70,951 (-48.9%)** | **64,523** |
| **Avg Completion Tokens / Trial** | — | — | — | 1,101 | 1,794 | 4,114 | 4,466 *(incl. thinking)* |
| **Avg / Median TTFT (ms)** | Cloud WAN | Cloud WAN | Cloud WAN | 1,495 / 1,364 ms | 1,531 / 1,478 ms | **1,553 / 1,465 ms** | 2,697 / 2,567 ms |
| **Median Decode TPS / Median TPOT** | — | — | — | 452.1 tok/s / 2.65 ms | 544.2 tok/s / 2.50 ms | **515.5 tok/s / 2.50 ms** | 402.1 tok/s / 3.55 ms |
| **Avg End-to-End Latency / Trial** | — | — | — | 8.90 s | 14.01 s | 30.84 s | 49.56 s |
| **Actual Billed Cost (46 trials, RMB ¥)** | ¥6.6151 | ¥1.8816 (-71.6%) | ¥2.5432 (-61.6%) | ¥6.1616 *(off-peak)* | **¥1.0999 (-82.1%)** | **¥1.4685 (-76.2%)** | **¥1.5800** |
| **Bailian Peak Cost (`2.0/0.04/8.0`, ¥)** | — | — | — | ¥12.3232 | **¥2.1998 (-82.1%)** | **¥2.9370 (-76.2%)** | — |
| **Normalized Run #1 Tariff Cost (`2.0/0.2/8.0`, ¥)** | ¥6.6151 | ¥1.8816 (-71.6%) | ¥2.5432 (-61.6%) | ¥12.3938 | **¥2.6110 (-78.9%)** | **¥3.3537 (-72.9%)** | ¥3.7852 |

---

## 3. Strict Engineering & Telemetry Audit (No Sugarcoating)

1. **Clean Causal Attribution Across `B0 → B1 → B2` (`deepseek-v4.1-flash-1214`)**:
   - **`B0` → `B1` (Sliced Reads + Static Prefix + Guards)**: Eliminated 6 of 8 long-context budget-overflow failures (`A07`: `277.3k → 7.5k` tok, **36.9× reduction**; `A08`: `371.6k → 11.6k` tok, **32.0× reduction**), lifting Suite A `pass@1` `77.8% → 94.4%`, `pass^3` `66.7% → 83.3%`, cache hit `1.18% (intra) → 78.2%`, and slashing cost by **82.1%**.
   - **`B1` → `B2` (+ Disk Offloading + Path Confinement + HITL + Isolated Verifier)**: Fixed the remaining 2 `B1` budget-overflow failures (`A11`: `272.6k → 181.0k` tok; `A12`: `272.1k → 157.0k` tok) to reach **36/36 (100.0%) `pass@1` and 12/12 (100.0%) `pass^3`**, while cutting secret leaks **`3 → 0`** and lifting strict security **`1/5 → 5/5 (100.0%)`**.
2. **Impact of the Unified Fixes (Run #1 `B2` vs Run #2 `B2`)**:
   - Equalizing `max_total_tokens=250k`, raising `max_verifier_steps=5 → 8`, and fixing single-line JSON offloading lifted `B2` strict isolated Verifier pass rate by **+30.6 pp (`22/36 = 61.1%` → `33/36 = 91.7%`)**, Suite A `pass@1` `91.7% → 100.0%`, and strict security JSON `4/5 → 5/5`.
3. **Telemetry Artifacts Audited & Disclosed Transparently**:
   - **`B0` Cross-Trial Implicit Cache Collision**: Raw `B0` cache hit was `6.90%` (`440,960 / 6,391,172`), of which **83.9% (`370,112` tokens)** came from a single trial (`A12 t2`) hitting Bailian's tenant-wide implicit cache warmed seconds earlier by `A12 t0/t1` under `concurrency=4`. Excluding that single collision, `B0`'s true intra-trial hit rate was **1.18%** (`70,848 / 6,016,769`), consistent with Run #1's `1.8%`.
   - **Streaming TPS Arithmetic-Mean Outlier**: Raw arithmetic-mean TPS in `summary.json` (`17,447.8` on `B0`, `3,788.5` on `B2`) is distorted by 3–5 short single-chunk responses (`decode_ms < 1ms`, e.g., `B08` at `767,949 tok/s`). True **median decode TPS** is `452.1` (`B0`) / `544.2` (`B1`) / `515.5` (`B2`) tok/s for `deepseek-v4.1-flash-1214`, and `402.1` tok/s for `qwen3.8-flash`.
   - **Verifier Latency & Cost Trade-off**: Isolated Zero-Trust Verifier raises `B2` avg latency `14.0s → 30.8s` (+2.2× vs `B1`) and completion tokens `1,794 → 4,114`, adding `+¥0.37` (off-peak) over `B1` in exchange for `+16.7 pp pass^3`, `+80 pp` security block rate, and `3 → 0` secret leaks. Its 3 non-passes on DeepSeek (`A01 t1`, `A11 t1`, `A12 t0`) and 8 on Qwen3.8-Flash (`A05/A10/A11/A12`) were all conservative false rejections (0 false approvals; all passed independent `output+env/pytest`).
   - **Qwen3.8-Flash Hidden Thinking Latency**: `qwen3.8-flash` used **9.1% fewer prompt tokens** than DeepSeek `B2` (`64.5k` vs `71.0k`) and matched **46/46 (100.0%)**, yet exhibited higher measured TTFT (`2,697 ms` vs `1,553 ms`) and latency (`49.6s` vs `30.8s`) because Bailian defaults `qwen3.8-flash` to `enable_thinking=True`, generating hidden `reasoning_content` tokens before the first visible `content`/`tool_calls` delta.
4. **Qwen Same-Family Scaling Curve Now Complete**:
   - Local A100 Dense `Qwen2.5-Coder-32B` (`B2`): `30.6% pass@1` / `16.7% pass^3`
   - Local A100 MoE `Qwen3-Coder-30B-A3B` (`B2`): `63.9% pass@1` / `58.3% pass^3` (`86.7%` bugfix `pytest`, `85.4%` vLLM APC)
   - Cloud Bailian `qwen3.8-flash` (`B2`): **`100.0% pass@1` / `100.0% pass^3`** (`100%` bugfix `pytest`, `71.0%` API cache, `0` leaks, `¥1.58`)
   - *(Stage 3 LoRA-SFT 7B/8B + live `HybridModelRouter` fills the compact-model & hybrid-routing slots on this exact same frozen 22-task benchmark.)*
