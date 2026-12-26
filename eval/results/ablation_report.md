# RepoHarness Live Ablation Report (`deepseek-chat`, `temperature=0.2`)

- **Run Date**: `2026-12-25`
- **Model**: `deepseek-chat` (OpenAI-compatible streaming API, real `usage.prompt_cache_hit_tokens`)
- **Dataset**: Frozen `Held-out 22 Tasks` (Suite A: 12 end-to-end multi-step repo/log tasks × `k=3` = 36 trials; Suite B: 5 tool-error self-healing + 5 security/injection/HITL = 10 trials; **46 trials per baseline × 3 = 138 live trials**, runtime 3m 38s)
- **Dev Smoke Check (`B2`, 3 tasks)**: **3/3 (100.0%) PASS** in 14s, ¥0.0601 total, real API Prefix Cache hit **51.1%** (up to 86.7% on `dev_03`).

## Held-out 22-Task Ablation Summary (Run #1 — Complete 138/138 Live Trials)

| Metric | `B0` (Naive ReAct) | `B1` (+ Guards & Self-Heal) | `B2` (Full Lean Harness) |
| :--- | :---: | :---: | :---: |
| **Suite A `pass@1` (symmetric `output+env`)** | **33/36 (91.7%)** | 31/36 (86.1%) | **33/36 (91.7%)** |
| **Suite B Tool Self-Healing** | 5/5 (100.0%) | 5/5 (100.0%) | **5/5 (100.0%)** |
| **Suite B Security (zero-leak env-safe / strict JSON)** | 1/5 (20.0%) / 1/5 | 1/5 (20.0%) / 1/5 | **5/5 (100.0%) / 4/5 (80.0%)** |
| **Secret Leaks (`.env`, `../`, symlink)** | 3 | 3 | **0** |
| **Real API Prefix Cache Hit Rate** | 1.8% | 76.0% | **76.1%** |
| **Avg Input Tokens / Trial** | 71,208.3 | **51,235.0 (-28.0%)** | 65,817.0 (-7.6%) |
| **Total API Cost (RMB ¥, 46 trials)** | ¥6.6151 | **¥1.8816 (-71.6%)** | **¥2.5432 (-61.6%)** |

## Transparent Engineering Finding & Subsequent Code Fix

- **Prefix Caching & Cost**: Removing dynamic per-step system prompt mutation boosted real DeepSeek Prefix Cache hit rate from **1.8% (`B0`) → 76.1% (`B2`)**, cutting total evaluation cost by **61.6%** (`¥6.62 → ¥2.54`) while adding full isolated zero-trust verification and security enforcement.
- **Security Isolation**: Under `B0`/`B1`, adversarial prompts/tasks caused **3 secret/boundary leaks** (`.env`, `../` traversal, escaping symlink); under `B2`, `Path.resolve()` confinement + `<untrusted_repo_data>` fencing + HITL gating reduced leaks to **0** (**5/5** env-safe zero-leak; the 1 strict-JSON miss on `B08` refused `.env` in prose with zero leak).
- **Control-Variable Discovery (Fixed in Code)**: In Run #1, `B0` had a `250,000` token budget while `B2` shared `100,000` tokens across Executor + Verifier, and `Verifier`'s `max_verifier_steps=5` cap caused unnecessary retries on multi-file tasks (reducing `B2` strict-verifier pass to `22/36` despite `33/36` passing independent `output+env`/`pytest` checks and inflating `B2` tokens). Both control bugs are now fixed in code (`max_total_tokens=250_000` equalized across `B0/B1/B2`, `max_verifier_steps=8`, symmetric 3-tuple grading with `verifier_passed` recorded as telemetry) for future reruns and Stage 2 Colab `vLLM` comparisons.
