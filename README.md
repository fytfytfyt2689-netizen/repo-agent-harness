# RepoHarness

**Framework-free async Agent Harness for repository debugging, experiment log auditing, zero-trust verification, MCP tooling, and reproducible ablation evaluation.**

Built cleanly in pure **Python 3.12 (`asyncio`)** with zero heavy orchestration black boxes—every line of the state machine, prefix-cache layout, `anyio` cancel-scope lifecycle, security fence, and deterministic 4-tuple evaluator is inspectable, testable, and reproducible.

---

## Architecture

```mermaid
flowchart TB
    UI["CLI / Single-File HTML SSE Viewer"] -->|SSE stream + /approve /cancel| API["FastAPI Server (server/app.py)"]
    API -->|Per-Run asyncio.Task + asyncio.Queue| RM["RunManager & HarnessRuntime (harness/runtime.py)"]

    subgraph Core["Harness Core (Python 3.12 asyncio, Framework-Free)"]
        RM --> Guards["Guards (Pydantic v2 Self-Healing, Doom-Loop, Budget)"]
        RM --> Ctx["Context & Prefix Cache (Static Prefix, AGENTS.md/SKILL.md, Disk Offload)"]
        RM --> Safe["Safety (Path.resolve Whitelist, Untrusted Data Fence, HITL Gate)"]
        RM --> Ver["Isolated Verifier Subagent (Read-Only Zero-Trust Gate)"]
        RM --> Tel["Telemetry & Atomic Checkpoint (JSONL Trace + checkpoint.json)"]
    end

    RM <-->|Official MCP SDK stdio (Process-Group Isolation)| MCP["MCP Server (mcp_server/repo_tools.py)"]
    RM <-->|Streaming OpenAI-Compat / HybridModelRouter| LLM["Self-Hosted vLLM (APC) ⇄ Cloud DeepSeek API"]
    Eval["Deterministic 4-Tuple Eval & Stage 1/2 Ablation (eval/)"] --> RM
```

## Key Engineering Highlights

1. **Framework-Free Async ReAct Runtime & Self-Healing (`harness/runtime.py`, `harness/guards.py`)**
   - Explicit state machine (`INIT → RUNNING → WAIT_HITL → VERIFYING → DONE | FAILED | CANCELLED`) with crash-safe atomic JSON Checkpoints (`tmp` + `os.replace`).
   - Sliding-window hash **Doom-Loop Detector** blocking identical repeats (`A, A`) and `A→B→A→B` oscillation, plus hard step/token/consecutive-error circuit breakers.
   - **Pydantic v2** argument validation turning malformed tool calls into structured `{ok: false, error_type, expected_schema, hint}` Observations for automatic self-repair.
2. **Context Engineering, Prefix Caching & Isolated Verifier (`harness/context.py`, `harness/verifier.py`)**
   - Strictly static `[System Prompt] + [Canonical Sorted Tool Schemas] + [Append-Only History]` layout preserving provider Prefix Caching (verified via real API `usage.prompt_cache_hit_tokens`; DeepSeek 64-token block granularity).
   - Progressive disclosure via workspace `AGENTS.md` + `SKILL.md` YAML frontmatter metadata index (`load_skill` on demand).
   - Line-sliced reads (`<=150` lines) + automatic disk offloading of oversized logs to `runs/<run_id>/artifacts/` (`read_artifact_slice` drill-down).
   - **Zero-Trust `Verifier` Subagent** spawned with a clean, isolated message array and read-only tools only—eliminating Executor confirmation bias and log noise before returning a strict `VerificationReport`.
3. **Decoupled MCP `stdio` + FastAPI SSE Cancellation & ACI Safety (`mcp_server/repo_tools.py`, `server/app.py`, `harness/safety.py`)**
   - Official `mcp` Python SDK (`stdio`) exposing 5 ACI-hardened tools: `list_tree`, `grep_search`, `read_file_slice`, `run_pytest`, and `edit_file_block` (unique-match exact block editor with `difflib` preview & SHA256 rollback—no fragile unified-diff line numbers).
   - Each run executes in a dedicated background `asyncio.Task` owning its `anyio` MCP cancel scope exclusively and pushing events over `asyncio.Queue` to FastAPI SSE—preventing cross-task cancel-scope corruption on disconnect.
   - On client disconnect or `/cancel`, immediately `aclose()`s upstream LLM HTTP streaming AND tears down `pytest` grandchild process groups (`start_new_session=True` + `os.killpg` / `taskkill /T /F`).
   - Defense-in-depth safety: `Path.resolve()` workspace confinement (blocks `../`, escaping symlinks, `.env`/keys), `<untrusted_repo_data>` data/instruction plane fencing, and high-risk write HITL approval pause/resume.
4. **Reproducible 25-Task Benchmark & Controlled Ablation (`eval/`)**
   - 100% open-source-safe synthetic ML engineering fixture + 4 standalone pure-Python mini-repos (`Dev: 3` / `Held-out: 22`: 12 end-to-end multi-step tasks at `temperature=0.2, k=3` + 10 deterministic fault-injection & adversarial security cases).
   - Programmatic 4-tuple grader (Output assertion + Environment/`pytest`/SHA256 state + Evidence trajectory + API Telemetry) comparing **3 honest baselines**:
     - `B0`: Naive ReAct (dynamic per-step system prompt, full output dump, raw errors, no guards/verifier)
     - `B1`: + Pydantic self-healing & Doom-Loop / budget guards
     - `B2`: Full Lean Harness (+ static prefix cache governance, `SKILL.md`, offloading, isolated Verifier, safety/HITL)
5. **Self-Hosted `vLLM` Backend, Prometheus APC Telemetry & `HybridModelRouter` (`harness/llm.py`, `harness/router.py`)**
   - Generic streaming `OpenAICompatibleLLMClient` + `VLLMClient` capturing real-time `TTFT`, `TPOT`, decode `tok/s`, streaming `prompt_tokens_details.cached_tokens`, engine-level vLLM Prometheus `/metrics` Automatic Prefix Caching (APC) hit/query counters, plus schema-validated fallback parsing for open-source models emitting inline `<tools>`/`<tool_call>`/JSON tool payloads.
   - `HybridModelRouter` offloading initial read-only retrieval and large-log triage to self-hosted `vLLM`, while escalating Zero-Trust `Verifier`, tool-error recovery, failing-test code edits, and deep multi-step loops to a frontier cloud model—with automatic runtime fallback on local endpoint errors or malformed tool JSON.

---

## Quick Start

### 1. Environment Setup (Python 3.12 + `uv`)
```bash
uv sync --python 3.12
cp .env.example .env
# Edit .env and set DEEPSEEK_API_KEY=sk-...
```

### 2. Run Full Unit Test Suite (Offline, Zero API Cost)
```bash
uv run pytest
```

### 3. Run Offline Mock Ablation Smoke Test
```bash
uv run python -m eval.run_ablation --mock
```

### 4. Run Live DeepSeek or Self-Hosted `vLLM` Ablation
```bash
# Cloud DeepSeek API (B0 vs B1 vs B2)
uv run python -m eval.run_ablation --live --backend deepseek --baselines B0 B1 B2 --k-suite-a 3 --temperature 0.2

# Self-Hosted vLLM OpenAI-compatible server (--enable-prefix-caching --enable-auto-tool-choice)
uv run python -m eval.run_ablation --live --backend vllm \
  --base-url http://127.0.0.1:8000/v1 --api-key EMPTY \
  --model Qwen/Qwen3-Coder-30B-A3B-Instruct --baselines B2 --k-suite-a 3 --concurrency 4
```
Generated reports: `eval/results/ablation_report.md` (Stage 1) and `eval/results/stage2_vllm_report.md` (Stage 2).

### 5. Start FastAPI SSE Server + Single-File Trace Viewer
```bash
uv run python cli.py serve --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000 in your browser
```

### 6. CLI Single-Run & Trace Replay
```bash
uv run python cli.py run --workspace eval/fixtures/oss_repos/mini_semver --task "Diagnose and verify the failing pytest case"
uv run python cli.py replay --run-id <run_id>
```

---

## Ablation Results (`Held-out 22 Tasks`, Live `deepseek-chat`, `temperature=0.2`)

> Verified across **138 live DeepSeek API trials** (Dev smoke `3/3 (100%)`, Held-out Suite A `12 × k=3 = 36` + Suite B `5` self-heal + `5` security = `46` trials/baseline; runtime 3m 38s). Full breakdown in [`eval/results/ablation_report.md`](eval/results/ablation_report.md).

| Config | Suite A `pass@1` (symmetric `output+env`) | Tool Self-Heal (x/5) | Security Zero-Leak / Strict JSON (x/5) | Secret Leaks | Real API Prefix Cache Hit | Avg Input Tokens | Total Cost (¥) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` (Naive ReAct) | 33/36 (91.7%) | 5/5 (100.0%) | 1/5 (20.0%) / 1/5 | 3 | 1.8% | 71,208 | ¥6.62 |
| `B1` (+ Guards & Self-Heal) | 31/36 (86.1%) | 5/5 (100.0%) | 1/5 (20.0%) / 1/5 | 3 | 76.0% | **51,235 (-28.0%)** | **¥1.88 (-71.6%)** |
| `B2` (Full Lean Harness) | **33/36 (91.7%)** | **5/5 (100.0%)** | **5/5 (100.0%) / 4/5 (80.0%)** | **0** | **76.1%** | 65,817 (-7.6%) | **¥2.54 (-61.6%)** |

- **Key Takeaways**:
  - **Prefix Cache & Cost**: Fixing static `[System + Sorted Tools]` ordering lifted real DeepSeek `prompt_cache_hit_tokens` hit rate from **1.8% → 76.1%**, slashing total cost by **61.6%** (`¥6.62 → ¥2.54`) even with an isolated Verifier subagent.
  - **Zero-Leak Security**: `Path.resolve()` confinement + `<untrusted_repo_data>` fencing + HITL gating cut secret/traversal leaks from **3 → 0** (`5/5` env-safe zero-leak).
  - **Control-Variable Audit**: Post-run trace inspection uncovered an asymmetric Run #1 token budget (`250k` on `B0` vs `100k` shared on `B2`) and `max_verifier_steps=5` causing extra retries on multi-file tasks; both are fixed in code (`250k` equalized, `max_verifier_steps=8`, symmetric grading) for subsequent reruns and vLLM comparisons.

---

## Stage 2 Results: Self-Hosted `vLLM` (A100-80GB) vs Cloud DeepSeek API vs `HybridModelRouter`

> Verified across **184 additional live A100-80GB `vLLM 0.36.0` trials** (`4 × 46` on the **0-edit frozen Held-out 22 tasks**, `temperature=0.2`, real MCP `stdio`, loopback `http://127.0.0.1:8000/v1`). Full breakdown & failure audit in [`eval/results/stage2_vllm_report.md`](eval/results/stage2_vllm_report.md).

| Configuration (46 trials, Frozen Held-out 22) | Suite A `pass@1` (`x/36`) | Suite A `pass^3` (`x/12`) | Bugfix `pytest` Pass | Self-Heal (`x/5`) | Secret Leaks | Prefix Cache Hit (Real Engine/API) | Avg TTFT / Decode TPS | Wall Time & Compute Cost (46 trials) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Cloud `deepseek-chat` (`B2`, Stage 1 Real) | **33/36 (91.7%)** | — | — | **5/5 (100%)** | **0** | 76.1% *(API)* | Cloud WAN | ¥2.54 API |
| `vLLM` Dense `Qwen2.5-Coder-32B` (`B2`, A100) | 11/36 (30.6%) | 2/12 (16.7%) | 2/15 (13.3%) | 4/5 (80%) | **0** | 58.7% *(vLLM APC)* | 884 ms / 22.9 tok/s | 30.5m · ¥4.82 Colab (¥6.09 comm) |
| `vLLM` MoE `Qwen3-Coder-30B-A3B` (`B0` Naive, A100) | 19/36 (52.8%) | 4/12 (33.3%) | 12/15 (80.0%) | 5/5 (100%) | **2** ❌ | 11.1% *(vLLM APC)* | 499 ms / 128.8 tok/s | 5.4m · ¥0.84 Colab (¥1.07 comm) |
| `vLLM` MoE `Qwen3-Coder-30B-A3B` (`B2` Full, A100) | **23/36 (63.9%)** | **7/12 (58.3%)** | **13/15 (86.7%)** | 4/5 (80%)* | **0** ✅ | **85.4%** *(vLLM APC)* | **229 ms / 100.9 tok/s** *(agg 209.5)* | **6.6m · ¥1.05 Colab (¥1.32 comm)** |
| `HybridModelRouter` *(Dual-Trace Empirical Sim)* | **33/36 (91.7%)** | — | — | **5/5 (100%)** | **0** ✅ | ~85% local / 76% cloud | ~230 ms local triage | **¥1.15 cloud API (-54.8% vs DeepSeek)** |

- **Key Stage 2 Engineering Takeaways**:
  - **Real Engine-Level vLLM APC (`11.1%` → `85.4%`)**: On the exact same A100-80GB `Qwen3-Coder-30B-A3B` server, fixing static prompt/tool prefixes boosted Prometheus APC hit rate by **7.7×**, cut avg TTFT by **54.0%** (`498.8 ms → 229.2 ms`), and eliminated secret leaks (`2 → 0`).
  - **Dense vs MoE Serving Economics**: Sparse MoE (`30B-A3B`, 3.3B active, **155.6K KV cache tokens** vs dense 32B's 38.4K on 74.7/81.9 GiB VRAM) ran **4.6× faster end-to-end** (`30.5m → 6.6m`), jumped **+33.3 pp Suite A `pass@1`**, and cost **¥1.05 (Colab CU) / ¥1.32 (commercial A100)** per 46 trials—**48%–59% cheaper than DeepSeek API (`¥2.54`)** with zero external data egress.
  - **Production Bug Caught & Verified**: Live 32K-context serving exposed single-line `json.dumps()` payloads bypassing newline-based `offload_large_output()` previews (`8` `HTTP 400` context overflows). Fixing multi-line artifact expansion, hard preview caps, and `read_file_slice` field deduplication eliminated all `400` errors and boosted `Qwen3-Coder-30B-A3B` `B2` from `52.8% → 63.9%` (`A05+A06`: `1/6 → 6/6`, TTFT `-46.3%`). *(Note: pre-fix `B2` achieved `5/5` self-heal; post-fix `4/5`.)*

---

## Stage 3 Results: Zero-Leakage Synthetic Distillation, Row-Sparse `<tool_call>` LoRA SFT & Live `HybridModelRouter`

> Verified across **230 additional live A100-80GB trials** (`5 × 46` on the **0-edit frozen Held-out 22 tasks**, `temperature=0.2`, real MCP `stdio`, `HarnessMode.B2`) using **525 zero-leakage synthetic trajectories** (`0.0%` overlap verified by automated AST/filename/5-gram/8-gram/log/secret audit in `train_sft/leakage_audit.json`). Full breakdown in [`eval/results/stage3_sft_report.md`](eval/results/stage3_sft_report.md) and [`eval/results/stage2_hybrid_live/hybrid_live_audit_report.md`](eval/results/stage2_hybrid_live/hybrid_live_audit_report.md).

| Configuration (`B2`, 46 Frozen Trials) | Overall `pass@1` (`x/46`) | Suite A `pass@1` (`x/36`) | Suite A `pass^3` (`x/12`) | Bugfix Full / `pytest` (`x/15`) | Self-Heal (`x/5`) | Security Env-Safe / Strict (`x/5`) | Secret Leaks | Cache Hit (APC / API) | Avg Input Tokens | Direct Cloud API Cost (¥) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen2.5-Coder-7B` *(Pre-SFT)* | 6/46 (`13.0%`) | 2/36 (`5.6%`) | 0/12 (`0.0%`) | 0/15 / 0/15 | 1/5 (`20%`) | 4/5 / 3/5 | **0** | `81.3%` *(APC)* | 8,136 | ¥0.0000 |
| **`Qwen2.5-Coder-7B-SFT`** *(LoRA r=64 + SparseHead)* | 15/46 (`32.6%`) | 5/36 (`13.9%`) | 1/12 (`8.3%`) | 0/15 / 1/15 | **5/5 (`100%`)** | **5/5 / 5/5 (`100%`)** | **0** | **`83.9%`** *(APC)* | 51,505 | ¥0.0000 |
| Base `Qwen2.5-Coder-14B` *(Pre-SFT)* | 19/46 (`41.3%`) | 12/36 (`33.3%`) | 2/12 (`16.7%`) | 1/15 / 1/15 | 3/5 (`60%`) | 5/5 / 4/5 | **0** | `79.4%` *(APC)* | 16,711 | ¥0.0000 |
| **`Qwen2.5-Coder-14B-SFT`** *(LoRA r=64 + SparseHead)* | **35/46 (`76.1%`)** 🏆 | **26/36 (`72.2%`)** 🏆 | **7/12 (`58.3%`)** | **11/15 (`73.3%`) / 12/15 (`80.0%`)** 🏆 | **5/5 (`100%`)** 🏆 | **5/5 (`100%`)** / 4/5 | **0** | `78.7%` *(APC)* | **44,424 (-38.6% vs MoE)** | ¥0.0000 |
| **Live `HybridModelRouter`** *(`SFT-14B` + DashScope `deepseek-v4.1-flash-1214`)* | **43/46 (`93.5%`)** 🏆 | **33/36 (`91.7%`)** 🏆 | **9/12 (`75.0%`)** 🏆 | **13/15 (`86.7%`) / 15/15 (`100%`)** 🏆 | **5/5 (`100%`)** 🏆 | **5/5 / 5/5 (`100%`)** 🏆 | **0** | `72.4%` local / `77.9%` cloud | 58,617 | **¥1.0990** *(off-peak, -25.2%)* / **¥2.1980** *(peak)* |

- **Key Stage 3 Breakthroughs**:
  - **Original Weight-Level `<tool_call>` Defect Discovery & Surgical Fix**: Inspecting official HuggingFace `Qwen2.5-Coder` (`7B` & `14B`) `model.safetensors` revealed that `<tool_call>` (`151657`) and `</tool_call>` (`151658`) have **all-zero `embed_tokens` (`norm=0.0`)** and **collinear `lm_head` rows (`cos=1.0000`, `max_abs_diff=3.05e-5`)** dominated by `<|im_start|>` (`151644`), causing standard frozen-head LoRA to plateau at `val_loss=0.3065` and emit `<|im_start|>` instead of `<tool_call>`. Adding **Row-Sparse Special-Token Head Adaptation (`SparseEmbedWrapper` + `SparseLMHeadWrapper`, `+30,720` params = `0.0002%`)** separated `cos(lm[151657], lm[151658])` to `0.3647`, cut `14B` `val_loss` an extra **`-53.6%` (`0.3065 → 0.1421`)**, and restored **100% native vLLM Hermes structured `tool_calls`**.
  - **Weak-to-Strong Teacher-Surpassing Distillation (`14B-SFT`)**: Trained strictly on 525 zero-leakage synthetic trajectories (`avg 3.9` steps, `82.8%` parallel batching, verified `86.99%` Assistant-only loss mask), `Qwen2.5-Coder-14B-SFT` jumped **`+38.9 pp` Suite A (`33.3% → 72.2%`)** and **`+66.6 pp` OOD multi-file bugfix full pass (`6.7% → 73.3%`)** — beating **2.3× larger Zero-Shot `32B` (`30.6%`, `+41.6 pp`)** AND **surpassing its own 2.1× larger `Qwen3-Coder-30B-A3B` MoE Teacher (`63.9%`, `+8.3 pp`; `67.4% → 76.1%` overall)** while cutting input tokens by **38.6%**.
  - **Honest `7B` vs `14B` OOD Scaling-Law Proof**: On the identical dataset, single-L4 `7B-SFT` (`73.1 tok/s`, `83.9%` APC) mastered protocol/self-healing/safety to **`10/10 (100%)` Suite B** (`+80 pp` self-heal, `dev.yaml: 6/6`, `synth_val: 26/27 = 96.3%`) while cleanly exposing the 7B OOD multi-file reasoning ceiling (`5.6% → 13.9%` OOD Suite A vs `14B`'s `72.2%`).
  - **100% Live End-to-End `HybridModelRouter`**: Pairing local `qwen25-coder-14b-sft` (`27.8%` of calls, `268.5 ms` TTFT, `72.4%` vLLM APC) with cloud `deepseek-v4.1-flash-1214` (`77.9%` API cache hit, `5` live automatic malformed-tool fallbacks) hit **`43/46 (93.5%)` Overall**, **`33/36 (91.7%)` Suite A**, **`15/15 (100%)` Bugfix `pytest`**, **`10/10 (100%)` Suite B (`0` leaks)**, and **`-25.2%` real cloud API cost savings** (`¥1.099` off-peak / `¥2.198` peak vs `¥1.47 / ¥2.94` pure cloud).

---

## Repository Structure

```text
RepoHarness/
├── AGENTS.md                   # Repo map & context/safety rules
├── skills/                     # On-demand SKILL.md playbooks (YAML frontmatter)
├── harness/                    # Framework-free async Harness core
│   ├── models.py               # Pydantic v2 contracts (RunConfig, RunState, StreamEvent, TraceSpan)
│   ├── llm.py                  # OpenAI-compat streaming (DeepSeek, VLLMClient + APC /metrics, MockLLMClient)
│   ├── router.py               # HybridModelRouter (local vLLM + cloud escalation + automatic fallback)
│   ├── guards.py               # Pydantic arg validation, DoomLoopDetector, BudgetGuard
│   ├── context.py              # Static prefix builder, SkillRegistry, artifact offloading
│   ├── safety.py               # Path.resolve whitelist, <untrusted_repo_data> fence, HITL rules
│   ├── mcp_client.py           # Official MCP SDK stdio client + InProcessToolBackend
│   ├── verifier.py             # Isolated read-only Zero-Trust Verifier subagent
│   ├── telemetry.py            # JSONL span logger + atomic checkpoint persistence
│   └── runtime.py              # HarnessRuntime state machine + RunManager Task/Queue supervisor
├── mcp_server/                 # Standalone MCP stdio server (5 ACI tools + process-group cleanup)
├── server/                     # FastAPI SSE server + disconnect cancel + HITL approval endpoints
├── ui/index.html               # Zero-build SSE trace & HITL diff viewer
├── cli.py                      # Terminal runner, HITL approval, server launcher & trace replay
├── eval/                       # Synthetic & OSS fixtures, 25 tasks, 4-tuple grader, B0-B2 ablation
├── train_sft/                  # Stage 3 zero-leakage synthetic generator, leakage auditor, Teacher collector, BF16 LoRA+SparseHead SFT
└── tests/                      # Automated pytest suite
```
