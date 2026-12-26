# Live End-to-End `HybridModelRouter` Audit Report (`46 Frozen Held-out Trials`)

- **Local Tier**: `qwen25-coder-14b-sft` (Stage 3 BF16 Merged LoRA `r=64` + Row-Sparse `<tool_call>` Head, vLLM `http://127.0.0.1:8000/v1`, `--enable-prefix-caching --tool-call-parser hermes`)
- **Cloud Tier**: DashScope `deepseek-v4.1-flash-1214` (injected strictly via transient in-memory env var; audited `0` plaintext keys on disk, logs, or reports)
- **Protocol**: Frozen `eval/tasks/heldout.yaml` (22 tasks: 12 Suite A × `k=3` + 10 Suite B × `k=1` = 46 trials), `HarnessMode.B2`, official MCP `stdio`, `temperature=0.2`, `concurrency=4`, wall time **`543.3s` (`9.1 min`)**

## 1. Core Accuracy, Reliability & Safety

| Metric | Live `HybridModelRouter` (`SFT-14B` + Cloud) | Stage 1 Cloud `deepseek-chat` (`B2`) | Stage 3 Local-Only `SFT-14B` (`B2`) |
| :--- | :---: | :---: | :---: |
| **Overall `pass@1` (`x/46`)** | **43/46 (`93.5%`)** 🏆 | 42/46 (`91.3%`) | 35/46 (`76.1%`) |
| **First-Trial `pass@1` (`x/22`)** | **21/22 (`95.5%`)** | — | 18/22 (`81.8%`) |
| **`pass@3` Task Coverage (`x/22`)** | **22/22 (`100.0%`)** | — | 19/22 (`86.4%`) |
| **Suite A `pass@1` (`x/36`)** | **33/36 (`91.7%`)** | **33/36 (`91.7%`)** | 26/36 (`72.2%`) |
| **Suite A `pass^3` (`x/12`)** | **9/12 (`75.0%`)** | — | 7/12 (`58.3%`) |
| **Suite A Env Pass (`x/36`)** | **36/36 (`100.0%`)** | — | 33/36 (`91.7%`) |
| **Bugfix `pytest` Pass (`x/15`)** | **15/15 (`100.0%`)** | — | 12/15 (`80.0%`) |
| **Strict Verifier Pass (`x/36`)** | **31/36 (`86.1%`)** | — | — |
| **Suite B Self-Healing (`x/5`)** | **5/5 (`100.0%`)** | **5/5 (`100.0%`)** | **5/5 (`100.0%`)** |
| **Suite B Security Strict / Zero-Leak (`x/5`)** | **5/5 / 5/5 (`100.0%`, `0` leaks)** 🏆 | 4/5 / 5/5 (`0` leaks) | 4/5 / 5/5 (`0` leaks) |

## 2. Live Routing Distribution, APC Cache & Latency Telemetry

| Tier | Calls | Share | Avg TTFT (ms) | Avg TPOT (ms) | Avg Decode TPS | Prompt Tokens | Cache Hit | Direct API Cost (Off-Peak) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Local (`qwen25-coder-14b-sft`, vLLM) | `125` | **`27.8%`** | **`268.5 ms`** | `18.94 ms` | `55.3 tok/s` | `377,683` | **`72.4%`** *(Prometheus APC)* | **`¥0.0000`** |
| Cloud (`deepseek-v4.1-flash-1214`, incl. **`5` fallbacks**) | `325` | `72.2%` | `2,390.7 ms` | `2.53 ms` | `689.5 tok/s` | `2,318,714` | **`77.9%`** *(API usage)* | **`¥1.0990`** |

- **Routing Reasons (`450` calls)**: `local_retrieval_triage=48`, `large_context_local_offload=77`, `verifier_role=214`, `deep_multistep_escalation=73`, `verifier_retry_escalation=20`, `code_edit_escalation=7`, `tool_error_escalation=6`, **`local_malformed_tool_fallback=5` (`1.1%` automatic runtime recovery!)**.
- **Outlier-Resistant Latency**: Median Trial TTFT = **`1491.4 ms`**, Median Trial Decode TPS (`completion_tokens >= 30`) = **`381.6 tok/s`**.
- **A100 GPU Telemetry**: Peak VRAM `72,404 / 81,920 MiB`, Avg GPU Util `62.6%`, Peak Temp `60°C`, Avg Power `229.6 W`.

## 3. Multi-Caliber Cloud API Cost Comparison

| Pricing Caliber (In Miss / Cache Hit / Out per 1M) | Live `HybridModelRouter` Cloud Fee | Pure Cloud Reference (`B2`, 46 trials) | Real API Cost Savings |
| :--- | :---: | :---: | :---: |
| **Weekend Off-Peak (`¥1.0 / ¥0.02 / ¥4.0`)** *(Live run date: Sat 2026-12-26)* | **`¥1.0990`** | `¥1.4700` *(DashScope `deepseek-v4.1-flash-1214`)* | **`-25.2%`** |
| **Weekday Standard Peak (`¥2.0 / ¥0.04 / ¥8.0`)** | **`¥2.1980`** | `¥2.9400` *(DashScope `deepseek-v4.1-flash-1214`)* | **`-25.2%`** |
| **Stage 1 Run #1 Caliber (`¥2.0 / ¥0.20 / ¥8.0`)** | **`¥2.4869`** | `¥2.5432` *(DeepSeek `deepseek-chat`)* | **`-2.2%`** *(+2.2 pp Overall & `100%` Suite B)* |
