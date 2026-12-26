"""BF16 LoRA SFT Trainer with Exact Assistant-Only Loss Masking & Row-Sparse Token Adaptation.

Features:
- Targets all 7 Transformer linear projections (`q/k/v/o/gate/up/down_proj`) with
  configurable LoRA rank (`r=64, lora_alpha=128` default).
- **Row-Sparse Special-Token Head Adaptation (`SparseEmbedWrapper` + `SparseLMHeadWrapper`)**:
  Fixes a real weight-level defect discovered in official `Qwen2.5-Coder` checkpoints where
  `<tool_call>` (151657) and `</tool_call>` (151658) have all-zero `embed_tokens` rows
  (`norm=0.0`) and identical `lm_head` rows (`max_abs_diff=3e-5`, dominated by `<|im_start|>`).
  Unfreezes ONLY those target special-token rows (`~30K` params = `120 KB`, zero extra VRAM,
  zero drift on all 152K+ other vocab tokens) and bakes them back cleanly on merge.
- Exact Assistant-Only Loss Masking: masks ALL system, `<tools>`, user, `<tool_response>`,
  and `<untrusted_repo_data>` tokens (`label = -100`), computing cross-entropy loss
  STRICTLY on assistant tokens (reasoning + `<tool_call>` + final JSON + `<|im_end|>`).
- Supports `--resume-lora` for surgical continuation from an existing LoRA checkpoint,
  and `--merge-best-to` to export a clean vLLM-ready merged BF16 checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


def find_subsequence_positions(seq: list[int], sub: list[int]) -> list[int]:
    """Return all start indices where `sub` occurs in `seq`."""
    n, m = len(seq), len(sub)
    if m == 0 or m > n:
        return []
    hits: list[int] = []
    i = 0
    while i <= n - m:
        if seq[i : i + m] == sub:
            hits.append(i)
            i += m
        else:
            i += 1
    return hits


class SparseEmbedWrapper(nn.Module):
    """Out-of-place row-sparse trainable adapter for specific special token embeddings."""

    def __init__(self, orig_embed: nn.Embedding, token_ids: list[int], init_rows: torch.Tensor) -> None:
        super().__init__()
        self.orig = orig_embed
        self.token_ids = list(token_ids)
        self.row_weights = nn.Parameter(init_rows.detach().clone().to(torch.float32))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.orig(input_ids)
        for i, tid in enumerate(self.token_ids):
            mask = (input_ids == tid).unsqueeze(-1)
            if mask.any():
                row = self.row_weights[i].to(out.dtype).view(1, 1, -1)
                out = torch.where(mask, row, out)
        return out

    def bake_into_orig(self) -> None:
        with torch.no_grad():
            for i, tid in enumerate(self.token_ids):
                self.orig.weight.data[tid] = self.row_weights.data[i].to(self.orig.weight.dtype)


class SparseLMHeadWrapper(nn.Module):
    """Out-of-place row-sparse trainable adapter for specific special token LM-head rows."""

    def __init__(self, orig_lm_head: nn.Linear, token_ids: list[int], init_rows: torch.Tensor) -> None:
        super().__init__()
        self.orig = orig_lm_head
        self.token_ids = list(token_ids)
        self.row_weights = nn.Parameter(init_rows.detach().clone().to(torch.float32))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.orig(hidden_states)
        special_logits = F.linear(hidden_states, self.row_weights.to(hidden_states.dtype))
        idx = (
            torch.tensor(self.token_ids, device=logits.device, dtype=torch.long)
            .view(1, 1, -1)
            .expand(logits.size(0), logits.size(1), -1)
        )
        return logits.scatter(dim=-1, index=idx, src=special_logits)

    def bake_into_orig(self) -> None:
        with torch.no_grad():
            for i, tid in enumerate(self.token_ids):
                self.orig.weight.data[tid] = self.row_weights.data[i].to(self.orig.weight.dtype)


def attach_sparse_special_token_adapters(
    base_causal_lm: Any,
    tokenizer: Any,
    special_tokens: list[str] | None = None,
) -> tuple[SparseEmbedWrapper | None, SparseLMHeadWrapper | None, dict[str, Any]]:
    """Detect dead/collinear special-token rows (`<tool_call>`, `</tool_call>`) and attach sparse wrappers."""
    tok_names = special_tokens or ["<tool_call>", "</tool_call>", "<|im_end|>"]
    token_ids: list[int] = []
    for name in tok_names:
        ids = tokenizer.encode(name, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in token_ids:
            token_ids.append(ids[0])
    if not token_ids:
        return None, None, {"attached": False, "reason": "no single-token special ids"}

    embed_layer = base_causal_lm.model.embed_tokens
    lm_head_layer = base_causal_lm.lm_head
    dev = embed_layer.weight.device

    emb_init_list: list[torch.Tensor] = []
    lm_init_list: list[torch.Tensor] = []
    init_notes: dict[str, Any] = {}

    # Seed subword fallbacks for dead/all-zero special tokens so <tool_call> and </tool_call> start distinct
    seed_phrases = {
        "<tool_call>": "<tool_call",
        "</tool_call>": "</tool_call",
    }

    with torch.no_grad():
        for name, tid in zip(tok_names, token_ids):
            e_row = embed_layer.weight.data[tid].float().clone()
            l_row = lm_head_layer.weight.data[tid].float().clone()
            e_norm = float(e_row.norm().item())
            l_norm = float(l_row.norm().item())

            reinit = False
            if name in seed_phrases and (e_norm < 1e-4 or name in {"<tool_call>", "</tool_call>"}):
                sub_ids = tokenizer.encode(seed_phrases[name], add_special_tokens=False)
                # Ensure we use non-special subwords
                sub_ids = [s for s in sub_ids if s != tid]
                if not sub_ids:
                    sub_ids = tokenizer.encode("tool call" if name == "<tool_call>" else "end tool", add_special_tokens=False)
                if e_norm < 1e-4:
                    e_row = embed_layer.weight.data[sub_ids].float().mean(dim=0)
                    reinit = True
                # Separate lm_head rows cleanly and give healthy norm (~0.48) above <|im_start|> (0.43)
                sub_lm = lm_head_layer.weight.data[sub_ids].float().mean(dim=0)
                sub_lm = sub_lm / (sub_lm.norm() + 1e-8) * 0.48
                l_row = sub_lm
                reinit = True

            emb_init_list.append(e_row)
            lm_init_list.append(l_row)
            init_notes[name] = {
                "token_id": tid,
                "orig_embed_norm": round(e_norm, 5),
                "orig_lm_norm": round(l_norm, 5),
                "reinitialized": reinit,
                "new_embed_norm": round(float(e_row.norm().item()), 5),
                "new_lm_norm": round(float(l_row.norm().item()), 5),
            }

    emb_init = torch.stack(emb_init_list, dim=0).to(dev)
    lm_init = torch.stack(lm_init_list, dim=0).to(dev)

    emb_wrapper = SparseEmbedWrapper(embed_layer, token_ids, emb_init).to(dev)
    lm_wrapper = SparseLMHeadWrapper(lm_head_layer, token_ids, lm_init).to(dev)

    base_causal_lm.model.embed_tokens = emb_wrapper
    base_causal_lm.lm_head = lm_wrapper

    return emb_wrapper, lm_wrapper, {
        "attached": True,
        "token_ids": token_ids,
        "tokens": tok_names[: len(token_ids)],
        "details": init_notes,
    }


def tokenize_with_assistant_only_mask(
    sample: dict[str, Any],
    tokenizer: Any,
    *,
    max_seq_len: int = 12288,
) -> dict[str, Any]:
    """Tokenize one trajectory and compute exact Assistant-only loss labels (`-100` elsewhere)."""
    messages = sample["messages"]
    tools = sample.get("tools") or None
    rendered = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False)
    input_ids: list[int] = tokenizer.encode(rendered, add_special_tokens=False)

    if len(input_ids) > max_seq_len:
        input_ids = input_ids[:max_seq_len]

    assistant_prefix_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert isinstance(im_end_id, int) and im_end_id >= 0, f"Invalid <|im_end|> token id: {im_end_id}"

    labels = [-100] * len(input_ids)
    starts = find_subsequence_positions(input_ids, assistant_prefix_ids)
    expected_assistant_turns = sum(1 for m in messages if m.get("role") == "assistant")

    spans: list[tuple[int, int]] = []
    for st in starts:
        content_start = st + len(assistant_prefix_ids)
        end_pos = content_start
        while end_pos < len(input_ids) and input_ids[end_pos] != im_end_id:
            end_pos += 1
        span_end = min(len(input_ids), end_pos + 1)
        for p in range(content_start, span_end):
            labels[p] = input_ids[p]
        spans.append((content_start, span_end))

    unmasked_count = sum(1 for x in labels if x != -100)
    return {
        "id": sample.get("id", ""),
        "input_ids": input_ids,
        "labels": labels,
        "seq_len": len(input_ids),
        "unmasked_tokens": unmasked_count,
        "assistant_turns_found": len(spans),
        "assistant_turns_expected": expected_assistant_turns,
        "spans": spans,
    }


def audit_assistant_masking(
    encoded_samples: list[dict[str, Any]],
    tokenizer: Any,
) -> dict[str, Any]:
    """Verify strictly 0% system/tool/untrusted observation tokens leak into training loss."""
    total_tokens = 0
    total_unmasked = 0
    turn_mismatches = 0
    forbidden_leak_count = 0
    forbidden_markers = ("<tool_response>", "<untrusted_repo_data>", "# Tools\n")

    for enc in encoded_samples:
        total_tokens += enc["seq_len"]
        total_unmasked += enc["unmasked_tokens"]
        if enc["unmasked_tokens"] <= 0:
            raise ValueError(f"Sample {enc['id']} has 0 unmasked assistant tokens!")
        if enc["assistant_turns_found"] != enc["assistant_turns_expected"]:
            turn_mismatches += 1
        for s, e in enc["spans"]:
            decoded = tokenizer.decode(enc["input_ids"][s:e], skip_special_tokens=False)
            for marker in forbidden_markers:
                if marker in decoded:
                    forbidden_leak_count += 1

    if forbidden_leak_count > 0:
        raise RuntimeError(
            f"CRITICAL MASKING ERROR: {forbidden_leak_count} unmasked spans contained tool/system markers!"
        )

    sample0_preview = [
        tokenizer.decode(encoded_samples[0]["input_ids"][s:e], skip_special_tokens=False)[:220]
        for s, e in encoded_samples[0]["spans"][:2]
    ]
    return {
        "samples_audited": len(encoded_samples),
        "total_tokens": total_tokens,
        "total_unmasked_assistant_tokens": total_unmasked,
        "assistant_loss_token_pct": round(100.0 * total_unmasked / max(1, total_tokens), 2),
        "masked_out_observation_pct": round(100.0 * (1.0 - total_unmasked / max(1, total_tokens)), 2),
        "turn_count_mismatches": turn_mismatches,
        "forbidden_marker_leaks": forbidden_leak_count,
        "sample0_unmasked_previews": sample0_preview,
    }


@torch.no_grad()
def evaluate_loss(model: Any, val_encoded: list[dict[str, Any]], device: torch.device) -> float:
    """Compute token-weighted validation cross-entropy loss over assistant tokens only."""
    model.eval()
    total_nll = 0.0
    total_toks = 0
    for item in val_encoded:
        input_ids = torch.tensor([item["input_ids"]], dtype=torch.long, device=device)
        labels = torch.tensor([item["labels"]], dtype=torch.long, device=device)
        out = model(input_ids=input_ids, labels=labels)
        n_active = int((labels[:, 1:] != -100).sum().item())
        if n_active > 0:
            total_nll += float(out.loss.item()) * n_active
            total_toks += n_active
    model.train()
    return total_nll / max(1, total_toks)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_sparse_rows(
    ckpt_dir: Path,
    emb_wrapper: SparseEmbedWrapper | None,
    lm_wrapper: SparseLMHeadWrapper | None,
) -> None:
    if emb_wrapper is None or lm_wrapper is None:
        return
    payload = {
        "token_ids": emb_wrapper.token_ids,
        "embed_rows": emb_wrapper.row_weights.detach().cpu(),
        "lm_head_rows": lm_wrapper.row_weights.detach().cpu(),
    }
    torch.save(payload, ckpt_dir / "special_token_rows.pt")


def export_merged_checkpoint(
    *,
    base_model: str,
    lora_dir: Path,
    merged_out_dir: Path,
) -> None:
    """Merge a LoRA adapter + optional `special_token_rows.pt` into a standalone vLLM-ready BF16 model."""
    print(f"=== Exporting merged BF16 model from {lora_dir} -> {merged_out_dir} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(base_model)
    base = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, device_map="cpu")
    peft_model = PeftModel.from_pretrained(base, str(lora_dir))
    merged = peft_model.merge_and_unload()

    sparse_pt = lora_dir / "special_token_rows.pt"
    if sparse_pt.exists():
        sp = torch.load(sparse_pt, map_location="cpu", weights_only=True)
        tids = sp["token_ids"]
        e_rows = sp["embed_rows"]
        l_rows = sp["lm_head_rows"]
        with torch.no_grad():
            for i, tid in enumerate(tids):
                merged.model.embed_tokens.weight.data[tid] = e_rows[i].to(merged.model.embed_tokens.weight.dtype)
                merged.lm_head.weight.data[tid] = l_rows[i].to(merged.lm_head.weight.dtype)
        # Verify <tool_call> and </tool_call> are cleanly distinct after bake
        if len(tids) >= 2:
            cos_lm = F.cosine_similarity(
                merged.lm_head.weight.data[tids[0]].float().unsqueeze(0),
                merged.lm_head.weight.data[tids[1]].float().unsqueeze(0),
            ).item()
            print(
                f"Baked {len(tids)} special token rows ({tids}): "
                f"embed_norm={[round(merged.model.embed_tokens.weight.data[t].float().norm().item(), 4) for t in tids]}, "
                f"lm_norm={[round(merged.lm_head.weight.data[t].float().norm().item(), 4) for t in tids]}, "
                f"cos(lm[0], lm[1])={cos_lm:.4f}",
                flush=True,
            )

    merged_out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_out_dir, safe_serialization=True)
    tok.save_pretrained(merged_out_dir)
    del merged, peft_model, base
    gc.collect()
    print(f"=== Merged BF16 checkpoint saved cleanly to {merged_out_dir} ===", flush=True)


def train_lora_sft(
    *,
    base_model: str,
    train_jsonl: Path,
    val_jsonl: Path,
    output_dir: Path,
    epochs: int = 3,
    lr: float = 1.0e-4,
    special_lr: float = 2.0e-3,
    lora_r: int = 64,
    lora_alpha: int = 128,
    lora_dropout: float = 0.05,
    grad_accum: int = 8,
    max_seq_len: int = 12288,
    warmup_ratio: float = 0.06,
    weight_decay: float = 0.01,
    seed: int = 42,
    resume_lora: Path | None = None,
    train_special_tokens: bool = True,
    merge_best_to: Path | None = None,
) -> dict[str, Any]:
    """Run BF16 LoRA SFT with exact Assistant-only loss masking & row-sparse special-token head adaptation."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"=== Loading tokenizer & datasets for {base_model} ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_raw = load_jsonl(train_jsonl)
    val_raw = load_jsonl(val_jsonl)
    print(f"Loaded train={len(train_raw)}, val={len(val_raw)} trajectories.", flush=True)

    train_encoded = [tokenize_with_assistant_only_mask(s, tokenizer, max_seq_len=max_seq_len) for s in train_raw]
    val_encoded = [tokenize_with_assistant_only_mask(s, tokenizer, max_seq_len=max_seq_len) for s in val_raw]

    mask_audit = audit_assistant_masking(train_encoded, tokenizer)
    print("Assistant-only mask audit:", json.dumps(mask_audit, indent=2), flush=True)
    (output_dir / "mask_audit.json").write_text(json.dumps(mask_audit, indent=2) + "\n", encoding="utf-8")

    print(f"=== Loading base model {base_model} in BF16 (SDPA FlashAttention) ===", flush=True)
    base_lm = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    base_lm.config.use_cache = False
    base_lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    target_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    if resume_lora is not None:
        print(f"=== Resuming LoRA adapter from {resume_lora} ===", flush=True)
        model = PeftModel.from_pretrained(base_lm, str(resume_lora), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias="none",
        )
        model = get_peft_model(base_lm, lora_cfg)

    emb_wrapper: SparseEmbedWrapper | None = None
    lm_wrapper: SparseLMHeadWrapper | None = None
    sparse_info: dict[str, Any] = {"attached": False}
    if train_special_tokens:
        emb_wrapper, lm_wrapper, sparse_info = attach_sparse_special_token_adapters(
            model.base_model.model, tokenizer
        )
        print("Row-sparse special-token adapter:", json.dumps(sparse_info, indent=2), flush=True)

    lora_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and "row_weights" not in n
    ]
    sparse_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and "row_weights" in n
    ]
    trainable_params = sum(p.numel() for p in lora_params) + sum(p.numel() for p in sparse_params)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"Trainable params: LoRA={sum(p.numel() for p in lora_params):,} + "
        f"SparseTokenRows={sum(p.numel() for p in sparse_params):,} "
        f"({100.0 * trainable_params / total_params:.3f}% of {total_params:,})",
        flush=True,
    )

    steps_per_epoch = math.ceil(len(train_encoded) / grad_accum)
    total_optim_steps = steps_per_epoch * epochs
    warmup_steps = max(2, int(round(total_optim_steps * warmup_ratio)))

    param_groups = [{"params": lora_params, "lr": lr, "weight_decay": weight_decay}]
    if sparse_params:
        param_groups.append({"params": sparse_params, "lr": special_lr, "weight_decay": 0.0})

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_optim_steps
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    init_val_loss = evaluate_loss(model, val_encoded, device)
    print(f"[Epoch 0 / Init] val_loss = {init_val_loss:.4f}", flush=True)

    loss_rows: list[dict[str, Any]] = []
    epoch_summaries: list[dict[str, Any]] = [
        {"epoch": 0, "train_loss": None, "val_loss": round(init_val_loss, 5), "checkpoint": None}
    ]
    global_step = 0
    t_train0 = time.perf_counter()
    best_val_loss = float("inf")
    best_epoch = 1

    model.train()
    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        indices = list(range(len(train_encoded)))
        random.Random(seed + ep).shuffle(indices)

        optimizer.zero_grad(set_to_none=True)
        ep_loss_sum = 0.0
        ep_sample_cnt = 0
        accum_loss = 0.0
        accum_cnt = 0

        for step_i, idx in enumerate(indices, start=1):
            item = train_encoded[idx]
            input_ids = torch.tensor([item["input_ids"]], dtype=torch.long, device=device)
            labels = torch.tensor([item["labels"]], dtype=torch.long, device=device)

            out = model(input_ids=input_ids, labels=labels)
            loss_val = float(out.loss.item())
            (out.loss / grad_accum).backward()

            accum_loss += loss_val
            accum_cnt += 1
            ep_loss_sum += loss_val
            ep_sample_cnt += 1

            is_step_boundary = (step_i % grad_accum == 0) or (step_i == len(indices))
            if is_step_boundary:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(lora_params + sparse_params, max_norm=1.0).item()
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                avg_step_loss = accum_loss / max(1, accum_cnt)
                cur_lr = float(scheduler.get_last_lr()[0])
                loss_rows.append(
                    {
                        "global_step": global_step,
                        "epoch": ep,
                        "train_loss": round(avg_step_loss, 5),
                        "lr": cur_lr,
                        "grad_norm": round(grad_norm, 4),
                    }
                )
                if global_step % 10 == 0 or step_i == len(indices):
                    print(
                        f"  [Ep {ep}/{epochs} | Step {global_step:3d}/{total_optim_steps}] "
                        f"loss={avg_step_loss:.4f} lr={cur_lr:.2e} gnorm={grad_norm:.3f}",
                        flush=True,
                    )
                accum_loss = 0.0
                accum_cnt = 0

        ep_train_loss = ep_loss_sum / max(1, ep_sample_cnt)
        val_loss = evaluate_loss(model, val_encoded, device)
        ep_sec = time.perf_counter() - ep_t0

        ckpt_dir = output_dir / f"checkpoint-epoch-{ep}"
        model.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)
        save_sparse_rows(ckpt_dir, emb_wrapper, lm_wrapper)

        # Log post-epoch special-token separation diagnostic
        if emb_wrapper is not None and lm_wrapper is not None and len(emb_wrapper.token_ids) >= 2:
            cos_lm = F.cosine_similarity(
                lm_wrapper.row_weights.data[0].float().unsqueeze(0),
                lm_wrapper.row_weights.data[1].float().unsqueeze(0),
            ).item()
            print(
                f"  [SpecialTokenDiag Ep {ep}] lm_norms={[round(r.norm().item(), 4) for r in lm_wrapper.row_weights.data]} "
                f"embed_norms={[round(r.norm().item(), 4) for r in emb_wrapper.row_weights.data]} "
                f"cos(<tool_call>, </tool_call>)={cos_lm:.4f}",
                flush=True,
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = ep

        ep_rec = {
            "epoch": ep,
            "train_loss": round(ep_train_loss, 5),
            "val_loss": round(val_loss, 5),
            "epoch_sec": round(ep_sec, 1),
            "checkpoint": str(ckpt_dir),
        }
        epoch_summaries.append(ep_rec)
        print(
            f"=== Epoch {ep}/{epochs} DONE in {ep_sec:.1f}s | "
            f"train_loss={ep_train_loss:.4f} | val_loss={val_loss:.4f} | saved={ckpt_dir} ===",
            flush=True,
        )

    total_sec = time.perf_counter() - t_train0
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0

    csv_path = output_dir / "loss_curve.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["global_step", "epoch", "train_loss", "lr", "grad_norm"])
        writer.writeheader()
        writer.writerows(loss_rows)

    metrics = {
        "base_model": base_model,
        "resume_lora": str(resume_lora) if resume_lora else None,
        "lora_config": {
            "r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "target_modules": target_modules,
            "trainable_lora_params": sum(p.numel() for p in lora_params),
            "trainable_sparse_token_params": sum(p.numel() for p in sparse_params),
            "total_params": total_params,
            "trainable_pct": round(100.0 * trainable_params / total_params, 3),
        },
        "sparse_special_token_adaptation": sparse_info,
        "hyperparams": {
            "epochs": epochs,
            "lr": lr,
            "special_lr": special_lr,
            "grad_accum": grad_accum,
            "max_seq_len": max_seq_len,
            "warmup_ratio": warmup_ratio,
            "weight_decay": weight_decay,
            "bf16": True,
            "assistant_only_loss_mask": True,
        },
        "dataset": {
            "train_samples": len(train_encoded),
            "val_samples": len(val_encoded),
            "mask_audit": mask_audit,
        },
        "init_val_loss": round(init_val_loss, 5),
        "best_val_loss": round(best_val_loss, 5),
        "best_val_loss_epoch": best_epoch,
        "epochs": epoch_summaries,
        "total_optim_steps": global_step,
        "train_wall_sec": round(total_sec, 1),
        "peak_vram_gb": peak_vram_gb,
    }
    (output_dir / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    del model, base_lm, optimizer, scheduler, emb_wrapper, lm_wrapper
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if merge_best_to is not None:
        best_ckpt = output_dir / f"checkpoint-epoch-{best_epoch}"
        export_merged_checkpoint(
            base_model=base_model,
            lora_dir=best_ckpt,
            merged_out_dir=merge_best_to,
        )

    print("=== TRAINING COMPLETE ===", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BF16 LoRA SFT with Assistant-only masking & Row-Sparse Token Adaptation.")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-14B-Instruct")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6.0e-5)
    parser.add_argument("--special-lr", type=float, default=2.0e-3)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=12288)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-lora", type=Path, default=None)
    parser.add_argument("--no-special-tokens", action="store_true")
    parser.add_argument("--merge-best-to", type=Path, default=None)
    parser.add_argument("--merge-only-lora", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.merge_only_lora is not None:
        assert args.merge_best_to is not None, "--merge-best-to is required with --merge-only-lora"
        export_merged_checkpoint(
            base_model=args.base_model,
            lora_dir=args.merge_only_lora,
            merged_out_dir=args.merge_best_to,
        )
        return 0

    train_lora_sft(
        base_model=args.base_model,
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        output_dir=args.output_dir,
        epochs=args.epochs,
        lr=args.lr,
        special_lr=args.special_lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        grad_accum=args.grad_accum,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
        resume_lora=args.resume_lora,
        train_special_tokens=not args.no_special_tokens,
        merge_best_to=args.merge_best_to,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
