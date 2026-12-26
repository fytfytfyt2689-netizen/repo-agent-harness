"""Offline unit tests for Stage 3 zero-leakage synthetic generator, SFT format & masking."""

from __future__ import annotations

from train_sft.build_synth_tasks import (
    audit_zero_leakage,
    build_all_synth_tasks,
    verify_bugfix_tasks_initially_fail,
)
from train_sft.collect_trajectories import normalize_messages_for_qwen_sft


def test_synth_task_pool_scale_and_splits() -> None:
    specs = build_all_synth_tasks()
    assert len(specs) == 520
    groups = {sp.capability_group for sp in specs}
    assert groups == {"bugfix", "log_audit", "fault_heal", "security_hitl"}
    train_cnt = sum(1 for sp in specs if sp.synth_split == "train")
    val_cnt = sum(1 for sp in specs if sp.synth_split == "val")
    assert train_cnt >= 480
    assert val_cnt >= 20


def test_zero_leakage_audit_strictly_zero_overlap() -> None:
    specs = build_all_synth_tasks()
    audit = audit_zero_leakage(specs)
    assert audit["zero_leakage_verified"] is True
    checks = audit["checks"]
    assert checks["task_id_overlap_count"] == 0
    assert checks["fixture_overlap_count"] == 0
    assert checks["filename_overlap_count"] == 0
    assert checks["relpath_overlap_count"] == 0
    assert checks["python_symbol_overlap_count"] == 0
    assert checks["python_code_8gram_overlap_count"] == 0
    assert checks["log_and_data_line_overlap_count"] == 0
    assert checks["prompt_8gram_overlap_count"] == 0
    assert checks["prompt_5gram_overlap_count"] == 0
    assert checks["heldout_secret_string_overlap_count"] == 0


def test_synth_bugfix_workspaces_initially_fail_pytest() -> None:
    import ast

    specs = build_all_synth_tasks()
    for sp in specs:
        for fname, content in sp.files.items():
            if fname.endswith(".py"):
                ast.parse(content, filename=f"{sp.task.id}:{fname}")
    sanity = verify_bugfix_tasks_initially_fail(specs, sample_per_domain=1)
    assert sanity["checked"] == 10
    assert sanity["failed_as_expected"] == 10
    assert sanity["unexpected_passes"] == []


def test_normalize_messages_for_qwen_sft_parses_args_to_dict() -> None:
    raw = [
        {"role": "system", "content": "dirty system prompt with teacher nudge"},
        {"role": "user", "content": "Fix bug"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "run_pytest", "arguments": '{"target": "tests"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '{"ok": true}'},
        {"role": "assistant", "content": '{"all_passed": true}'},
    ]
    norm, err = normalize_messages_for_qwen_sft(raw, clean_system_prompt="clean B2 system")
    assert err == ""
    assert norm is not None
    assert norm[0]["content"] == "clean B2 system"
    assert isinstance(norm[2]["tool_calls"][0]["function"]["arguments"], dict)
    assert norm[2]["tool_calls"][0]["function"]["arguments"] == {"target": "tests"}


def test_normalize_messages_rejects_malformed_tool_json() -> None:
    bad = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "read_file_slice", "arguments": "{broken json"},
                }
            ],
        },
        {"role": "assistant", "content": "done"},
    ]
    norm, err = normalize_messages_for_qwen_sft(bad)
    assert norm is None
    assert "Malformed tool args JSON" in err
