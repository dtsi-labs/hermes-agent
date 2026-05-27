"""Pure tool-call guardrail primitive tests."""

import json
import os

import pytest

from agent.tool_guardrails import (
    LOOP_BREAK_ENV_VAR,
    ToolCallGuardrailConfig,
    ToolCallGuardrailController,
    ToolCallSignature,
    canonical_tool_args,
    classify_tool_failure,
    toolguard_synthetic_result,
)


def test_tool_call_signature_hashes_canonical_nested_unicode_args_without_exposing_raw_args():
    args_a = {
        "z": [{"β": "☤", "a": 1}],
        "a": {"y": 2, "x": "secret-token-value"},
    }
    args_b = {
        "a": {"x": "secret-token-value", "y": 2},
        "z": [{"a": 1, "β": "☤"}],
    }

    assert canonical_tool_args(args_a) == canonical_tool_args(args_b)
    sig_a = ToolCallSignature.from_call("web_search", args_a)
    sig_b = ToolCallSignature.from_call("web_search", args_b)

    assert sig_a == sig_b
    assert len(sig_a.args_hash) == 64
    metadata = sig_a.to_metadata()
    assert metadata == {"tool_name": "web_search", "args_hash": sig_a.args_hash}
    assert "secret-token-value" not in json.dumps(metadata)
    assert "☤" not in json.dumps(metadata)


def test_default_config_is_soft_warning_only_with_hard_stop_disabled():
    cfg = ToolCallGuardrailConfig()

    assert cfg.warnings_enabled is True
    assert cfg.hard_stop_enabled is False
    assert cfg.exact_failure_warn_after == 2
    assert cfg.same_tool_failure_warn_after == 3
    assert cfg.no_progress_warn_after == 2
    assert cfg.exact_failure_block_after == 5
    assert cfg.same_tool_failure_halt_after == 8
    assert cfg.no_progress_block_after == 5


def test_config_parses_nested_warn_and_hard_stop_thresholds():
    cfg = ToolCallGuardrailConfig.from_mapping(
        {
            "warnings_enabled": False,
            "hard_stop_enabled": True,
            "warn_after": {
                "exact_failure": 3,
                "same_tool_failure": 4,
                "idempotent_no_progress": 5,
            },
            "hard_stop_after": {
                "exact_failure": 6,
                "same_tool_failure": 7,
                "idempotent_no_progress": 8,
            },
        }
    )

    assert cfg.warnings_enabled is False
    assert cfg.hard_stop_enabled is True
    assert cfg.exact_failure_warn_after == 3
    assert cfg.same_tool_failure_warn_after == 4
    assert cfg.no_progress_warn_after == 5
    assert cfg.exact_failure_block_after == 6
    assert cfg.same_tool_failure_halt_after == 7
    assert cfg.no_progress_block_after == 8


def test_legacy_repeated_identical_failed_call_warns_without_blocking_when_loop_break_disabled():
    """Legacy soft-warning layer isolated (loop-break disabled).

    With the default loop-break layer (DTSI-26) ON, the 2nd identical
    failure now strips the tool — see
    ``test_default_loop_break_strips_tool_after_two_identical_errors``.
    This test asserts the original soft-warning behavior still works
    when the loop-break layer is explicitly disabled.
    """
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(loop_break_enabled=False)
    )
    args = {"query": "same"}

    decisions = []
    for _ in range(5):
        assert controller.before_call("web_search", args).action == "allow"
        decisions.append(
            controller.after_call("web_search", args, '{"error":"boom"}', failed=True)
        )

    assert decisions[0].action == "allow"
    assert [d.action for d in decisions[1:]] == ["warn", "warn", "warn", "warn"]
    assert {d.code for d in decisions[1:]} == {"repeated_exact_failure_warning"}
    assert controller.before_call("web_search", args).action == "allow"
    assert controller.halt_decision is None


def test_hard_stop_enabled_blocks_repeated_exact_failure_before_next_execution():
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(
            loop_break_enabled=False,
            hard_stop_enabled=True,
            exact_failure_warn_after=2,
            exact_failure_block_after=2,
            same_tool_failure_halt_after=99,
        )
    )
    args = {"query": "same"}

    assert controller.before_call("web_search", args).action == "allow"
    first = controller.after_call("web_search", args, '{"error":"boom"}', failed=True)
    assert first.action == "allow"

    assert controller.before_call("web_search", args).action == "allow"
    second = controller.after_call("web_search", args, '{"error":"boom"}', failed=True)
    assert second.action == "warn"
    assert second.code == "repeated_exact_failure_warning"

    blocked = controller.before_call("web_search", args)
    assert blocked.action == "block"
    assert blocked.code == "repeated_exact_failure_block"
    assert blocked.count == 2


def test_success_resets_exact_signature_failure_streak():
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(
            loop_break_enabled=False,
            hard_stop_enabled=True,
            exact_failure_block_after=2,
            same_tool_failure_halt_after=99,
        )
    )
    args = {"query": "same"}

    controller.after_call("web_search", args, '{"error":"boom"}', failed=True)
    controller.after_call("web_search", args, '{"ok":true}', failed=False)

    assert controller.before_call("web_search", args).action == "allow"
    controller.after_call("web_search", args, '{"error":"boom"}', failed=True)
    assert controller.before_call("web_search", args).action == "allow"


def test_file_mutation_lint_error_result_is_not_a_tool_failure():
    write_result = json.dumps({
        "bytes_written": 12,
        "lint": {"status": "error", "output": "SyntaxError: invalid syntax"},
    })
    patch_result = json.dumps({
        "success": True,
        "diff": "--- a/tmp.py\n+++ b/tmp.py\n",
        "lsp_diagnostics": "<diagnostics>ERROR [1:1] type mismatch</diagnostics>",
    })

    assert classify_tool_failure("write_file", write_result) == (False, "")
    assert classify_tool_failure("patch", patch_result) == (False, "")


def test_same_tool_varying_args_warns_by_default_without_halting():
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(
            loop_break_enabled=False,
            same_tool_failure_warn_after=2,
            same_tool_failure_halt_after=3,
        )
    )

    first = controller.after_call("terminal", {"command": "cmd-1"}, '{"exit_code":1}', failed=True)
    second = controller.after_call("terminal", {"command": "cmd-2"}, '{"exit_code":1}', failed=True)
    third = controller.after_call("terminal", {"command": "cmd-3"}, '{"exit_code":1}', failed=True)
    fourth = controller.after_call("terminal", {"command": "cmd-4"}, '{"exit_code":1}', failed=True)

    assert first.action == "allow"
    assert [second.action, third.action, fourth.action] == ["warn", "warn", "warn"]
    assert {second.code, third.code, fourth.code} == {"same_tool_failure_warning"}
    assert "Do not switch to text-only replies" in second.message
    assert "keep using tools" in second.message
    assert "diagnose before retrying" in second.message
    assert "different tool" in second.message
    assert controller.halt_decision is None


def test_hard_stop_enabled_halts_same_tool_varying_args_failure_streak():
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(
            loop_break_enabled=False,
            hard_stop_enabled=True,
            exact_failure_block_after=99,
            same_tool_failure_warn_after=2,
            same_tool_failure_halt_after=3,
        )
    )

    first = controller.after_call("terminal", {"command": "cmd-1"}, '{"exit_code":1}', failed=True)
    assert first.action == "allow"
    second = controller.after_call("terminal", {"command": "cmd-2"}, '{"exit_code":1}', failed=True)
    assert second.action == "warn"
    assert second.code == "same_tool_failure_warning"
    third = controller.after_call("terminal", {"command": "cmd-3"}, '{"exit_code":1}', failed=True)
    assert third.action == "halt"
    assert third.code == "same_tool_failure_halt"
    assert third.count == 3


def test_idempotent_no_progress_repeated_result_warns_without_blocking_by_default():
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(no_progress_warn_after=2, no_progress_block_after=2)
    )
    args = {"path": "/tmp/same.txt"}
    result = "same file contents"

    for _ in range(4):
        assert controller.before_call("read_file", args).action == "allow"
        decision = controller.after_call("read_file", args, result, failed=False)

    assert decision.action == "warn"
    assert decision.code == "idempotent_no_progress_warning"
    assert controller.before_call("read_file", args).action == "allow"
    assert controller.halt_decision is None


def test_hard_stop_enabled_blocks_idempotent_no_progress_future_repeat():
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(
            hard_stop_enabled=True,
            no_progress_warn_after=2,
            no_progress_block_after=2,
        )
    )
    args = {"path": "/tmp/same.txt"}
    result = "same file contents"

    assert controller.before_call("read_file", args).action == "allow"
    assert controller.after_call("read_file", args, result, failed=False).action == "allow"
    assert controller.before_call("read_file", args).action == "allow"
    warn = controller.after_call("read_file", args, result, failed=False)
    assert warn.action == "warn"
    assert warn.code == "idempotent_no_progress_warning"

    blocked = controller.before_call("read_file", args)
    assert blocked.action == "block"
    assert blocked.code == "idempotent_no_progress_block"


def test_mutating_or_unknown_tools_are_not_blocked_for_repeated_identical_success_output_by_default():
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(no_progress_warn_after=2, no_progress_block_after=2)
    )

    for _ in range(3):
        assert controller.before_call("write_file", {"path": "/tmp/x", "content": "x"}).action == "allow"
        assert controller.after_call("write_file", {"path": "/tmp/x", "content": "x"}, "ok", failed=False).action == "allow"
        assert controller.before_call("custom_tool", {"x": 1}).action == "allow"
        assert controller.after_call("custom_tool", {"x": 1}, "ok", failed=False).action == "allow"


def test_reset_for_turn_clears_bounded_guardrail_state():
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(
            loop_break_enabled=False,
            hard_stop_enabled=True,
            exact_failure_block_after=2,
            no_progress_block_after=2,
        )
    )
    controller.after_call("web_search", {"query": "same"}, '{"error":"boom"}', failed=True)
    controller.after_call("web_search", {"query": "same"}, '{"error":"boom"}', failed=True)
    controller.after_call("read_file", {"path": "/tmp/x"}, "same", failed=False)
    controller.after_call("read_file", {"path": "/tmp/x"}, "same", failed=False)

    assert controller.before_call("web_search", {"query": "same"}).action == "block"
    assert controller.before_call("read_file", {"path": "/tmp/x"}).action == "block"

    controller.reset_for_turn()

    assert controller.before_call("web_search", {"query": "same"}).action == "allow"
    assert controller.before_call("read_file", {"path": "/tmp/x"}).action == "allow"


# ---------------------------------------------------------------------------
# DTSI-26 loop-break layer (per-tool turn budget + same-error consecutive)
# ---------------------------------------------------------------------------


MEMORY_LIMIT_ERROR = json.dumps({
    "success": False,
    "error": (
        "Memory at 2,161/2,200 chars. Adding this entry (50 chars) would exceed "
        "the limit. Replace or remove existing entries first."
    ),
    "current_entries": ["entry-a", "entry-b"],
    "usage": "2,161/2,200",
})


def test_default_config_enables_loop_break_layer_with_memory_budget_two():
    cfg = ToolCallGuardrailConfig()

    assert cfg.loop_break_enabled is True
    assert cfg.same_error_block_after == 2
    assert dict(cfg.per_tool_turn_budget) == {"memory": 2}
    assert cfg.default_turn_budget == 25


def test_config_parses_per_tool_budget_and_same_error_threshold():
    cfg = ToolCallGuardrailConfig.from_mapping({
        "loop_break_enabled": True,
        "per_tool_turn_budget": {"memory": 3, "terminal": 4, "ignored": "not-an-int"},
        "default_turn_budget": 10,
        "same_error_block_after": 4,
    })

    assert cfg.per_tool_turn_budget["memory"] == 3
    assert cfg.per_tool_turn_budget["terminal"] == 4
    # Non-int values fall back to whatever default existed for that tool;
    # "ignored" had no default so the entry is absent.
    assert "ignored" not in cfg.per_tool_turn_budget
    assert cfg.default_turn_budget == 10
    assert cfg.same_error_block_after == 4


def test_config_parses_default_turn_budget_disabled_by_zero():
    cfg = ToolCallGuardrailConfig.from_mapping({"default_turn_budget": 0})
    assert cfg.default_turn_budget is None


def test_default_loop_break_strips_tool_after_two_identical_errors():
    """The PRD core fix: two identical errors in a row → strip the tool.

    Reproduces the DTSI-26 production loop. With defaults, the second call
    that returns the same "Memory at 2,161/2,200 chars" error must produce
    a strip decision that swaps the tool result with a system note (NOT a
    halt — the turn must continue so the model can answer the user).
    """
    controller = ToolCallGuardrailController()
    args = {"action": "add", "content": "self talk one"}

    # Call 1 — memory full, plain error passes through.
    assert controller.before_call("memory", args).action == "allow"
    first = controller.after_call("memory", args, MEMORY_LIMIT_ERROR, failed=True)
    assert first.action == "allow"

    # Call 2 — same error, strip fires.
    args2 = {"action": "add", "content": "self talk two"}
    assert controller.before_call("memory", args2).action == "allow"
    second = controller.after_call("memory", args2, MEMORY_LIMIT_ERROR, failed=True)
    assert second.action == "strip"
    assert second.code == "same_error_consecutive_strip"
    assert second.tool_name == "memory"
    assert second.count == 2
    # Decision should NOT halt the turn (PRD: continue without it).
    assert second.should_halt is False
    assert second.allows_execution is False
    assert "removed it from your tool surface" in second.message.lower()

    # Subsequent before_call for the stripped tool returns a strip bounce.
    bounce = controller.before_call("memory", {"action": "set", "content": "x"})
    assert bounce.action == "strip"
    assert bounce.code == "tool_stripped_for_turn"
    assert bounce.should_halt is False
    assert bounce.allows_execution is False


def test_per_tool_turn_budget_strips_memory_on_third_attempt():
    """Per-tool budget for memory is 2 — third attempt is bounced.

    Models the budget layer in isolation (errors with DIFFERENT hashes so
    the same-error layer can't fire). After 2 calls, the 3rd one is
    bounced via a strip decision.
    """
    controller = ToolCallGuardrailController()

    # Two allowed attempts.
    assert controller.before_call("memory", {"action": "add", "content": "a"}).action == "allow"
    controller.after_call(
        "memory", {"action": "add", "content": "a"},
        json.dumps({"error": "Memory at 100/200 chars. would exceed the limit."}),
        failed=True,
    )
    assert controller.before_call("memory", {"action": "add", "content": "b"}).action == "allow"
    controller.after_call(
        "memory", {"action": "add", "content": "b"},
        json.dumps({"error": "Memory at 150/200 chars. would exceed the limit."}),
        failed=True,
    )

    # Third attempt — strip.
    third = controller.before_call("memory", {"action": "add", "content": "c"})
    assert third.action == "strip"
    assert third.code == "per_tool_turn_budget_exhausted"
    assert third.count == 3
    assert third.should_halt is False
    assert third.allows_execution is False


def test_default_turn_budget_applies_to_unconfigured_tools():
    """Tools without an explicit per-tool entry use ``default_turn_budget``."""
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(
            per_tool_turn_budget={},  # disable memory entry
            default_turn_budget=3,
        )
    )
    # First three are allowed.
    for i in range(3):
        d = controller.before_call("custom_tool", {"i": i})
        assert d.action == "allow", f"call {i + 1} should be allowed"
    # Fourth is stripped.
    d = controller.before_call("custom_tool", {"i": 3})
    assert d.action == "strip"
    assert d.code == "per_tool_turn_budget_exhausted"


def test_loop_break_disabled_config_skips_new_layer():
    """``loop_break_enabled=False`` makes the new layer inert."""
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(loop_break_enabled=False)
    )

    # 5 identical memory errors in a row — should all pass through without strip.
    for _ in range(5):
        d = controller.before_call("memory", {"action": "add", "content": "x"})
        assert d.action == "allow"
        controller.after_call("memory", {"action": "add", "content": "x"},
                              MEMORY_LIMIT_ERROR, failed=True)
    assert controller.halt_decision is None


def test_loop_break_env_var_off_disables_new_layer(monkeypatch):
    """``HERMES_TOOL_LOOP_GUARD=0`` overrides config to disable the layer."""
    monkeypatch.setenv(LOOP_BREAK_ENV_VAR, "0")
    controller = ToolCallGuardrailController()

    for _ in range(5):
        assert controller.before_call("memory", {"action": "add", "content": "x"}).action == "allow"
        controller.after_call(
            "memory", {"action": "add", "content": "x"}, MEMORY_LIMIT_ERROR, failed=True,
        )
    assert controller.halt_decision is None


def test_loop_break_env_var_on_forces_layer_active_even_with_config_off(monkeypatch):
    """``HERMES_TOOL_LOOP_GUARD=1`` re-enables the layer regardless of config."""
    monkeypatch.setenv(LOOP_BREAK_ENV_VAR, "1")
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(loop_break_enabled=False)
    )

    controller.after_call("memory", {"a": 1}, MEMORY_LIMIT_ERROR, failed=True)
    decision = controller.after_call("memory", {"a": 2}, MEMORY_LIMIT_ERROR, failed=True)
    assert decision.action == "strip"


def test_different_error_messages_reset_consecutive_counter():
    """Same tool, but DIFFERENT errors — counter resets, strip never fires."""
    controller = ToolCallGuardrailController(
        # Disable per-tool budget so we're testing same-error logic alone.
        ToolCallGuardrailConfig(per_tool_turn_budget={}, default_turn_budget=None)
    )

    err_a = json.dumps({"error": "boom A"})
    err_b = json.dumps({"error": "boom B"})

    controller.after_call("terminal", {}, err_a, failed=True)
    second = controller.after_call("terminal", {}, err_b, failed=True)
    third = controller.after_call("terminal", {}, err_a, failed=True)

    # Each error breaks the previous streak, so same_count stays at 1
    # and strip never fires.
    assert second.action != "strip"
    assert third.action != "strip"


def test_successful_result_resets_consecutive_error_counter():
    """A success between two identical errors prevents strip."""
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(per_tool_turn_budget={}, default_turn_budget=None)
    )

    controller.after_call("terminal", {}, '{"error":"boom"}', failed=True)
    controller.after_call("terminal", {}, '{"exit_code":0}', failed=False)
    decision = controller.after_call("terminal", {}, '{"error":"boom"}', failed=True)

    assert decision.action != "strip"


def test_strip_decision_produces_synthetic_result_with_system_note():
    """``toolguard_synthetic_result`` on a strip decision yields a JSON
    payload with the system note as the ``error`` field — that's what the
    model sees in place of the original failing tool output.
    """
    controller = ToolCallGuardrailController()
    controller.after_call("memory", {}, MEMORY_LIMIT_ERROR, failed=True)
    decision = controller.after_call("memory", {}, MEMORY_LIMIT_ERROR, failed=True)

    payload = json.loads(toolguard_synthetic_result(decision))
    assert "removed it from your tool surface" in payload["error"].lower()
    assert payload["guardrail"]["code"] == "same_error_consecutive_strip"
    assert payload["guardrail"]["action"] == "strip"


def test_bug_reproduction_44_call_loop_breaks_at_attempt_three():
    """End-to-end reproduction of the DTSI-26 production bug.

    Simulate the 44-API-call loop from session 20260526_195246_77c08498
    by repeatedly issuing ``memory.add`` with self-talk content that all
    triggers "Memory at 2,161/2,200 chars" identically. With defaults,
    the loop is broken by attempt 3 — first 2 attempts produce the real
    error, third attempt is a strip bounce, no further calls reach the
    memory tool this turn.
    """
    controller = ToolCallGuardrailController()
    attempts = []
    for i in range(44):
        before = controller.before_call("memory", {"action": "add", "content": f"self talk #{i}"})
        if before.action == "strip":
            attempts.append(("before_strip", i))
            # Subsequent calls in this turn would all be stripped too —
            # the executor would return synthetic results without invoking
            # the tool. Simulate that by recording the strip and continuing.
            continue
        attempts.append(("allowed", i))
        decision = controller.after_call(
            "memory",
            {"action": "add", "content": f"self talk #{i}"},
            MEMORY_LIMIT_ERROR,
            failed=True,
        )
        if decision.action == "strip":
            attempts.append(("after_strip", i))

    # First 2 attempts: allowed (then strip fires in after_call on attempt 2).
    assert attempts[0] == ("allowed", 0)
    assert attempts[1] == ("allowed", 1)
    assert attempts[2] == ("after_strip", 1)
    # From attempt 2 onwards (index 2 in iteration), before_call bounces.
    # The remaining 42 attempts (indices 2..43) all hit before_strip.
    before_strips = [a for a in attempts if a[0] == "before_strip"]
    assert len(before_strips) == 42, f"expected 42 before_strips, got {len(before_strips)}"
    # No halt — turn continues.
    assert controller.halt_decision is None


def test_error_text_extracts_and_hashes_through_json_error_field():
    from agent.tool_guardrails import _error_text, _error_text_hash

    payload_a = json.dumps({"success": False, "error": "Memory full at 100/200 chars."})
    payload_b = json.dumps({"error": "Memory full at 100/200 chars.", "current": ["x"]})
    payload_c = json.dumps({"error": "Memory full at 100/200 chars.", "current": ["x", "y"]})

    # Both extract the same error text → same hash even though `current` differs.
    assert _error_text_hash(payload_b) == _error_text_hash(payload_c)
    # Bare-payload extraction matches too.
    assert _error_text(payload_a) == _error_text(payload_b)


def test_error_text_normalizes_whitespace_and_case():
    from agent.tool_guardrails import _error_text

    a = "Memory at 2,161/2,200 chars.  Adding this entry would exceed the limit."
    b = "memory at 2,161/2,200 chars. adding this entry would exceed the limit."
    assert _error_text(a) == _error_text(b)


def test_reset_for_turn_clears_loop_break_state():
    controller = ToolCallGuardrailController()
    controller.after_call("memory", {}, MEMORY_LIMIT_ERROR, failed=True)
    controller.after_call("memory", {}, MEMORY_LIMIT_ERROR, failed=True)
    # Tool is stripped — confirm
    assert controller.before_call("memory", {}).action == "strip"

    controller.reset_for_turn()

    # Fresh turn — strip set cleared, counters reset.
    assert controller.before_call("memory", {}).action == "allow"
    assert controller._tool_turn_calls == {"memory": 1}
    assert controller._stripped_this_turn == set()
