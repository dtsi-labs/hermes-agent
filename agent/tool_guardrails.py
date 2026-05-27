"""Pure tool-call loop guardrail primitives.

The controller in this module is intentionally side-effect free: it tracks
per-turn tool-call observations and returns decisions. Runtime code owns whether
those decisions become warning guidance, synthetic tool results, or controlled
turn halts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Mapping

from utils import safe_json_loads
from agent.tool_result_classification import file_mutation_result_landed

logger = logging.getLogger(__name__)

LOOP_BREAK_ENV_VAR = "HERMES_TOOL_LOOP_GUARD"


IDEMPOTENT_TOOL_NAMES = frozenset(
    {
        "read_file",
        "search_files",
        "web_search",
        "web_extract",
        "session_search",
        "browser_snapshot",
        "browser_console",
        "browser_get_images",
        "mcp_filesystem_read_file",
        "mcp_filesystem_read_text_file",
        "mcp_filesystem_read_multiple_files",
        "mcp_filesystem_list_directory",
        "mcp_filesystem_list_directory_with_sizes",
        "mcp_filesystem_directory_tree",
        "mcp_filesystem_get_file_info",
        "mcp_filesystem_search_files",
    }
)

MUTATING_TOOL_NAMES = frozenset(
    {
        "terminal",
        "execute_code",
        "write_file",
        "patch",
        "todo",
        "memory",
        "skill_manage",
        "browser_click",
        "browser_type",
        "browser_press",
        "browser_scroll",
        "browser_navigate",
        "send_message",
        "cronjob",
        "delegate_task",
        "process",
    }
)

# Default per-tool, per-turn call budgets (separate from
# ``exact_failure_block_after``, which keys on tool+args signature).
# Stateful tools that mutate buffered state get a tight budget so a model
# that cannot reason out the recovery (PRD: grok-4.3 + memory "limit
# exceeded") cannot spin past one initial attempt + one retry.
DEFAULT_PER_TOOL_TURN_BUDGET: Mapping[str, int] = {
    "memory": 2,
}

# Generic fail-safe applied to any tool without an explicit per-tool entry.
# Sized so power tools (read_file, grep) can iterate freely within a single
# user turn while still cutting off a runaway loop before the 44-call
# pathology observed on 2026-05-26. Set to ``None`` to disable the
# generic ceiling and rely solely on per-tool entries.
DEFAULT_TURN_BUDGET_FALLBACK: int = 25


@dataclass(frozen=True)
class ToolCallGuardrailConfig:
    """Thresholds for per-turn tool-call loop detection.

    Warnings are enabled by default and never prevent tool execution. Hard stops
    are explicit opt-in so interactive CLI/TUI sessions get a gentle nudge unless
    the user enables circuit-breaker behavior in config.yaml.
    """

    warnings_enabled: bool = True
    hard_stop_enabled: bool = False
    exact_failure_warn_after: int = 2
    exact_failure_block_after: int = 5
    same_tool_failure_warn_after: int = 3
    same_tool_failure_halt_after: int = 8
    no_progress_warn_after: int = 2
    no_progress_block_after: int = 5
    # ── Loop-break layer (DTSI-26 — break tool retry loops on repeat error)
    # Independent of ``hard_stop_enabled``: defaults ON so the legacy
    # soft-warning behavior stays unchanged for users who rely on it,
    # but a runaway "same error 44 times" loop is always cut off.
    loop_break_enabled: bool = True
    # Per-tool, per-turn call budget. Counter increments on every
    # ``before_call`` so the cap covers attempts (not just completions).
    per_tool_turn_budget: Mapping[str, int] = field(
        default_factory=lambda: dict(DEFAULT_PER_TOOL_TURN_BUDGET)
    )
    # Fallback budget for tools without a per-tool entry. ``None`` disables.
    default_turn_budget: int | None = DEFAULT_TURN_BUDGET_FALLBACK
    # Halt after N consecutive identical failures from the same tool
    # within a single user turn (regardless of args). PRD spec: 2.
    same_error_block_after: int = 2
    idempotent_tools: frozenset[str] = field(default_factory=lambda: IDEMPOTENT_TOOL_NAMES)
    mutating_tools: frozenset[str] = field(default_factory=lambda: MUTATING_TOOL_NAMES)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "ToolCallGuardrailConfig":
        """Build config from the `tool_loop_guardrails` config.yaml section."""
        if not isinstance(data, Mapping):
            return cls()

        warn_after = data.get("warn_after")
        if not isinstance(warn_after, Mapping):
            warn_after = {}
        hard_stop_after = data.get("hard_stop_after")
        if not isinstance(hard_stop_after, Mapping):
            hard_stop_after = {}

        defaults = cls()

        per_tool_raw = data.get("per_tool_turn_budget")
        per_tool_budget: dict[str, int] = dict(defaults.per_tool_turn_budget)
        if isinstance(per_tool_raw, Mapping):
            for tool_name, raw_budget in per_tool_raw.items():
                if not isinstance(tool_name, str):
                    continue
                parsed = _positive_int(raw_budget, 0)
                if parsed >= 1:
                    per_tool_budget[tool_name] = parsed
                elif raw_budget in (0, "0", False):
                    # Allow explicit disable per tool.
                    per_tool_budget.pop(tool_name, None)

        default_turn_budget_raw = data.get("default_turn_budget")
        if default_turn_budget_raw is None:
            default_turn_budget = defaults.default_turn_budget
        elif default_turn_budget_raw in (0, "0", False, "false", "off", "none", "null"):
            default_turn_budget = None
        else:
            default_turn_budget = _positive_int(
                default_turn_budget_raw, defaults.default_turn_budget or 0,
            ) or None

        return cls(
            warnings_enabled=_as_bool(data.get("warnings_enabled"), defaults.warnings_enabled),
            hard_stop_enabled=_as_bool(data.get("hard_stop_enabled"), defaults.hard_stop_enabled),
            exact_failure_warn_after=_positive_int(
                warn_after.get("exact_failure", data.get("exact_failure_warn_after")),
                defaults.exact_failure_warn_after,
            ),
            same_tool_failure_warn_after=_positive_int(
                warn_after.get("same_tool_failure", data.get("same_tool_failure_warn_after")),
                defaults.same_tool_failure_warn_after,
            ),
            no_progress_warn_after=_positive_int(
                warn_after.get("idempotent_no_progress", data.get("no_progress_warn_after")),
                defaults.no_progress_warn_after,
            ),
            exact_failure_block_after=_positive_int(
                hard_stop_after.get("exact_failure", data.get("exact_failure_block_after")),
                defaults.exact_failure_block_after,
            ),
            same_tool_failure_halt_after=_positive_int(
                hard_stop_after.get("same_tool_failure", data.get("same_tool_failure_halt_after")),
                defaults.same_tool_failure_halt_after,
            ),
            no_progress_block_after=_positive_int(
                hard_stop_after.get("idempotent_no_progress", data.get("no_progress_block_after")),
                defaults.no_progress_block_after,
            ),
            loop_break_enabled=_as_bool(
                data.get("loop_break_enabled"), defaults.loop_break_enabled,
            ),
            per_tool_turn_budget=per_tool_budget,
            default_turn_budget=default_turn_budget,
            same_error_block_after=_positive_int(
                data.get("same_error_block_after"), defaults.same_error_block_after,
            ),
        )


@dataclass(frozen=True)
class ToolCallSignature:
    """Stable, non-reversible identity for a tool name plus canonical args."""

    tool_name: str
    args_hash: str

    @classmethod
    def from_call(cls, tool_name: str, args: Mapping[str, Any] | None) -> "ToolCallSignature":
        canonical = canonical_tool_args(args or {})
        return cls(tool_name=tool_name, args_hash=_sha256(canonical))

    def to_metadata(self) -> dict[str, str]:
        """Return public metadata without raw argument values."""
        return {"tool_name": self.tool_name, "args_hash": self.args_hash}


@dataclass(frozen=True)
class ToolGuardrailDecision:
    """Decision returned by the tool-call guardrail controller."""

    action: str = "allow"  # allow | warn | block | halt
    code: str = "allow"
    message: str = ""
    tool_name: str = ""
    count: int = 0
    signature: ToolCallSignature | None = None

    @property
    def allows_execution(self) -> bool:
        return self.action in {"allow", "warn"}

    @property
    def should_halt(self) -> bool:
        return self.action in {"block", "halt"}

    def to_metadata(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "action": self.action,
            "code": self.code,
            "message": self.message,
            "tool_name": self.tool_name,
            "count": self.count,
        }
        if self.signature is not None:
            data["signature"] = self.signature.to_metadata()
        return data


def canonical_tool_args(args: Mapping[str, Any]) -> str:
    """Return sorted compact JSON for parsed tool arguments."""
    if not isinstance(args, Mapping):
        raise TypeError(f"tool args must be a mapping, got {type(args).__name__}")
    return json.dumps(
        args,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def classify_tool_failure(tool_name: str, result: str | None) -> tuple[bool, str]:
    """Safety-fallback classifier used only when callers don't pass ``failed``.

    Mirrors ``agent.display._detect_tool_failure`` exactly so the guardrail
    never disagrees with the CLI's user-visible ``[error]`` tag. Production
    callers in ``run_agent.py`` always pass an explicit ``failed=`` derived
    from ``_detect_tool_failure``; this function exists so standalone callers
    (tests, tooling) still get consistent behavior.
    """
    if result is None:
        return False, ""
    if file_mutation_result_landed(tool_name, result):
        return False, ""

    if tool_name == "terminal":
        data = safe_json_loads(result)
        if isinstance(data, dict):
            exit_code = data.get("exit_code")
            if exit_code is not None and exit_code != 0:
                return True, f" [exit {exit_code}]"
        return False, ""

    if tool_name == "memory":
        data = safe_json_loads(result)
        if isinstance(data, dict):
            if data.get("success") is False and "exceed the limit" in data.get("error", ""):
                return True, " [full]"

    lower = result[:500].lower()
    if '"error"' in lower or '"failed"' in lower or result.startswith("Error"):
        return True, " [error]"

    return False, ""


class ToolCallGuardrailController:
    """Per-turn controller for repeated failed/non-progressing tool calls."""

    def __init__(self, config: ToolCallGuardrailConfig | None = None):
        self.config = config or ToolCallGuardrailConfig()
        self.reset_for_turn()

    def reset_for_turn(self) -> None:
        self._exact_failure_counts: dict[ToolCallSignature, int] = {}
        self._same_tool_failure_counts: dict[str, int] = {}
        self._no_progress: dict[ToolCallSignature, tuple[str, int]] = {}
        self._halt_decision: ToolGuardrailDecision | None = None
        # ── Loop-break layer state (per user turn) ────────────────────
        # call counters cover ATTEMPTS not completions — incremented on
        # every ``before_call`` so a blocked tool still consumes from the
        # budget, mirroring the model's intent.
        self._tool_turn_calls: dict[str, int] = {}
        # last error hash + consecutive identical-error count per tool
        self._last_error_hash_by_tool: dict[str, str] = {}
        self._same_error_count_by_tool: dict[str, int] = {}
        # tools that have been stripped (removed from surface) this turn
        self._stripped_this_turn: set[str] = set()

    @property
    def halt_decision(self) -> ToolGuardrailDecision | None:
        return self._halt_decision

    def _loop_break_active(self) -> bool:
        """Return True if the loop-break layer should fire this call.

        Honors the config flag plus the ``HERMES_TOOL_LOOP_GUARD`` env var
        (``0``/``off``/``false`` disables) — env wins so ops can roll back
        without restarting / editing config.
        """
        env_override = os.environ.get(LOOP_BREAK_ENV_VAR)
        if env_override is not None:
            env_lowered = env_override.strip().lower()
            if env_lowered in {"0", "false", "off", "no", "disabled"}:
                return False
            if env_lowered in {"1", "true", "on", "yes", "enabled"}:
                return True
        return self.config.loop_break_enabled

    def _budget_for(self, tool_name: str) -> int | None:
        explicit = self.config.per_tool_turn_budget.get(tool_name)
        if explicit is not None:
            try:
                explicit_int = int(explicit)
            except (TypeError, ValueError):
                explicit_int = 0
            return explicit_int if explicit_int >= 1 else None
        return self.config.default_turn_budget

    def before_call(self, tool_name: str, args: Mapping[str, Any] | None) -> ToolGuardrailDecision:
        signature = ToolCallSignature.from_call(tool_name, _coerce_args(args))

        # ── Loop-break: per-tool turn budget + stripped-tool short-circuit ──
        # Runs ahead of the legacy hard-stop layer so the budget bites
        # even when ``hard_stop_enabled`` is left at its False default.
        if self._loop_break_active():
            # Already-stripped tool: bounce with the system note, do NOT halt.
            if tool_name in self._stripped_this_turn:
                message = (
                    f"{tool_name} was removed from your tool surface for this "
                    "turn after repeated errors or budget exhaustion. Continue "
                    "without it; do not call it again this turn."
                )
                decision = ToolGuardrailDecision(
                    action="strip",
                    code="tool_stripped_for_turn",
                    message=message,
                    tool_name=tool_name,
                    signature=signature,
                )
                logger.warning(
                    "tool_loop_guard: bounced stripped tool %s (model retried)",
                    tool_name,
                )
                return decision

            budget = self._budget_for(tool_name)
            if budget is not None:
                attempt_count = self._tool_turn_calls.get(tool_name, 0) + 1
                self._tool_turn_calls[tool_name] = attempt_count
                if attempt_count > budget:
                    self._stripped_this_turn.add(tool_name)
                    message = (
                        f"{tool_name} per-turn call budget exhausted "
                        f"({attempt_count - 1}/{budget} calls already made this turn). "
                        "I have removed it from your tool surface for this turn. "
                        "Continue without it; do NOT retry the same tool again "
                        "this turn."
                    )
                    decision = ToolGuardrailDecision(
                        action="strip",
                        code="per_tool_turn_budget_exhausted",
                        message=message,
                        tool_name=tool_name,
                        count=attempt_count,
                        signature=signature,
                    )
                    logger.warning(
                        "tool_loop_guard: per-turn budget exhausted for %s "
                        "(attempt %d > budget %d) — stripping for rest of turn",
                        tool_name, attempt_count, budget,
                    )
                    return decision

        if not self.config.hard_stop_enabled:
            return ToolGuardrailDecision(tool_name=tool_name, signature=signature)

        exact_count = self._exact_failure_counts.get(signature, 0)
        if exact_count >= self.config.exact_failure_block_after:
            decision = ToolGuardrailDecision(
                action="block",
                code="repeated_exact_failure_block",
                message=(
                    f"Blocked {tool_name}: the same tool call failed {exact_count} "
                    "times with identical arguments. Stop retrying it unchanged; "
                    "change strategy or explain the blocker."
                ),
                tool_name=tool_name,
                count=exact_count,
                signature=signature,
            )
            self._halt_decision = decision
            return decision

        if self._is_idempotent(tool_name):
            record = self._no_progress.get(signature)
            if record is not None:
                _result_hash, repeat_count = record
                if repeat_count >= self.config.no_progress_block_after:
                    decision = ToolGuardrailDecision(
                        action="block",
                        code="idempotent_no_progress_block",
                        message=(
                            f"Blocked {tool_name}: this read-only call returned the same "
                            f"result {repeat_count} times. Stop repeating it unchanged; "
                            "use the result already provided or try a different query."
                        ),
                        tool_name=tool_name,
                        count=repeat_count,
                        signature=signature,
                    )
                    self._halt_decision = decision
                    return decision

        return ToolGuardrailDecision(tool_name=tool_name, signature=signature)

    def after_call(
        self,
        tool_name: str,
        args: Mapping[str, Any] | None,
        result: str | None,
        *,
        failed: bool | None = None,
    ) -> ToolGuardrailDecision:
        args = _coerce_args(args)
        signature = ToolCallSignature.from_call(tool_name, args)
        if failed is None:
            failed, _ = classify_tool_failure(tool_name, result)

        # ── Loop-break: same-error consecutive break ──────────────────
        # Model-agnostic guard against the DTSI-26 memory-retry loop:
        # if the same tool returns the same error message N times in a
        # row (default 2 — initial + retry), strip its output for the
        # rest of the turn and tell the model the tool was removed.
        if self._loop_break_active() and failed:
            error_hash = _error_text_hash(result)
            prev_hash = self._last_error_hash_by_tool.get(tool_name)
            if prev_hash == error_hash and error_hash:
                same_count = self._same_error_count_by_tool.get(tool_name, 1) + 1
            else:
                same_count = 1
            self._last_error_hash_by_tool[tool_name] = error_hash
            self._same_error_count_by_tool[tool_name] = same_count
            if same_count >= self.config.same_error_block_after:
                self._stripped_this_turn.add(tool_name)
                excerpt = _short_error_excerpt(result)
                excerpt_part = f" ({excerpt!r})" if excerpt else ""
                message = (
                    f"The {tool_name} tool returned the same error {same_count} "
                    f"times this turn{excerpt_part}. I have removed it from your "
                    "tool surface for this turn. Continue without it; do not "
                    "retry the same tool again this turn."
                )
                decision = ToolGuardrailDecision(
                    action="strip",
                    code="same_error_consecutive_strip",
                    message=message,
                    tool_name=tool_name,
                    count=same_count,
                    signature=signature,
                )
                logger.warning(
                    "tool_loop_guard: stripping %s after %d consecutive identical errors",
                    tool_name, same_count,
                )
                return decision
        elif self._loop_break_active() and not failed:
            self._last_error_hash_by_tool.pop(tool_name, None)
            self._same_error_count_by_tool.pop(tool_name, None)

        if failed:
            exact_count = self._exact_failure_counts.get(signature, 0) + 1
            self._exact_failure_counts[signature] = exact_count
            self._no_progress.pop(signature, None)

            same_count = self._same_tool_failure_counts.get(tool_name, 0) + 1
            self._same_tool_failure_counts[tool_name] = same_count

            if self.config.hard_stop_enabled and same_count >= self.config.same_tool_failure_halt_after:
                decision = ToolGuardrailDecision(
                    action="halt",
                    code="same_tool_failure_halt",
                    message=(
                        f"Stopped {tool_name}: it failed {same_count} times this turn. "
                        "Stop retrying the same failing tool path and choose a different approach."
                    ),
                    tool_name=tool_name,
                    count=same_count,
                    signature=signature,
                )
                self._halt_decision = decision
                return decision

            if self.config.warnings_enabled and exact_count >= self.config.exact_failure_warn_after:
                return ToolGuardrailDecision(
                    action="warn",
                    code="repeated_exact_failure_warning",
                    message=(
                        f"{tool_name} has failed {exact_count} times with identical arguments. "
                        "This looks like a loop; inspect the error and change strategy "
                        "instead of retrying it unchanged."
                    ),
                    tool_name=tool_name,
                    count=exact_count,
                    signature=signature,
                )

            if self.config.warnings_enabled and same_count >= self.config.same_tool_failure_warn_after:
                return ToolGuardrailDecision(
                    action="warn",
                    code="same_tool_failure_warning",
                    message=_tool_failure_recovery_hint(tool_name, same_count),
                    tool_name=tool_name,
                    count=same_count,
                    signature=signature,
                )

            return ToolGuardrailDecision(tool_name=tool_name, count=exact_count, signature=signature)

        self._exact_failure_counts.pop(signature, None)
        self._same_tool_failure_counts.pop(tool_name, None)

        if not self._is_idempotent(tool_name):
            self._no_progress.pop(signature, None)
            return ToolGuardrailDecision(tool_name=tool_name, signature=signature)

        result_hash = _result_hash(result)
        previous = self._no_progress.get(signature)
        repeat_count = 1
        if previous is not None and previous[0] == result_hash:
            repeat_count = previous[1] + 1
        self._no_progress[signature] = (result_hash, repeat_count)

        if self.config.warnings_enabled and repeat_count >= self.config.no_progress_warn_after:
            return ToolGuardrailDecision(
                action="warn",
                code="idempotent_no_progress_warning",
                message=(
                    f"{tool_name} returned the same result {repeat_count} times. "
                    "Use the result already provided or change the query instead of "
                    "repeating it unchanged."
                ),
                tool_name=tool_name,
                count=repeat_count,
                signature=signature,
            )

        return ToolGuardrailDecision(tool_name=tool_name, count=repeat_count, signature=signature)

    def _is_idempotent(self, tool_name: str) -> bool:
        if tool_name in self.config.mutating_tools:
            return False
        return tool_name in self.config.idempotent_tools


def toolguard_synthetic_result(decision: ToolGuardrailDecision) -> str:
    """Build a synthetic role=tool content string for a blocked tool call."""
    return json.dumps(
        {
            "error": decision.message,
            "guardrail": decision.to_metadata(),
        },
        ensure_ascii=False,
    )


def append_toolguard_guidance(result: str, decision: ToolGuardrailDecision) -> str:
    """Append runtime guidance to the current tool result content.

    For ``warn`` / ``halt`` actions, appends a tagged guidance suffix.
    For ``strip`` actions (loop-break layer), REPLACES the result with
    the synthetic system note so the model never sees the original
    failing payload a second time. ``allow`` / ``block`` actions are
    passed through unchanged (callers handle those explicitly).
    """
    if decision.action == "strip" and decision.message:
        return toolguard_synthetic_result(decision)
    if decision.action not in {"warn", "halt"} or not decision.message:
        return result
    label = "Tool loop hard stop" if decision.action == "halt" else "Tool loop warning"
    suffix = (
        f"\n\n[{label}: "
        f"{decision.code}; count={decision.count}; {decision.message}]"
    )
    return (result or "") + suffix


def _tool_failure_recovery_hint(tool_name: str, count: int) -> str:
    """Action-oriented guidance for recovering from repeated tool failures."""
    common = (
        f"{tool_name} has failed {count} times this turn. This looks like a loop. "
        "Do not switch to text-only replies; keep using tools, but diagnose before retrying. "
        "First inspect the latest error/output and verify your assumptions. "
    )
    if tool_name == "terminal":
        return common + (
            "For terminal failures, run a small diagnostic such as `pwd && ls -la` "
            "in the same tool, then try an absolute path, a simpler command, a different "
            "working directory, or a different tool such as read_file/write_file/patch."
        )
    return common + (
        "Try different arguments, a narrower query/path, an absolute path when relevant, "
        "or a different tool that can make progress. If the blocker is external, report "
        "the blocker after one diagnostic attempt instead of repeating the same failing path."
    )


def _coerce_args(args: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return args if isinstance(args, Mapping) else {}


def _result_hash(result: str | None) -> str:
    parsed = safe_json_loads(result or "")
    if parsed is not None:
        try:
            canonical = json.dumps(
                parsed,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            )
        except TypeError:
            canonical = str(parsed)
    else:
        canonical = result or ""
    return _sha256(canonical)


_ERROR_FIELD_KEYS: tuple[str, ...] = ("error", "message", "detail", "errors")


def _error_text(result: Any) -> str:
    """Extract a normalized error message from a tool result for hashing.

    Returns lower-cased, whitespace-collapsed error text. Used by the
    loop-break layer so two identical errors hash the same regardless of
    surrounding metadata that may legitimately differ between calls (e.g.
    request IDs, trace contexts).
    """
    if result is None:
        return ""

    parsed = safe_json_loads(result) if isinstance(result, str) else None
    if isinstance(parsed, Mapping):
        for key in _ERROR_FIELD_KEYS:
            value = parsed.get(key)
            if isinstance(value, str) and value.strip():
                return _normalize_error_text(value)
            if isinstance(value, list) and value:
                first = value[0]
                if isinstance(first, str) and first.strip():
                    return _normalize_error_text(first)
                if isinstance(first, Mapping):
                    for sub_key in _ERROR_FIELD_KEYS:
                        sub_value = first.get(sub_key)
                        if isinstance(sub_value, str) and sub_value.strip():
                            return _normalize_error_text(sub_value)
        # Fall back to the parsed dict itself so unstructured payloads
        # still get a stable hash within the same tool call.
        try:
            return _normalize_error_text(json.dumps(parsed, sort_keys=True, default=str))
        except TypeError:
            return ""

    if isinstance(result, str):
        first_line = result.strip().split("\n", 1)[0]
        return _normalize_error_text(first_line)
    return _normalize_error_text(str(result))


def _normalize_error_text(text: str) -> str:
    """Lower-case + whitespace-collapse for stable error hashing."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip().lower()


def _error_text_hash(result: Any) -> str:
    return _sha256(_error_text(result))


def _short_error_excerpt(result: Any, max_len: int = 80) -> str:
    text = _error_text(result)
    if not text:
        return ""
    if len(text) > max_len:
        return text[:max_len].rstrip() + "..."
    return text


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on", "enabled"}:
            return True
        if lowered in {"0", "false", "no", "off", "disabled"}:
            return False
    return default


def _positive_int(value: Any, default: int) -> int:
    if value is None:
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 1 else default


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
