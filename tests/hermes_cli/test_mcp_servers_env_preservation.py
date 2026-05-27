"""Regression tests for DTSI-25: mcp_servers.*.env preservation across rewrites.

Context — twice in May 2026 the user's ``mcp_servers.zone2-charts.env`` block
(containing ``${INTERVALS_ICU_API_KEY}`` and ``${INTERVALS_ICU_ATHLETE_ID}``
passthroughs) was silently wiped after unrelated config writes. The backups
``config.yaml.post-hermes-config-set-strip-20260524`` and
``config.yaml.pre-zone2charts-env-passthrough-20260526`` survived the
strip events long enough to confirm the pattern. Chart-overlay tools
broke with "no intervals.icu credentials" until the env block was
manually restored.

These tests cover the two writer codepaths that mutate ``config.yaml``:

  1. ``set_config_value("model", "X")`` — the documented public path. Uses
     ``yaml.safe_load`` + ``_set_nested`` + ``atomic_yaml_write``; should
     pass through unrelated keys byte-for-byte.
  2. ``_save_mcp_server("new-srv", {...})`` — the ``hermes mcp add`` /
     ``hermes mcp configure`` path. Uses ``load_config()`` +
     ``save_config()``; goes through ``_deep_merge`` / ``_expand_env_vars`` /
     ``_preserve_env_ref_templates`` and now ``_preserve_mcp_servers_env``.

Fixture configs mimic the production layout that was being wiped — multiple
``mcp_servers.*`` entries including a custom ``env:`` block with ``${VAR}``
references.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
import yaml

from hermes_cli.config import (
    _preserve_mcp_servers_env,
    load_config,
    save_config,
    set_config_value,
)
from hermes_cli.mcp_config import _save_mcp_server


_FIXTURE_WITH_ENV_BLOCK = """\
model:
  default: grok-4.3
  provider: xai-oauth
mcp_servers:
  intervals-icu:
    command: /opt/intervals-icu-mcp/bin/intervals-icu-mcp
    args: []
  garmin-connect:
    command: uv
    args:
    - run
    - --project
    - /opt/garmin-connect-mcp
    - garmin-connect-mcp
  zone2-charts:
    command: uv
    args:
    - run
    - --project
    - /opt/zone2-charts
    - zone2-charts-mcp
    env:
      ZONE2_CHARTS_LOG_DIR: /opt/logs
      INTERVALS_ICU_API_KEY: ${INTERVALS_ICU_API_KEY}
      INTERVALS_ICU_ATHLETE_ID: ${INTERVALS_ICU_ATHLETE_ID}
"""


@pytest.fixture(autouse=True)
def _isolated_hermes_home(tmp_path):
    """Point HERMES_HOME at a temp dir so tests never touch real config."""
    env_file = tmp_path / ".env"
    env_file.touch()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(_FIXTURE_WITH_ENV_BLOCK)
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
        yield tmp_path


def _reload_config(tmp_path) -> dict:
    return yaml.safe_load((tmp_path / "config.yaml").read_text()) or {}


# ---------------------------------------------------------------------------
# Direct unit test for the new helper
# ---------------------------------------------------------------------------

class TestPreserveMcpServersEnvHelper:
    """``_preserve_mcp_servers_env`` is the surgical guard. Test it in isolation."""

    def test_missing_env_block_is_restored(self):
        raw = {
            "mcp_servers": {
                "zone2-charts": {
                    "command": "uv",
                    "env": {"INTERVALS_ICU_API_KEY": "${INTERVALS_ICU_API_KEY}"},
                }
            }
        }
        # Simulate a round-trip where the env block fell off entirely.
        normalized = {"mcp_servers": {"zone2-charts": {"command": "uv"}}}
        result = _preserve_mcp_servers_env(normalized, raw)
        assert result["mcp_servers"]["zone2-charts"]["env"] == {
            "INTERVALS_ICU_API_KEY": "${INTERVALS_ICU_API_KEY}"
        }

    def test_missing_env_keys_are_restored(self):
        raw = {
            "mcp_servers": {
                "zone2-charts": {
                    "command": "uv",
                    "env": {
                        "INTERVALS_ICU_API_KEY": "${INTERVALS_ICU_API_KEY}",
                        "INTERVALS_ICU_ATHLETE_ID": "${INTERVALS_ICU_ATHLETE_ID}",
                        "ZONE2_CHARTS_LOG_DIR": "/opt/logs",
                    },
                }
            }
        }
        # Only one key survived — the other two should be restored.
        normalized = {
            "mcp_servers": {
                "zone2-charts": {
                    "command": "uv",
                    "env": {"ZONE2_CHARTS_LOG_DIR": "/opt/logs"},
                }
            }
        }
        result = _preserve_mcp_servers_env(normalized, raw)
        assert result["mcp_servers"]["zone2-charts"]["env"] == {
            "INTERVALS_ICU_API_KEY": "${INTERVALS_ICU_API_KEY}",
            "INTERVALS_ICU_ATHLETE_ID": "${INTERVALS_ICU_ATHLETE_ID}",
            "ZONE2_CHARTS_LOG_DIR": "/opt/logs",
        }

    def test_intentional_server_removal_is_respected(self):
        """If a server vanished entirely, do NOT resurrect it — that masks `hermes mcp remove`."""
        raw = {
            "mcp_servers": {
                "zone2-charts": {
                    "command": "uv",
                    "env": {"INTERVALS_ICU_API_KEY": "${INTERVALS_ICU_API_KEY}"},
                }
            }
        }
        normalized = {"mcp_servers": {}}  # server removed
        result = _preserve_mcp_servers_env(normalized, raw)
        assert "zone2-charts" not in result["mcp_servers"]

    def test_surviving_env_value_wins(self):
        """If a key survived but with a new value (intentional rotation), keep the new value."""
        raw = {
            "mcp_servers": {
                "zone2-charts": {
                    "env": {"FOO": "old-value", "BAR": "${BAR}"},
                }
            }
        }
        normalized = {
            "mcp_servers": {
                "zone2-charts": {
                    "env": {"FOO": "new-value"},  # rotated; BAR was dropped
                }
            }
        }
        result = _preserve_mcp_servers_env(normalized, raw)
        assert result["mcp_servers"]["zone2-charts"]["env"] == {
            "FOO": "new-value",
            "BAR": "${BAR}",
        }

    def test_no_raw_mcp_servers_is_safe(self):
        raw = {"model": {"default": "gpt-5"}}
        normalized = {"model": {"default": "claude-4"}}
        result = _preserve_mcp_servers_env(normalized, raw)
        assert result == {"model": {"default": "claude-4"}}

    def test_warning_emitted_to_stderr(self, capsys):
        raw = {
            "mcp_servers": {
                "zone2-charts": {
                    "env": {"INTERVALS_ICU_API_KEY": "${INTERVALS_ICU_API_KEY}"},
                }
            }
        }
        normalized = {"mcp_servers": {"zone2-charts": {}}}
        _preserve_mcp_servers_env(normalized, raw)
        captured = capsys.readouterr()
        assert "restored dropped env block" in captured.err
        assert "zone2-charts" in captured.err
        assert "INTERVALS_ICU_API_KEY" in captured.err


# ---------------------------------------------------------------------------
# End-to-end: set_config_value (the documented `hermes config set` path)
# ---------------------------------------------------------------------------

class TestSetConfigValuePreservesEnvBlocks:
    """``hermes config set <unrelated_key>`` must leave env blocks byte-identical."""

    def test_setting_unrelated_root_key_preserves_env_block(self, _isolated_hermes_home):
        set_config_value("model", "gpt-5")
        reloaded = _reload_config(_isolated_hermes_home)
        env = reloaded["mcp_servers"]["zone2-charts"]["env"]
        assert env["INTERVALS_ICU_API_KEY"] == "${INTERVALS_ICU_API_KEY}"
        assert env["INTERVALS_ICU_ATHLETE_ID"] == "${INTERVALS_ICU_ATHLETE_ID}"
        assert env["ZONE2_CHARTS_LOG_DIR"] == "/opt/logs"

    def test_setting_unrelated_nested_key_preserves_env_block(self, _isolated_hermes_home):
        set_config_value("display.streaming", "true")
        reloaded = _reload_config(_isolated_hermes_home)
        env = reloaded["mcp_servers"]["zone2-charts"]["env"]
        assert env["INTERVALS_ICU_API_KEY"] == "${INTERVALS_ICU_API_KEY}"

    def test_setting_other_mcp_server_command_preserves_env_block(self, _isolated_hermes_home):
        """Mutating a sibling server must not nuke zone2-charts.env."""
        set_config_value("mcp_servers.intervals-icu.command", "/usr/local/bin/intervals-icu-mcp")
        reloaded = _reload_config(_isolated_hermes_home)
        env = reloaded["mcp_servers"]["zone2-charts"]["env"]
        assert env["INTERVALS_ICU_API_KEY"] == "${INTERVALS_ICU_API_KEY}"
        assert env["INTERVALS_ICU_ATHLETE_ID"] == "${INTERVALS_ICU_ATHLETE_ID}"


# ---------------------------------------------------------------------------
# End-to-end: _save_mcp_server (the `hermes mcp add` / `hermes mcp configure` path)
# ---------------------------------------------------------------------------

class TestSaveMcpServerPreservesOtherServersEnv:
    """``hermes mcp add <new-server>`` must not strip OTHER servers' env blocks."""

    def test_adding_new_server_preserves_existing_env_block(self, _isolated_hermes_home):
        _save_mcp_server(
            "fs-jarvis",
            {
                "command": "mcp-server-filesystem",
                "args": ["/Users/dtsy/Projects/jarvis"],
            },
        )
        reloaded = _reload_config(_isolated_hermes_home)
        # New server landed
        assert reloaded["mcp_servers"]["fs-jarvis"]["command"] == "mcp-server-filesystem"
        # zone2-charts.env survived intact (templates, not expanded values)
        env = reloaded["mcp_servers"]["zone2-charts"]["env"]
        assert env["INTERVALS_ICU_API_KEY"] == "${INTERVALS_ICU_API_KEY}"
        assert env["INTERVALS_ICU_ATHLETE_ID"] == "${INTERVALS_ICU_ATHLETE_ID}"
        assert env["ZONE2_CHARTS_LOG_DIR"] == "/opt/logs"

    def test_adding_server_when_env_var_unset_preserves_template(self, _isolated_hermes_home):
        """Even when INTERVALS_ICU_API_KEY is unset in os.environ, the template survives."""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("INTERVALS_ICU_API_KEY", None)
            _save_mcp_server("fs-jarvis", {"command": "echo", "args": []})
        reloaded = _reload_config(_isolated_hermes_home)
        env = reloaded["mcp_servers"]["zone2-charts"]["env"]
        # Must remain as a literal ${VAR} reference, not an empty string
        assert env["INTERVALS_ICU_API_KEY"] == "${INTERVALS_ICU_API_KEY}"

    def test_adding_server_when_env_var_set_does_not_leak_secret(self, _isolated_hermes_home):
        """Even with the env var SET, the on-disk template must stay as ${VAR} — not the plaintext secret."""
        with patch.dict(os.environ, {"INTERVALS_ICU_API_KEY": "real-secret-123"}):
            _save_mcp_server("fs-jarvis", {"command": "echo", "args": []})
        reloaded = _reload_config(_isolated_hermes_home)
        env = reloaded["mcp_servers"]["zone2-charts"]["env"]
        assert env["INTERVALS_ICU_API_KEY"] == "${INTERVALS_ICU_API_KEY}"
        # Sanity: the plaintext secret was NOT written to disk anywhere.
        on_disk = (_isolated_hermes_home / "config.yaml").read_text()
        assert "real-secret-123" not in on_disk


# ---------------------------------------------------------------------------
# Round-trip via load_config + save_config (the load-mutate-save pattern)
# ---------------------------------------------------------------------------

class TestLoadSaveRoundTripPreservesEnv:
    """Generic load/save callers (migrations, plugin hooks) must preserve env blocks."""

    def test_load_then_save_preserves_zone2_charts_env(self, _isolated_hermes_home):
        cfg = load_config()
        # Touch an unrelated key
        cfg.setdefault("display", {})["streaming"] = False
        save_config(cfg)
        reloaded = _reload_config(_isolated_hermes_home)
        env = reloaded["mcp_servers"]["zone2-charts"]["env"]
        assert env["INTERVALS_ICU_API_KEY"] == "${INTERVALS_ICU_API_KEY}"
        assert env["INTERVALS_ICU_ATHLETE_ID"] == "${INTERVALS_ICU_ATHLETE_ID}"

    def test_load_save_when_caller_drops_env_block_restores_it(self, _isolated_hermes_home):
        """The defensive guard: even if a buggy caller drops env from the in-memory dict, save_config restores it."""
        cfg = load_config()
        # Simulate the strip bug: caller deletes the env block in-memory.
        cfg["mcp_servers"]["zone2-charts"].pop("env", None)
        save_config(cfg)
        reloaded = _reload_config(_isolated_hermes_home)
        env = reloaded["mcp_servers"]["zone2-charts"]["env"]
        assert env["INTERVALS_ICU_API_KEY"] == "${INTERVALS_ICU_API_KEY}"
        assert env["INTERVALS_ICU_ATHLETE_ID"] == "${INTERVALS_ICU_ATHLETE_ID}"
        assert env["ZONE2_CHARTS_LOG_DIR"] == "/opt/logs"

    def test_explicit_server_removal_is_not_resurrected(self, _isolated_hermes_home):
        """`hermes mcp remove zone2-charts` legitimately drops the server — don't undo it."""
        cfg = load_config()
        cfg["mcp_servers"].pop("zone2-charts", None)
        save_config(cfg)
        reloaded = _reload_config(_isolated_hermes_home)
        assert "zone2-charts" not in reloaded.get("mcp_servers", {})
