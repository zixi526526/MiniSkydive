"""Offline tests for Windows Gemini HTTP + Gemini Live UI settings & credential isolation."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from starlette.testclient import TestClient

from skydive_agent.api.server import create_app
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.llm.gemini_http import DEFAULT_HTTP_MODEL, DEFAULT_HTTP_URL

WIN_DIR = Path(__file__).resolve().parents[1] / "windows"
if str(WIN_DIR) not in sys.path:
    sys.path.insert(0, str(WIN_DIR))

import miniskydive_win  # noqa: E402
import ui_components  # noqa: E402


def test_windows_ui_dialect_classification_and_defaults() -> None:
    assert ui_components.DIALECTS["gemini"] == (DEFAULT_HTTP_URL, DEFAULT_HTTP_MODEL)
    assert ui_components.DIALECTS["gemini_live"][1] == "gemini-live-1"
    assert ui_components.is_realtime_dialect("openai_realtime") is True
    assert ui_components.is_realtime_dialect("gemini_live") is True
    for http_dialect in ("deepseek", "qwen4", "kimi", "gemini", "gemini_http", "gemini_native"):
        assert ui_components.is_realtime_dialect(http_dialect) is False
    assert ui_components.ui_protocol_value("gemini_native") == "gemini"
    assert ui_components.ui_protocol_value("gemini_http") == "gemini"
    assert ui_components.ui_protocol_value("gemini") == "gemini"
    assert ui_components.ui_protocol_value("kimi") == "deepseek"
    assert ui_components.ui_protocol_value("gemini_live") == "gemini_live"
    assert ui_components.ui_protocol_value("openai_realtime") == "openai_realtime"


def test_save_win_settings_isolates_tokens_and_strips_query_keys(tmp_path: Path, monkeypatch: Any) -> None:
    settings_file = tmp_path / "settings.json"
    monkeypatch.setattr(miniskydive_win, "_win_settings_path", lambda: settings_file)

    # Save an OpenAI-compatible HTTP endpoint + token
    miniskydive_win._save_win_settings(
        {
            "dialect": "deepseek",
            "url": "https://api.deepseek.com/v1",
            "model": "deepseek-chat",
            "token": "sk-deepseek-secret",
        }
    )
    saved = json.loads(settings_file.read_text(encoding="utf-8"))
    assert saved["token"] == "sk-deepseek-secret"

    # Re-saving same origin without typing token preserves the existing token
    miniskydive_win._save_win_settings(
        {
            "dialect": "deepseek",
            "url": "https://api.deepseek.com/v1",
            "model": "deepseek-reasoner",
        }
    )
    saved = json.loads(settings_file.read_text(encoding="utf-8"))
    assert saved["token"] == "sk-deepseek-secret"
    assert saved["model"] == "deepseek-reasoner"

    # Switching to Gemini HTTP without a replacement token MUST evict the stale DeepSeek token
    # and strip any legacy `?key=` from the URL.
    miniskydive_win._save_win_settings(
        {
            "dialect": "gemini_native",
            "url": f"{DEFAULT_HTTP_URL}?key=leaked-in-url",
            "model": DEFAULT_HTTP_MODEL,
        }
    )
    saved = json.loads(settings_file.read_text(encoding="utf-8"))
    assert saved["dialect"] == "gemini_native"
    assert saved["url"] == DEFAULT_HTTP_URL
    assert "leaked-in-url" not in saved["url"]
    assert "token" not in saved

    # Save Gemini key, then switch to custom proxy origin without key -> stale key evicted
    miniskydive_win._save_win_settings(
        {
            "dialect": "gemini",
            "url": DEFAULT_HTTP_URL,
            "model": DEFAULT_HTTP_MODEL,
            "token": "AIza-official-key",
        }
    )
    assert json.loads(settings_file.read_text(encoding="utf-8"))["token"] == "AIza-official-key"

    miniskydive_win._save_win_settings(
        {
            "dialect": "gemini",
            "url": "https://proxy.example.com/v1beta/openai",
            "model": DEFAULT_HTTP_MODEL,
        }
    )
    assert "token" not in json.loads(settings_file.read_text(encoding="utf-8"))


def test_windows_settings_roundtrip_switches_gemini_http_and_live_cleanly(tmp_path: Path) -> None:
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.context.persistent_desktop_memory = False
    cfg.agent.device_target = "windows"
    cfg.llm.dialect = "deepseek"
    cfg.llm.base_url = "https://api.deepseek.com/v1"
    cfg.llm.api_key_value = "sk-ds-key"

    app = create_app(cfg)
    with TestClient(app) as client:
        # 1. Switch to Gemini HTTP preset (as Windows UI sends on Save)
        r_gem = client.post(
            "/v1/config",
            json={
                "dialect": "gemini",
                "preset": "gemini_http",
                "url": DEFAULT_HTTP_URL,
                "model": DEFAULT_HTTP_MODEL,
            },
        )
        assert r_gem.status_code == 200
        b_gem = r_gem.json()
        assert b_gem["llm"]["dialect"] == "gemini"
        assert b_gem["llm"]["transport"] == "native"
        assert b_gem["agent"]["coord_space"] == "normalized"
        assert b_gem["agent"]["gemini_fast_profile"] == "on"
        assert b_gem["agent"]["gemini_batch_max_gui_actions"] == 2
        assert b_gem["agent"]["adaptive_settle_enabled"] == "on"
        assert app.state.runtime.cfg.llm.gemini_hedge_enabled is False
        # Cross-provider DeepSeek key must have been cleared on origin switch
        assert app.state.runtime.cfg.llm.api_key_value == ""
        assert app.state.runtime.cfg.llm.api_key_cleared is True

        # 2. Switch to Gemini Live (as Windows UI sends on Save)
        r_live = client.post(
            "/v1/config",
            json={
                "dialect": "gemini_live",
                "url": ui_components.DIALECTS["gemini_live"][0],
                "model": ui_components.DIALECTS["gemini_live"][1],
                "token": "AIza-live-key",
            },
        )
        assert r_live.status_code == 200
        b_live = r_live.json()
        assert b_live["realtime_provider"] == "gemini_live"
        assert b_live["llm"]["model"] == "gemini-live-1"
        assert b_live["agent"]["coord_space"] == "pixel"
        assert b_live["agent"]["gemini_fast_profile"] == "off"
        assert b_live["llm"]["transport"] == "openai_compat"
