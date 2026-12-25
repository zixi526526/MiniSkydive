"""Tests for Gemini HTTP origin isolation, `/v1/config` routing, and Windows/Linux presets."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from starlette.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from linux import miniskydive_linux
from skydive_agent.api.server import create_app
from skydive_agent.config import AppConfig, LLMConfig, VADConfig
from skydive_agent.llm.client import UnifiedDualModeLLM
from skydive_agent.llm.gemini_http import (
    DEFAULT_HTTP_MODEL,
    DEFAULT_HTTP_URL,
    gemini_http_origin,
    normalize_http_dialect,
    strip_url_query_key,
)
from windows import miniskydive_win, ui_components


def test_strip_url_query_key_and_origin_helpers() -> None:
    clean, tok = strip_url_query_key(
        "https://generativelanguage.googleapis.com/v1beta/openai?foo=1&key=AIza+fake-123&bar=2#frag"
    )
    assert clean == "https://generativelanguage.googleapis.com/v1beta/openai?foo=1&bar=2#frag"
    assert tok == "AIza+fake-123"
    assert strip_url_query_key("https://example.com/v1?") == ("https://example.com/v1", "")
    assert strip_url_query_key("https://example.com/v1") == ("https://example.com/v1", "")

    assert normalize_http_dialect("GEMINI_HTTP") == "gemini"
    assert normalize_http_dialect("gemini-http") == "gemini"
    assert normalize_http_dialect("gemini-native") == "gemini_native"
    assert normalize_http_dialect("deepseek") == "deepseek"

    assert gemini_http_origin(LLMConfig(dialect="gemini", base_url=DEFAULT_HTTP_URL)) == (
        "google",
        "generativelanguage.googleapis.com",
    )
    assert gemini_http_origin(LLMConfig(dialect="gemini", base_url="")) == (
        "google",
        "generativelanguage.googleapis.com",
    )
    assert gemini_http_origin(
        LLMConfig(
            dialect="gemini_live",
            base_url="wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
        )
    ) == ("google", "generativelanguage.googleapis.com")
    # Scheme matters for custom Gemini proxies and schemeless URLs never classify as Google
    assert gemini_http_origin(LLMConfig(dialect="gemini", base_url="https://proxy.example.com/v1")) == (
        "custom_gemini",
        "https://proxy.example.com",
    )
    assert gemini_http_origin(LLMConfig(dialect="gemini", base_url="http://proxy.example.com/v1")) == (
        "custom_gemini",
        "http://proxy.example.com",
    )
    assert gemini_http_origin(LLMConfig(dialect="gemini", base_url="proxy.example.com/v1")) == (
        "custom_gemini",
        "proxy.example.com/v1",
    )
    # Non-Gemini dialects return None even if base_url still points at Google
    assert gemini_http_origin(LLMConfig(dialect="openai_realtime", base_url=DEFAULT_HTTP_URL)) is None
    assert gemini_http_origin(LLMConfig(dialect="deepseek", base_url="https://api.deepseek.com/v1")) is None

    # Compat client strips ?key= before appending /chat/completions
    llm = UnifiedDualModeLLM(LLMConfig(dialect="gemini", base_url=DEFAULT_HTTP_URL + "/?key=secret-key&foo=1"))
    assert llm._endpoint() == f"{DEFAULT_HTTP_URL}/chat/completions?foo=1"


def test_server_config_gemini_http_isolation_and_blank_url_fallback(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("SKYDIVE_API_TOKEN", "env-shared-token")
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.context.persistent_desktop_memory = False
    cfg.llm.dialect = "deepseek"
    cfg.llm.base_url = "https://api.deepseek.com/v1"
    cfg.llm.api_key_value = "sk-deepseek-secret"

    app = create_app(cfg)
    with TestClient(app) as client:
        # Switching to Gemini HTTP with blank URL falls back to official Google HTTPS and blocks prior/env key leak
        r = client.post("/v1/config", json={"dialect": "GEMINI_HTTP", "url": "", "model": "gemini-helium"})
        assert r.status_code == 200
        body = r.json()
        assert body["llm"]["dialect"] == "gemini"
        assert body["llm"]["base_url"] == DEFAULT_HTTP_URL
        assert body["llm"]["realtime_provider"] is None
        assert body["llm"]["has_api_key"] is False

        # Set a Google key and strip ?key= query param cleanly (without trailing slash)
        r = client.post(
            "/v1/config",
            json={
                "dialect": "gemini",
                "url": DEFAULT_HTTP_URL + "/?key=should-be-stripped&keep=1",
                "token": "google-key-123",
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert "should-be-stripped" not in body["url"]
        assert body["url"] == DEFAULT_HTTP_URL + "/?keep=1"
        assert body["has_token"] is True

        # Switching to a custom Gemini proxy clears the official Google key and does NOT fall back to SKYDIVE_API_TOKEN
        r = client.post(
            "/v1/config",
            json={"dialect": "gemini", "url": "https://proxy.example.com/v1beta/openai"},
        )
        assert r.status_code == 200
        assert r.json()["has_token"] is False

        # Switching from HTTPS to HTTP on the same custom proxy clears the stored key
        r = client.post(
            "/v1/config",
            json={"dialect": "gemini", "url": "https://proxy.example.com/v1beta/openai", "token": "proxy-https-key"},
        )
        assert r.json()["has_token"] is True
        r = client.post(
            "/v1/config",
            json={"dialect": "gemini", "url": "http://proxy.example.com/v1beta/openai"},
        )
        assert r.json()["has_token"] is False

        # Switching from gemini -> openai_realtime without URL clears Google key (never leaks to OpenAI)
        r = client.post(
            "/v1/config",
            json={"dialect": "gemini", "url": DEFAULT_HTTP_URL, "token": "google-key-456"},
        )
        assert r.json()["has_token"] is True
        r = client.post("/v1/config", json={"dialect": "openai_realtime"})
        assert r.status_code == 200
        assert r.json()["has_token"] is False

        # Switching from gemini_live -> gemini without model replaces stale Live model and exits realtime
        r = client.post(
            "/v1/config",
            json={
                "dialect": "gemini_live",
                "url": "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
                "model": "gemini-2.0-flash-live-001",
                "token": "google-live-key",
            },
        )
        assert r.json()["realtime_provider"] == "gemini_live"
        r = client.post("/v1/config", json={"dialect": "gemini"})
        assert r.status_code == 200
        body = r.json()
        assert body["url"] == DEFAULT_HTTP_URL
        assert body["model"] == DEFAULT_HTTP_MODEL
        assert body["realtime_provider"] is None
        assert body["has_token"] is True


def test_get_config_reports_gemini_api_key_when_base_url_blank(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "env-gemini-key")
    monkeypatch.delenv("SKYDIVE_API_TOKEN", raising=False)
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.context.persistent_desktop_memory = False
    cfg.llm.dialect = "gemini"
    cfg.llm.base_url = ""
    app = create_app(cfg)
    with TestClient(app) as client:
        assert client.get("/v1/config").json()["has_token"] is True


def test_desktop_settings_persistence_clears_token_on_empty_string(tmp_path: Path, monkeypatch: Any) -> None:
    win_file = tmp_path / "win_settings.json"
    linux_file = tmp_path / "linux_settings.json"
    monkeypatch.setattr(miniskydive_win, "_win_settings_path", lambda: win_file)
    monkeypatch.setattr(miniskydive_linux, "_linux_settings_path", lambda: linux_file)

    miniskydive_win._save_win_settings({"dialect": "deepseek", "token": "sk-old"})
    assert miniskydive_win._load_saved_win_settings()["token"] == "sk-old"
    miniskydive_win._save_win_settings({"dialect": "gemini", "token": ""})
    assert "token" not in miniskydive_win._load_saved_win_settings()

    miniskydive_linux._save_linux_settings({"dialect": "deepseek", "token": "sk-old"})
    assert miniskydive_linux._load_saved_linux_settings()["token"] == "sk-old"
    miniskydive_linux._save_linux_settings({"dialect": "gemini", "token": ""})
    assert "token" not in miniskydive_linux._load_saved_linux_settings()


def test_windows_ui_components_gemini_http_presets() -> None:
    assert ui_components.DIALECTS["gemini"] == (DEFAULT_HTTP_URL, DEFAULT_HTTP_MODEL)
    assert ui_components._is_realtime_dialect("gemini") is False
    assert ui_components._is_realtime_dialect("deepseek") is False
    assert ui_components._is_realtime_dialect("openai_realtime") is True
    assert ui_components._is_realtime_dialect("gemini_live") is True
    assert ui_components._ui_dialect_value("GEMINI_HTTP") == "gemini"
    assert ui_components._ui_dialect_value("gemini_native") == "gemini"
    assert ui_components._switching_provider_origin("deepseek", "http://127.0.0.1:8000/v1", "gemini", DEFAULT_HTTP_URL) is True
    assert ui_components._switching_provider_origin(
        "gemini",
        DEFAULT_HTTP_URL,
        "gemini_live",
        ui_components.DIALECTS["gemini_live"][0],
    ) is False
    assert ui_components._switching_provider_origin(
        "gemini",
        DEFAULT_HTTP_URL,
        "gemini",
        "https://proxy.example.com/v1",
    ) is True
