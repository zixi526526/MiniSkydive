"""Tests verifying that Gemini HTTP robust defaults activate ONLY for the Gemini HTTP preset."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from starlette.testclient import TestClient

from skydive_agent.agent.prompts import build_gemini_fast_system_prompt, build_system_prompt
from skydive_agent.api.server import create_app
from skydive_agent.config import (
    AppConfig,
    GEMINI_HTTP_ROBUST_AGENT_DEFAULTS,
    GEMINI_HTTP_ROBUST_LLM_DEFAULTS,
    VADConfig,
    load_config,
)
from skydive_agent.llm.gemini_http import DEFAULT_HTTP_URL


def test_load_config_non_gemini_dialects_keep_upstream_defaults(tmp_path: Path, monkeypatch: Any) -> None:
    for var in (
        "SKYDIVE_DS_DIALECT",
        "SKYDIVE_API_BASE_URL",
        "SKYDIVE_DS_LLM_BASE_URL",
        "OPENAI_BASE_URL",
        "SKYDIVE_GEMINI_HTTP_TRANSPORT",
        "SKYDIVE_GEMINI_FAST_PROFILE",
    ):
        monkeypatch.delenv(var, raising=False)

    for dialect, url in (
        ("deepseek", "http://127.0.0.1:8000/v1"),
        ("qwen4", "http://127.0.0.1:8000/v1"),
        ("openai_realtime", "wss://api.openai.com/v1/realtime"),
        (
            "gemini_live",
            "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
        ),
    ):
        toml_path = tmp_path / f"{dialect}.toml"
        toml_path.write_text(
            f'[llm]\ndialect = "{dialect}"\nbase_url = "{url}"\nmodel = "test-model"\n',
            encoding="utf-8",
        )
        cfg = load_config(toml_path)
        assert cfg.llm.gemini_http_transport == "openai_compat"
        assert cfg.llm.gemini_wire_cache_strategy == "sliding_window"
        assert cfg.llm.gemini_wire_image_format == "jpeg"
        assert cfg.llm.gemini_wire_max_edge == 0
        assert cfg.agent.coord_space == "pixel"
        assert cfg.agent.gemini_fast_profile == "off"
        assert cfg.agent.gemini_reflect_policy == "smart"
        assert cfg.agent.gemini_batch_max_gui_actions == 1
        assert cfg.agent.adaptive_settle_enabled == "off"


def test_load_config_gemini_http_enables_robust_defaults_and_respects_overrides(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.delenv("SKYDIVE_GEMINI_HTTP_TRANSPORT", raising=False)
    monkeypatch.delenv("SKYDIVE_GEMINI_FAST_PROFILE", raising=False)

    toml_default = tmp_path / "gemini_default.toml"
    toml_default.write_text(
        f'[llm]\ndialect = "gemini"\nbase_url = "{DEFAULT_HTTP_URL}"\nmodel = "gemini-helium"\n',
        encoding="utf-8",
    )
    cfg = load_config(toml_default)
    assert cfg.llm.gemini_hedge_enabled is False
    for k, expected in GEMINI_HTTP_ROBUST_LLM_DEFAULTS.items():
        assert getattr(cfg.llm, k) == expected, f"llm.{k} mismatch"
    for k, expected in GEMINI_HTTP_ROBUST_AGENT_DEFAULTS.items():
        assert getattr(cfg.agent, k) == expected, f"agent.{k} mismatch"

    # Explicit TOML overrides must win over preset defaults
    toml_override = tmp_path / "gemini_override.toml"
    toml_override.write_text(
        (
            '[llm]\n'
            'dialect = "gemini"\n'
            'gemini_http_transport = "openai_compat"\n'
            'gemini_fast_hedge_delay_ms = 50\n'
            'fast_model = "gemini-3.6-flash"\n'
            '[agent]\n'
            'coord_space = "pixel"\n'
            'gemini_batch_max_gui_actions = 1\n'
        ),
        encoding="utf-8",
    )
    cfg2 = load_config(toml_override)
    assert cfg2.llm.gemini_http_transport == "openai_compat"
    assert cfg2.llm.gemini_fast_hedge_delay_ms == 50
    assert cfg2.llm.fast_model == "gemini-3.6-flash"
    assert cfg2.agent.coord_space == "pixel"
    assert cfg2.agent.gemini_batch_max_gui_actions == 1
    # Un-overridden fields still get robust defaults
    assert cfg2.agent.gemini_fast_profile == "on"
    assert cfg2.agent.adaptive_settle_enabled == "on"

    # Env overrides also win over preset defaults
    monkeypatch.setenv("SKYDIVE_GEMINI_HTTP_TRANSPORT", "openai_compat")
    monkeypatch.setenv("SKYDIVE_GEMINI_FAST_PROFILE", "off")
    cfg3 = load_config(toml_default)
    assert cfg3.llm.gemini_http_transport == "openai_compat"
    assert cfg3.agent.gemini_fast_profile == "off"


def test_server_config_hot_switch_applies_and_restores_gemini_http_preset(tmp_path: Path) -> None:
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.context.persistent_desktop_memory = False
    cfg.agent.device_target = "windows"
    cfg.llm.dialect = "deepseek"
    cfg.llm.base_url = "http://127.0.0.1:8000/v1"

    app = create_app(cfg)
    with TestClient(app) as client:
        # Initial non-Gemini state is untouched
        r0 = client.get("/v1/config").json()
        assert r0["llm"]["transport"] == "openai_compat"
        assert r0["agent"]["coord_space"] == "pixel"
        assert r0["agent"]["gemini_fast_profile"] == "off"
        assert r0["agent"]["gemini_batch_max_gui_actions"] == 1
        assert app.state.runtime.memory.system_prompt == build_system_prompt("windows", coord_space="pixel")

        # Switching to Gemini HTTP preset activates robust defaults + updates llm/executor/prompt
        r1 = client.post(
            "/v1/config",
            json={"dialect": "gemini", "url": DEFAULT_HTTP_URL, "model": "gemini-helium"},
        )
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["llm"]["transport"] == "native"
        assert b1["agent"]["coord_space"] == "normalized"
        assert b1["agent"]["gemini_fast_profile"] == "on"
        assert b1["agent"]["gemini_batch_max_gui_actions"] == 2
        assert b1["agent"]["adaptive_settle_enabled"] == "on"
        rt = app.state.runtime
        assert rt.cfg.llm.gemini_fast_hedge_delay_ms == 900
        assert rt.cfg.llm.gemini_wire_max_edge == 640
        assert rt.llm.coord_space == "normalized"
        assert rt.memory.system_prompt == build_gemini_fast_system_prompt(
            "windows", coord_space="normalized", allow_batching=True
        )

        # Switching back to deepseek cleanly restores pre-preset values & standard prompt
        r2 = client.post(
            "/v1/config",
            json={"dialect": "deepseek", "url": "http://127.0.0.1:8000/v1", "model": "your-vision-model"},
        )
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["llm"]["transport"] == "openai_compat"
        assert b2["agent"]["coord_space"] == "pixel"
        assert b2["agent"]["gemini_fast_profile"] == "off"
        assert b2["agent"]["gemini_batch_max_gui_actions"] == 1
        assert b2["agent"]["adaptive_settle_enabled"] == "off"
        assert rt.llm.coord_space == "pixel"
        assert rt.memory.system_prompt == build_system_prompt("windows", coord_space="pixel")

        # Explicit overrides in the same POST /v1/config request are respected
        r3 = client.post(
            "/v1/config",
            json={
                "dialect": "gemini",
                "url": DEFAULT_HTTP_URL,
                "model": "gemini-4-helium",
                "llm": {"fast_model": "gemini-3.6-flash"},
                "agent": {"coord_space": "pixel", "gemini_batch_max_gui_actions": 1},
            },
        )
        assert r3.status_code == 200
        b3 = r3.json()
        assert b3["llm"]["fast_model"] == "gemini-3.6-flash"
        assert b3["agent"]["coord_space"] == "pixel"
        assert b3["agent"]["gemini_batch_max_gui_actions"] == 1
        assert b3["llm"]["transport"] == "native"
        assert rt.llm.coord_space == "pixel"


def test_server_started_from_gemini_toml_restores_non_gemini_defaults_on_switch(tmp_path: Path) -> None:
    toml_path = tmp_path / "gemini.toml"
    toml_path.write_text(
        (
            f'[llm]\ndialect = "gemini"\nbase_url = "{DEFAULT_HTTP_URL}"\nmodel = "gemini-helium"\n'
            '[vad]\nbackend = "energy"\n'
            '[context]\npersistent_desktop_memory = false\n'
            f'runs_dir = "{(tmp_path / "runs").as_posix()}"\n'
        ),
        encoding="utf-8",
    )
    cfg = load_config(toml_path)
    assert cfg.agent.coord_space == "normalized"
    assert cfg.llm.gemini_http_transport == "native"

    app = create_app(cfg)
    with TestClient(app) as client:
        r = client.post(
            "/v1/config",
            json={"dialect": "deepseek", "url": "http://127.0.0.1:8000/v1", "model": "your-vision-model"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["llm"]["transport"] == "openai_compat"
        assert body["agent"]["coord_space"] == "pixel"
        assert body["agent"]["gemini_fast_profile"] == "off"
        assert body["agent"]["gemini_batch_max_gui_actions"] == 1
        assert body["agent"]["adaptive_settle_enabled"] == "off"
        assert body["agent"]["coord_space"] == "pixel"


def test_multi_session_created_under_gemini_restores_cleanly_and_updates_alt_executors(tmp_path: Path) -> None:
    class _StubExec:
        def __init__(self, coord_space: str = "pixel") -> None:
            self.coord_space = coord_space

    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.context.persistent_desktop_memory = False
    cfg.agent.device_target = "windows"
    cfg.llm.dialect = "deepseek"
    cfg.llm.base_url = "http://127.0.0.1:8000/v1"

    app = create_app(cfg)
    with TestClient(app) as client:
        # Switch to Gemini HTTP preset
        assert client.post("/v1/config", json={"dialect": "gemini", "url": DEFAULT_HTTP_URL}).status_code == 200
        # Create a new isolated session while Gemini HTTP is active
        assert client.get("/health", headers={"X-SkyDive-Session-Id": "sess-after-gemini"}).status_code == 200
        s1 = app.state.sessions.get("sess-after-gemini")
        alt_win = _StubExec("normalized")
        setattr(s1.executor, "_alt_executors", {"windows": alt_win})
        assert s1.cfg.agent.coord_space == "normalized"
        assert s1.cfg.llm.gemini_http_transport == "native"

        # Switch back to deepseek -> BOTH base runtime and sess-after-gemini must restore cleanly
        assert client.post(
            "/v1/config",
            json={"dialect": "deepseek", "url": "http://127.0.0.1:8000/v1", "model": "your-vision-model"},
        ).status_code == 200
        assert s1.cfg.agent.coord_space == "pixel"
        assert s1.cfg.agent.gemini_fast_profile == "off"
        assert s1.cfg.agent.adaptive_settle_enabled == "off"
        assert s1.cfg.agent.gemini_batch_max_gui_actions == 1
        assert s1.cfg.llm.gemini_http_transport == "openai_compat"
        assert s1.llm.coord_space == "pixel"
        assert alt_win.coord_space == "pixel"
        assert s1.memory.system_prompt == build_system_prompt("windows", coord_space="pixel")


def test_explicit_override_survives_subsequent_preset_request_and_shipped_config_toml(
    tmp_path: Path, monkeypatch: Any
) -> None:
    repo_toml = Path(__file__).resolve().parents[1] / "config.toml"
    monkeypatch.delenv("SKYDIVE_DS_DIALECT", raising=False)
    monkeypatch.delenv("SKYDIVE_GEMINI_HTTP_TRANSPORT", raising=False)
    cfg_default = load_config(repo_toml)
    assert cfg_default.agent.coord_space == "pixel"
    assert cfg_default.agent.async_frame_archive is False

    # Selecting dialect="gemini" on shipped config.toml activates normalized + native out of the box
    monkeypatch.setenv("SKYDIVE_DS_DIALECT", "gemini")
    cfg_gem = load_config(repo_toml)
    assert cfg_gem.agent.coord_space == "normalized"
    assert cfg_gem.llm.gemini_http_transport == "native"
    assert cfg_gem.agent.async_frame_archive is True

    # Explicit override from earlier request survives a later preset="gemini_http" call
    cfg_rt = AppConfig(vad=VADConfig(backend="energy"))
    cfg_rt.context.runs_dir = str(tmp_path / "runs")
    cfg_rt.context.persistent_desktop_memory = False
    cfg_rt.llm.dialect = "deepseek"
    app = create_app(cfg_rt)
    with TestClient(app) as client:
        r1 = client.post(
            "/v1/config",
            json={"dialect": "gemini", "agent": {"coord_space": "pixel"}},
        )
        assert r1.json()["agent"]["coord_space"] == "pixel"
        r2 = client.post("/v1/config", json={"dialect": "gemini", "preset": "gemini_http"})
        assert r2.json()["agent"]["coord_space"] == "pixel"
