from __future__ import annotations

from pathlib import Path

import pytest

from dalil.cli import main
from dalil.config import Settings


def test_settings_read_environment_and_hide_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("DALIL_DATA_DIR", "/tmp/dalil-data")
    settings = Settings(_env_file=None)
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == "test-key-not-real"
    assert "test-key-not-real" not in repr(settings)
    assert settings.data_dir == Path("/tmp/dalil-data")


def test_empty_values_count_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = Settings(_env_file=None)
    assert settings.hf_token is None
    assert settings.gemini_api_key is None


def test_cli_prints_every_level(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["normalise", "بالمستشفى"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["raw      بالمستشفى", "ortho    بالمستشفي", "clitics  مستشفي"]
