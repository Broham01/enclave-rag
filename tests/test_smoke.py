"""Starter smoke tests verifying package wiring and air-gap-safe defaults."""

from enclave_rag import __version__
from enclave_rag.config import Settings


def test_package_version_is_defined() -> None:
    assert __version__ == "0.1.0"


def test_settings_default_to_air_gapped_local_provider(monkeypatch) -> None:
    monkeypatch.delenv("PROVIDER", raising=False)
    settings = Settings.from_env()
    assert settings.provider == "local"
    assert settings.min_retrieval_score > 0


def test_settings_respects_environment_override(monkeypatch) -> None:
    monkeypatch.setenv("PROVIDER", "cloud")
    monkeypatch.setenv("MIN_RETRIEVAL_SCORE", "0.5")
    settings = Settings.from_env()
    assert settings.provider == "cloud"
    assert settings.min_retrieval_score == 0.5
