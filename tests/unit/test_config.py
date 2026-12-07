from pathlib import Path

from core.config import Settings


def test_settings_read_environment_variables(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("GLASSBOX_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GLASSBOX_EMBED_DAILY_BUDGET", "37")
    monkeypatch.setenv("GLASSBOX_LLM_BACKEND", "mock")
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")

    settings = Settings(_env_file=None)

    assert settings.data_dir == tmp_path
    assert settings.embed_daily_budget == 37
    assert settings.llm_backend == "mock"
    assert settings.github_token == "test-token"


def test_settings_defaults_to_mock_backend(monkeypatch) -> None:
    for variable in (
        "GLASSBOX_DATA_DIR",
        "GLASSBOX_EMBED_DAILY_BUDGET",
        "GLASSBOX_LLM_BACKEND",
        "GITHUB_TOKEN",
    ):
        monkeypatch.delenv(variable, raising=False)

    settings = Settings(_env_file=None)

    assert settings.data_dir == Path("./data")
    assert settings.embed_daily_budget == 100
    assert settings.llm_backend == "mock"
    assert settings.github_token is None
