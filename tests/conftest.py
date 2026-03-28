"""Shared test fixtures."""

import pytest


@pytest.fixture()
def tmp_memory(tmp_path, monkeypatch):
    """Redirect all memory paths to a temp directory."""
    import dai.config as cfg

    monkeypatch.setattr(cfg, "MEMORY_ROOT", tmp_path)
    monkeypatch.setattr(cfg, "DAILY_DIR", tmp_path / "daily")
    monkeypatch.setattr(cfg, "WEEKLY_DIR", tmp_path / "weekly")
    monkeypatch.setattr(cfg, "MONTHLY_DIR", tmp_path / "monthly")
    monkeypatch.setattr(cfg, "IDENTITY_FILE", tmp_path / "identity.md")
    monkeypatch.setattr(cfg, "TRAINING_DIR", tmp_path / "training")
    monkeypatch.setattr(cfg, "CURATED_DIR", tmp_path / "training" / "curated")
    monkeypatch.setattr(cfg, "REPLAY_BUFFER_FILE", tmp_path / "training" / "replay_buffer.jsonl")
    monkeypatch.setattr(cfg, "ADAPTERS_DIR", tmp_path / "adapters")
    monkeypatch.setattr(cfg, "ADAPTERS_BACKUP_DIR", tmp_path / "adapters_backup")
    monkeypatch.setattr(cfg, "SLEEP_LOGS_DIR", tmp_path / "sleep_logs")
    monkeypatch.setattr(cfg, "SLEEP_SCORES_FILE", tmp_path / "sleep_scores.jsonl")
    monkeypatch.setattr(cfg, "MODEL_DIR", tmp_path / "model")

    return tmp_path
