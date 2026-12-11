"""Tests for configuration loading."""

from pathlib import Path

from lob_research.config import load_settings


def test_load_default_settings() -> None:
    """Default settings.toml loads both benchmark and mid-cap symbols."""
    settings = load_settings(Path("config/settings.toml"))
    assert settings.market.exchange == "binance_spot"
    assert settings.market.symbols == ("BTCUSDT", "LINKUSDT")
    assert settings.stream.depth_update_speed == "100ms"
    assert settings.stream.snapshot_limit == 1000
