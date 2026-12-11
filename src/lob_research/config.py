"""Configuration loader for the LOB research pipeline."""

from dataclasses import dataclass
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class MarketConfig:
    """Exchange endpoints and target trading pairs."""

    exchange: str
    rest_base_url: str
    ws_base_url: str
    symbols: tuple[str, ...]


@dataclass(frozen=True)
class StreamConfig:
    """Order book WebSocket and snapshot settings."""

    depth_update_speed: str
    snapshot_limit: int


@dataclass(frozen=True)
class StorageConfig:
    """Filesystem locations for raw and processed market data."""

    raw_dir: Path
    processed_dir: Path


@dataclass(frozen=True)
class Settings:
    """Top-level project configuration."""

    market: MarketConfig
    stream: StreamConfig
    storage: StorageConfig


def load_settings(path: Path | str = "config/settings.toml") -> Settings:
    """Load settings from a TOML file."""
    config_path = Path(path)
    with config_path.open("rb") as f:
        raw = tomllib.load(f)

    market = raw["market"]
    stream = raw["stream"]
    storage = raw["storage"]

    return Settings(
        market=MarketConfig(
            exchange=market["exchange"],
            rest_base_url=market["rest_base_url"],
            ws_base_url=market["ws_base_url"],
            symbols=tuple(s.upper() for s in market["symbols"]),
        ),
        stream=StreamConfig(
            depth_update_speed=stream["depth_update_speed"],
            snapshot_limit=int(stream["snapshot_limit"]),
        ),
        storage=StorageConfig(
            raw_dir=Path(storage["raw_dir"]),
            processed_dir=Path(storage["processed_dir"]),
        ),
    )
