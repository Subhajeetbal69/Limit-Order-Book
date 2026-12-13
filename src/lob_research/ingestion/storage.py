"""Zstd-compressed JSONL raw market-tape writer and streaming reader."""

import io
import json
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self

import zstandard as zstd

RecordType = Literal["ws_depth", "ws_trade", "rest_snapshot", "sync_marker"]


@dataclass(frozen=True, slots=True)
class RawTapeRecord:
    """One raw envelope stored on disk for deterministic replay."""

    record_type: RecordType
    symbol: str
    received_at_ns: int
    payload: dict[str, Any]

    def to_json_line(self) -> str:
        return json.dumps(
            {
                "record_type": self.record_type,
                "symbol": self.symbol,
                "received_at_ns": self.received_at_ns,
                "payload": self.payload,
            },
            separators=(",", ":"),
        )

    @classmethod
    def from_json_line(cls, line: str) -> "RawTapeRecord":
        obj = json.loads(line)
        return cls(
            record_type=obj["record_type"],
            symbol=str(obj["symbol"]).upper(),
            received_at_ns=int(obj["received_at_ns"]),
            payload=obj["payload"],
        )


def hour_partition_name(received_at_ns: int) -> str:
    """Return UTC hourly partition filename stem (YYYYMMDD_HH)."""
    dt = datetime.fromtimestamp(received_at_ns / 1_000_000_000, tz=UTC)
    return dt.strftime("%Y%m%d_%H")


class TapeWriter:
    """Streams RawTapeRecord lines to hourly Zstd-compressed JSONL files per symbol."""

    def __init__(self, base_dir: Path | str, *, compression_level: int = 3) -> None:
        self.base_dir = Path(base_dir)
        self.compression_level = compression_level
        self._handles: dict[str, tuple[str, Any, zstd.ZstdCompressionWriter, io.TextIOWrapper]] = {}

    def write(self, record: RawTapeRecord) -> None:
        """Append one record to the symbol's current hourly `.jsonl.zst` partition."""
        symbol = record.symbol.upper()
        partition = hour_partition_name(record.received_at_ns)
        current = self._handles.get(symbol)

        if current is not None and current[0] != partition:
            self._close_symbol(symbol)
            current = None

        if current is None:
            current = self._open_partition(symbol, partition)
            self._handles[symbol] = current

        text_writer = current[3]
        text_writer.write(record.to_json_line())
        text_writer.write("\n")

    def flush(self) -> None:
        """Flush buffered text and compressor frames to disk."""
        for _, raw_fh, z_writer, text_writer in self._handles.values():
            text_writer.flush()
            z_writer.flush(zstd.FLUSH_FRAME)
            raw_fh.flush()

    def close(self) -> None:
        """Flush and cleanly close all open Zstd streams."""
        for symbol in list(self._handles.keys()):
            self._close_symbol(symbol)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _open_partition(
        self, symbol: str, partition: str
    ) -> tuple[str, Any, zstd.ZstdCompressionWriter, io.TextIOWrapper]:
        symbol_dir = self.base_dir / symbol
        symbol_dir.mkdir(parents=True, exist_ok=True)
        path = symbol_dir / f"{partition}.jsonl.zst"
        # Append mode creates a valid concatenated Zstd stream when resuming within the same hour.
        raw_fh = path.open("ab")
        cctx = zstd.ZstdCompressor(level=self.compression_level)
        z_writer = cctx.stream_writer(raw_fh, closefd=False)
        text_writer = io.TextIOWrapper(z_writer, encoding="utf-8", write_through=False)
        return (partition, raw_fh, z_writer, text_writer)

    def _close_symbol(self, symbol: str) -> None:
        entry = self._handles.pop(symbol, None)
        if entry is None:
            return
        _, raw_fh, z_writer, text_writer = entry
        try:
            text_writer.flush()
            text_writer.detach()
            z_writer.close()
        finally:
            raw_fh.close()


class TapeReader:
    """Streams RawTapeRecord entries from one or more `.jsonl.zst` files."""

    def __init__(self, paths: list[Path] | tuple[Path, ...]) -> None:
        self.paths = tuple(sorted(Path(p) for p in paths))

    @classmethod
    def for_symbol(cls, base_dir: Path | str, symbol: str) -> "TapeReader":
        """Discover all `.jsonl.zst` tape files for a symbol sorted chronologically."""
        symbol_dir = Path(base_dir) / symbol.upper()
        if not symbol_dir.exists():
            return cls([])
        return cls(sorted(symbol_dir.glob("*.jsonl.zst")))

    def iter_records(self) -> Iterator[RawTapeRecord]:
        """Yield records across all configured tape files in order."""
        dctx = zstd.ZstdDecompressor()
        for path in self.paths:
            with path.open("rb") as raw_fh, dctx.stream_reader(raw_fh) as z_reader:
                text_reader = io.TextIOWrapper(z_reader, encoding="utf-8")
                for line in text_reader:
                    stripped = line.strip()
                    if stripped:
                        yield RawTapeRecord.from_json_line(stripped)
