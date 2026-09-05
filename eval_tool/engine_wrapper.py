"""Wrappers for Chester agent and calibrated Stockfish engines."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import chess
import chess.engine

from harness.sandbox import Agent, local

_HERE = Path(__file__).resolve().parent


def find_stockfish(custom_path: str | None = None) -> Path:
    """Find the Stockfish executable on the machine or in the eval_tool folder."""
    if custom_path:
        p = Path(custom_path).resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"Stockfish binary not found at: {custom_path}")

    # Check local eval_tool/stockfish directory
    stockfish_dir = _HERE / "stockfish"
    if stockfish_dir.is_dir():
        for f in stockfish_dir.iterdir():
            if not f.is_file() or f.name.startswith("."):
                continue
            name_lower = f.name.lower()
            if "stockfish" in name_lower:
                if os.name == "nt":
                    if f.suffix.lower() == ".exe":
                        return f.resolve()
                elif os.access(f, os.X_OK) or f.suffix == "":
                    return f.resolve()

    # Check system PATH
    system_sf = shutil.which("stockfish") or shutil.which("stockfish.exe")
    if system_sf:
        return Path(system_sf).resolve()

    raise FileNotFoundError(
        "Stockfish binary not found!\n"
        "Please download Stockfish from https://stockfishchess.org/download/ and either:\n"
        "  1. Place stockfish.exe inside: eval_tool/stockfish/\n"
        "  2. Add it to your system PATH\n"
        "  3. Pass --stockfish <path-to-executable>"
    )


class StockfishPlayer:
    """Stockfish opponent calibrated to a specific Elo rating."""

    def __init__(self, executable: Path, elo: int, threads: int = 1) -> None:
        self.executable = executable
        self.elo = elo
        self.threads = threads
        self.engine: chess.engine.SimpleEngine | None = None

    def start(self) -> None:
        self.engine = chess.engine.SimpleEngine.popen_uci(str(self.executable))
        self.engine.configure(
            {
                "Threads": self.threads,
                "UCI_LimitStrength": True,
                "UCI_Elo": self.elo,
            }
        )

    def move(self, board: chess.Board, time_left_ms: int, inc_ms: int = 0) -> str:
        if self.engine is None:
            raise RuntimeError("Stockfish not started")
        # Allocate move time based on clock
        limit = chess.engine.Limit(
            white_clock=time_left_ms / 1000.0 if board.turn == chess.WHITE else None,
            black_clock=time_left_ms / 1000.0 if board.turn == chess.BLACK else None,
            white_inc=inc_ms / 1000.0 if board.turn == chess.WHITE else None,
            black_inc=inc_ms / 1000.0 if board.turn == chess.BLACK else None,
        )
        res = self.engine.play(board, limit)
        if res.move is None:
            raise RuntimeError("Stockfish returned no move")
        return res.move.uci()

    def stop(self) -> None:
        if self.engine is not None:
            try:
                self.engine.quit()
            except Exception:
                pass
            self.engine = None
