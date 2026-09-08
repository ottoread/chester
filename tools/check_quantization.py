"""Compare shipped NNUE arithmetic to the trainer's quantization order.

This reconstructs inference from the exported integer weights. It does not replace
comparison with the original training checkpoint or establish chess strength.
"""

from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import chess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def reference(n: Any, a: Any) -> int:
    side = int(a.POS[0, a.core.P_SIDE])
    # Occupancy is a signed bitboard, so Python's int.bit_count needs masking.
    bucket = (((int(a.POS[0, a.core.P_OCC]) & ((1 << 64) - 1)).bit_count()) - 1) // 4
    acc = np.clip(a.ACC[0].astype(np.int64), 0, 255)
    pooled = acc[:, :128] * acc[:, 128:] // 512
    x0 = np.concatenate((pooled[side], pooled[1 - side]))
    s1 = n.L1_WEIGHTS[bucket].astype(np.int64) @ x0 + n.L1_BIASES[bucket]
    # Trainer squares the unrounded preactivation, then quantizes the result.
    x1 = np.concatenate((np.minimum(s1 * s1 // (128**3), 127), np.clip(s1 // 128, 0, 127)))
    s2 = n.L2_WEIGHTS[bucket].astype(np.int64) @ x1 + n.L2_BIASES[bucket]
    x2 = np.concatenate((np.minimum(s2 * s2 // (64 * 64 * 128), 127), np.clip(s2 // 64, 0, 127)))
    dense = int(
        n.OUT_WEIGHTS[bucket].astype(np.int64) @ np.concatenate((x1, x2))
        + n.OUT_BIASES[bucket]
        + s1[30]
        - s1[31]
    )
    psqt = [0, 0]
    for pov in (0, 1):
        king = int(a.core.lsb(a.POS[0, 6 * pov + 5]))
        for square in range(64):
            piece = int(a.MB[0, square])
            if piece != 12:
                index = n.feature_index(pov, king, piece, square)
                psqt[pov] += int(n.PSQT_WEIGHTS[index, bucket])
    # Retain the engine's score scaling to isolate activation-order differences.
    return ((dense * 600 // 16384 + (psqt[side] - psqt[1 - side]) // 32) * 461) >> 10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=ROOT / "versions/v4_3")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/v4_review/quantization.json")
    args = parser.parse_args()
    sys.path.insert(0, str(args.engine.resolve()))
    a = importlib.import_module("agent")
    n = importlib.import_module("nnue")
    rng = random.Random(765)
    board = chess.Board()
    rows: list[dict[str, Any]] = []
    for i in range(1500):
        if i % 150 == 0 or board.is_game_over():
            board = chess.Board()
        a.core.set_fen(a.POS, a.MB, board.fen(), a.ACC)
        actual = int(n.evaluate_nnue(a.POS, a.MB, 0, a.ACC))
        expected = reference(n, a)
        rows.append(
            {
                "fen": board.fen(),
                "engine": actual,
                "trainer_order": expected,
                "difference": actual - expected,
            }
        )
        board.push(rng.choice(list(board.legal_moves)))
    differences = np.array([row["difference"] for row in rows])
    summary = {
        "positions": len(rows),
        "mean_signed_cp": float(np.mean(differences)),
        "mean_absolute_cp": float(np.mean(np.abs(differences))),
        "max_absolute_cp": int(np.max(np.abs(differences))),
    }
    args.output.write_text(
        json.dumps(
            {
                "summary": summary,
                "largest_differences": sorted(
                    rows, key=lambda row: abs(int(row["difference"])), reverse=True
                )[:20],
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
