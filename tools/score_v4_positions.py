"""Use the local analysis engine to compare diagnostic moves; never shipped."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import chess
import chess.engine

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=1_000_000)
    args = parser.parse_args()
    report_dir = ROOT / "docs/v4_review"
    baseline = json.loads((report_dir / "baseline_3s.json").read_text())["result"]
    candidate = json.loads((report_dir / "candidate_3s.json").read_text())["result"]
    result = []
    with chess.engine.SimpleEngine.popen_uci(
        str(ROOT / "eval_tool/stockfish/stockfish.exe")
    ) as engine:
        engine.configure({"Threads": 1, "Hash": 128})
        for old, new in zip(baseline, candidate, strict=True):
            assert old["fen"] == new["fen"]
            board = chess.Board(old["fen"])
            moves = sorted({old["played"], old["reference"], old["selected"], new["selected"]})
            infos = engine.analyse(
                board,
                chess.engine.Limit(nodes=args.nodes),
                multipv=len(moves),
                root_moves=[chess.Move.from_uci(move) for move in moves],
                game=object(),
            )
            scores = {
                info["pv"][0].uci(): {
                    "cp": info["score"].pov(board.turn).score(mate_score=30000),
                    "depth": info["depth"],
                    "pv": [move.uci() for move in info["pv"][:8]],
                }
                for info in infos
            }
            row = {
                "round": old["round"],
                "move": old["move"],
                "fen": old["fen"],
                "played": old["played"],
                "reference": old["reference"],
                "baseline": old["selected"],
                "candidate": new["selected"],
                "scores": scores,
            }
            result.append(row)
            print(json.dumps(row), flush=True)
        (report_dir / "reference_analysis.json").write_text(
            json.dumps(
                {
                    "engine": engine.id,
                    "nodes_per_position": args.nodes,
                    "positions": result,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
