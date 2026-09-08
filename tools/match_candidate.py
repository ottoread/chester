"""Paired opening matches through the untouched platform harness.

Both sides disable pondering: the current platform suspends agents between turns.
The archived baseline is loaded through a small temporary Python wrapper so its
source is unchanged. Games reaching the harness's material-adjudication cap are
reported separately and count as draws under the current published rules.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness.referee import FAILED_TERMINATIONS, play_match  # noqa: E402
from harness.sandbox import local  # noqa: E402
from tools.openings import opening_fens  # noqa: E402


def play(job: dict[str, Any]) -> dict[str, Any]:
    os.environ["CHESSATHON_INCREMENT_MS"] = str(job["increment_ms"])
    a_white = job["game"] % 2 == 0
    paths = (job["candidate"], job["baseline"]) if a_white else (job["baseline"], job["candidate"])
    white, black = local(Path(paths[0])), local(Path(paths[1]))
    started = time.perf_counter()
    outcome = play_match(
        white, black, job["base_ms"], job["increment_ms"], ply_cap=600, start_fen=job["fen"]
    )
    result = outcome.result
    if outcome.termination == "adjudication":
        result = "draw"
    score = 0.5 if result in ("draw", "void") else float((result == "white") == a_white)
    return {
        "game": job["game"] + 1,
        "candidate_white": a_white,
        "score": score,
        "result": result,
        "termination": outcome.termination,
        "failed": outcome.termination in FAILED_TERMINATIONS,
        "seconds": round(time.perf_counter() - started, 2),
        "pgn": outcome.pgn,
        "white_log": white.stderr_tail,
        "black_log": black.stderr_tail,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=ROOT / "versions/v4_4")
    parser.add_argument("--baseline", type=Path, default=ROOT / "versions/v4_3")
    parser.add_argument("--games", type=int, default=12)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--base-ms", type=int, default=20000)
    parser.add_argument("--increment-ms", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert args.games > 0 and args.games % 2 == 0, "Use complete opening pairs"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wrapper = ROOT / "versions/exp_v4_review_baseline"
    wrapper.mkdir(exist_ok=True)
    wrapper_source = """import importlib.util
import sys
from pathlib import Path
root = Path(BASELINE_PATH)
sys.path.insert(0, str(root))
spec = importlib.util.spec_from_file_location("baseline_agent", root / "agent.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.start_pondering = lambda: None
get_move = module.get_move
""".replace("BASELINE_PATH", repr(str(args.baseline.resolve())))
    (wrapper / "agent.py").write_text(wrapper_source)
    fens = opening_fens()
    jobs = [
        {
            "game": i,
            "fen": fens[i // 2 % len(fens)],
            "candidate": str(args.candidate.resolve()),
            "baseline": str(wrapper),
            "base_ms": args.base_ms,
            "increment_ms": args.increment_ms,
        }
        for i in range(args.games)
    ]
    completed = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(play, job) for job in jobs]
        for future in as_completed(futures):
            row = future.result()
            completed.append(row)
            print(
                json.dumps(
                    {k: v for k, v in row.items() if k not in ("pgn", "white_log", "black_log")}
                ),
                flush=True,
            )
            args.output.write_text(
                json.dumps(
                    {
                        "candidate": str(args.candidate),
                        "baseline": str(args.baseline),
                        "base_ms": args.base_ms,
                        "increment_ms": args.increment_ms,
                        "games": completed,
                    },
                    indent=2,
                )
                + "\n"
            )
    scores = [row["score"] for row in completed]
    print(
        f"Candidate: +{scores.count(1.0)} ={scores.count(0.5)} -{scores.count(0.0)}; "
        f"{sum(scores) / len(scores):.1%}; failures={sum(r['failed'] for r in completed)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
