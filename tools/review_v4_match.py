"""Paired opening matches with identical model data and no pondering.

Uses the unchanged harness. Its obsolete cap adjudication is reported separately
and counted as a draw under the current contract. Raw PGNs/logs remain in JSON.
"""

from __future__ import annotations

import argparse
import hashlib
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


def manifest(path: Path) -> dict[str, str]:
    return {
        str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(path.rglob("*"))
        if p.is_file() and p.suffix in (".py", ".npz", ".rtbw", ".rtbz")
    }


def play(job: dict[str, Any]) -> dict[str, Any]:
    os.environ["CHESSATHON_INCREMENT_MS"] = str(job["increment_ms"])
    a_white = job["game"] % 2 == 0
    paths = [job["candidate"], job["baseline"]]
    if not a_white:
        paths.reverse()
    white, black = local(Path(paths[0])), local(Path(paths[1]))
    started = time.perf_counter()
    outcome = play_match(
        white, black, job["base_ms"], job["increment_ms"], ply_cap=600, start_fen=job["fen"]
    )
    result = "draw" if outcome.termination == "adjudication" else outcome.result
    score = (
        None
        if result == "void"
        else (0.5 if result == "draw" else float((result == "white") == a_white))
    )
    return {
        "game": job["game"] + 1,
        "candidate_white": a_white,
        "score": score,
        "result": result,
        "termination": outcome.termination,
        "failed": outcome.termination in FAILED_TERMINATIONS,
        "seconds": time.perf_counter() - started,
        "pgn": outcome.pgn,
        "white_log": white.stderr_tail,
        "black_log": black.stderr_tail,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=ROOT / "versions/v4_4_review")
    parser.add_argument("--baseline", type=Path, default=ROOT / "versions/v4_3")
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--base-ms", type=int, default=20000)
    parser.add_argument("--increment-ms", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert args.games > 0 and args.games % 2 == 0
    candidate_hashes, baseline_hashes = manifest(args.candidate), manifest(args.baseline)
    if (args.baseline / "weights.npz").is_file():
        assert {k: v for k, v in candidate_hashes.items() if not k.endswith(".py")} == {
            k: v for k, v in baseline_hashes.items() if not k.endswith(".py")
        }, "Both sides must use identical weights and tablebases"
    # Different wrapper directories allow unrelated smoke tests to run concurrently.
    wrapper = ROOT / "versions" / f"exp_review_baseline_{args.baseline.name}"
    wrapper.mkdir(exist_ok=True)
    (wrapper / "agent.py").write_text(
        """import importlib.util
import sys
from pathlib import Path
root = Path(BASELINE)
sys.path.insert(0, str(root))
spec = importlib.util.spec_from_file_location("baseline_agent", root / "agent.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.start_pondering = lambda: None
get_move = module.get_move
""".replace("BASELINE", repr(str(args.baseline.resolve())))
    )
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
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(play, job) for job in jobs]):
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
                        "candidate_hashes": candidate_hashes,
                        "baseline_hashes": baseline_hashes,
                        "base_ms": args.base_ms,
                        "increment_ms": args.increment_ms,
                        "games": completed,
                    },
                    indent=2,
                )
                + "\n"
            )
    scores = [row["score"] for row in completed if row["score"] is not None]
    print(
        f"Candidate: +{scores.count(1.0)} ={scores.count(0.5)} -{scores.count(0.0)}; "
        f"failures={sum(row['failed'] for row in completed)}",
        flush=True,
    )
    assert manifest(args.candidate) == candidate_hashes, "Candidate changed during the match"
    assert not any(row["failed"] for row in completed), "Engine failure in match"


if __name__ == "__main__":
    main()
