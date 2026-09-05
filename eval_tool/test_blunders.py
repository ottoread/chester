"""Runs Chester on harvested blunder positions to verify if fixes solve them."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import chess

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from harness.sandbox import Agent, local


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run regression test on harvested blunder positions."
    )
    parser.add_argument(
        "--agent",
        type=Path,
        default=_REPO_ROOT / "versions" / "v2_4",
        help="Path to agent directory (default: versions/v2_4)",
    )
    parser.add_argument(
        "--epd",
        type=Path,
        default=Path(__file__).resolve().parent / "reports" / "blunders.epd",
        help="Path to blunders.epd suite",
    )
    parser.add_argument(
        "--budget-ms",
        type=int,
        default=2000,
        help="Search budget in ms per test position (default: 2000ms)",
    )

    args = parser.parse_args()
    epd_path = args.epd.resolve()
    agent_path = args.agent.resolve()

    if not epd_path.is_file():
        print(f"Error: EPD file not found at {epd_path}")
        print("Run `python -m eval_tool.run_eval` first to harvest blunder positions!")
        return 1

    lines = [ln.strip() for ln in epd_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        print(f"No test positions in {epd_path}")
        return 0

    print("=" * 70)
    print(" BLUNDER REGRESSION TEST SUITE")
    print("=" * 70)
    print(f"Agent:       {agent_path.name} ({agent_path})")
    print(f"Test Suite:  {epd_path} ({len(lines)} positions)")
    print(f"Budget:      {args.budget_ms} ms per position")
    print("=" * 70)

    agent = local(agent_path)
    agent.start(30.0)

    passed = 0
    failed = 0

    try:
        for idx, line in enumerate(lines, 1):
            # Parse FEN and bm
            parts = line.split(";")
            fen_part = parts[0].strip()
            # extract bm (best move)
            best_move = ""
            tag = f"Test #{idx}"
            for p in parts:
                p = p.strip()
                if p.startswith("bm "):
                    best_move = p[3:].strip()
                elif p.startswith('id "') and p.endswith('"'):
                    tag = p[4:-1]

            fen_tokens = fen_part.split()
            # If line has 'bm <move>' inside the fen part before semicolon
            if " bm " in fen_part:
                f_str, bm_str = fen_part.split(" bm ", 1)
                fen = f_str.strip()
                best_move = bm_str.strip()
            else:
                fen = " ".join(fen_tokens[:6])

            t0 = time.perf_counter()
            try:
                chosen_uci = agent.move(fen, args.budget_ms)
            except Exception as exc:
                print(f"[{idx}/{len(lines)}] {tag}: ERROR ({exc!r})")
                failed += 1
                continue

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            is_pass = chosen_uci == best_move

            if is_pass:
                passed += 1
                status_str = "PASS [OK]"
            else:
                failed += 1
                status_str = "FAIL [X ]"

            print(
                f"[{idx:2d}/{len(lines)}] {tag:<18} -> {status_str} (played: {chosen_uci:<5}, best: {best_move:<5}) in {elapsed_ms:.0f}ms"
            )

    finally:
        agent.stop()

    print("\n" + "=" * 70)
    total = passed + failed
    pass_rate = (passed / max(1, total)) * 100
    print(f"Results: {passed}/{total} Passed ({pass_rate:.1f}%)")
    print("=" * 70)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
