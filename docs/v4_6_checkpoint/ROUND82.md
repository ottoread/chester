# Round 82 diagnosis and next priorities

Follow-up: at the user's request, pondering was subsequently removed from local v4_6 and its experimental square-first copy. References below to the original pondering implementation describe the audited match-era code. The rounding correction is still isolated; no new build has been uploaded.

Reviewed 2026-09-09. User believes unchanged v4_6 was deployed, but exact build identity is not verified. Input PGN and match log are in the user's Downloads directory, named `lichess_pgn_2026.09.09_JBG_fam_vs_Lightning_Tree.bJcRBW0m.pgn` and `aichessathon-round-82-lightning-tree.log`.

## Findings

The annotated game remains approximately level through move 75. At 76.Kc3 the annotated evaluation drops from -0.03 to -1.57; Kd4 is the suggested defence. The move takes 1.3 seconds, with 9.1 seconds available before it and 8.2 afterwards (including increment).

After 88...Kxh5 there are five pieces: White king and a5 pawn; Black king, bishop, a6 pawn. Lichess's public tablebase reports a draw before moves 89, 99 and 100. Before 100.Kf6, Kf5 is the ONLY drawing move; Kf6 and Kd6 lose. Kf6 takes 0.6 seconds, with approximately 4.5 seconds available before it. Before 101 and 103 the tablebase already reports a loss with every legal move losing. The PGN's later centipawn fluctuations and blunder labels do not indicate genuine recovery to a draw.

The local v4_6 root tablebase function explicitly refuses positions with more than four pieces (agent.py:268). It therefore cannot use five-piece tables even if they are supplied without changing this guard. Specific material tables and their capture/promotion dependencies must be available; simply changing the guard is insufficient. Selective five-piece coverage is a concrete potential improvement for this failure, subject to archive size and full probing validation. Do not deploy incomplete tables with unsafe partial-move selection.

The log's final 11.1 seconds are misleading as evidence of unused time: the clock was down to 4.1 seconds around move 108, then refilled through almost-instant moves after the four-piece ending was reached. Logged `score 0` on those moves is initialized logging state when tablebase selection bypasses search, not proof the engine evaluated the ending as drawn.

Clock allocation is still a concern: roughly 99 seconds of net clock were gone by move 53, while the position remained level. The current code only enables its instability budget multipliers when time_left_ms > 30000; those extensions are disabled during the decisive endgame. This is a tuning hypothesis, not proof that extra time would have saved the game.

The output drops 15,844 middle bytes, so depth-by-depth search information for move 76 is unavailable. Prefer compact one-line-per-move logging with completed depth, nodes, score and budgets. Current repeated depth messages exceed the platform log retention.

## Controlled spot checks

`round82_baseline.json` and `round82_square_first.json` record fresh-cache searches with full PGN position history, no pondering, cleared heuristic state, fixed time budgets, and no adaptive extensions. They use this computer, not the competition core. They do not reproduce accumulated live TT/history/ponder state. These are diagnostic spot checks, not match-strength measurements.

| Position | Budget | Original v4_6 | Square-first copy |
|---|---:|---|---|
| Before 76.Kc3 | 1.3 s | Kd4 | Kd4 |
| Before 76.Kc3 | 5.0 s | Kc3 | Kd4 |
| Before 100.Kf6 | 0.6 s | Kf5 | Kf5 |
| Before 100.Kf6 | 5.0 s | Kf5 | Kf5 |

More time is not uniformly better in these selective searches. The parity correction warrants an isolated match trial; it is not a demonstrated Elo gain. The failure at move 100 is not reproduced from a fresh cache.

## Checkpoint audit completion

- All 51 exported tensors exactly match this checkpoint using the local trainer's export/quantizer.
- Original and experimental evaluator each pass 7,303 integer-reference positions and 7,297 incremental-child comparisons.
- In 2,941 actual positions from the supplied earlier 20-game match, original error vs trainer quantization-aware output averages 1.769 cp, maximum 22.928 cp. Square-first copy averages 0.944 cp, maximum 1.777 cp.
- Pure float checkpoint error is a separate comparison: match mean absolute error changes 4.552 to 4.482 cp. Do not confuse the larger reduction in quantization-aware discrepancy with a comparable improvement in chess strength.
- Reusable audit script passes Ruff and mypy. Experimental nnue.py inherits three existing long-line Ruff failures in its signature declaration; the two arithmetic changes introduce none. User-modified evaluation reports also have pre-existing diff whitespace warnings; they were not changed here.
- `square_first.patch` contains the two arithmetic corrections. Original v4_6 source and weights remain untouched. Experimental copy is `versions/exp_v4_6_square_first`; it has no tablebases copied and must NOT be match-tested against a tablebase-equipped baseline without supplying identical tables.

## Recommended order

1. Finish an isolated paired match trial of the small parity correction with identical tablebases and pondering disabled. Keep original and candidate separate until strength is established.
2. Investigate and validate selective five-piece tablebase coverage, specifically the bishop-and-pawn vs pawn class from this loss, with required dependencies and size checks. Do not use online probes at runtime.
3. Tune clock conservation and instability allocation in a separate candidate, using compact logs and longer-game coverage. Avoid assuming a higher fixed budget or low score alone means more useful thinking time.
4. Audit several more losses before attributing the entire ranking decline to this mechanism. Current evidence diagnoses one game, not the whole streak.

Current competition contract was fetched on 2026-09-09: processes are suspended on opponent turns; no opponent clock is provided to get_move; tablebases allowed as shipped data within 50 MB. Local v4_6 still starts a ponder thread; local battles must disable it to avoid misleading platform comparisons. Harness was not edited.

Sources: https://aichessathon.com/docs/agent-contract.md ; https://aichessathon.com/docs/rules.md ; https://python-chess.readthedocs.io/en/latest/syzygy.html . Five-piece results fetched from https://tablebase.lichess.ovh/standard with exact PGN FENs; child move categories are from the opponent's perspective.
