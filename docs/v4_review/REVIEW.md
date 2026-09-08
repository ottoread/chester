**Version 4.3 review — 8 September 2026**

There are reproducible search bugs worth fixing. There is not yet evidence of a
large playing-strength improvement. The candidate is `versions/v4_4_review`, with
exactly the original trained weights and the same 70 tablebase files as v4.3.
The original v4.3, root submission and other engine experiments are preserved.

Final validation: **+1 =3 -0** against v4.3 over four paired games at 20s + 0.2s,
with identical weights/tablebases and no pondering on either side. The candidate
also won both 5s + 0.5s reliability games against the random baseline with no
engine failures. Ruff and strict mypy passed. All seven targeted bug probes passed
(the original fails all seven), along with three known perft totals, 5,930 legal
child/accumulator comparisons, 94 delayed/null-move accumulator checks and a
tablebase win-preservation check. Neural-score fingerprints match the original.
The candidate's fresh import took 24.8 seconds in the final correctness run.

`versions/v4_4_review/submission.zip` contains 76 files, **11,257,040 bytes unzipped**.
Its CRCs, root agent.py, weights and all 70 tablebase members were checked. It was
not uploaded. Four games remain far too few to recommend replacing the live build
on playing-strength grounds.

**What the supplied losses show**

Round 65 turned sharply against JBG after 25…Bd4. Both v4.3 and the candidate find
the annotated defense 25…b3 in fresh three-second searches. Actual per-move clock,
completed depth and retained search state are therefore important missing evidence:
the PGN alone cannot explain the difference between the live move and this replay.

Round 67 was a gradual deterioration. The three-second probes still missed the
annotated defensive moves 34.gxh5, 39.Bxf4 and 42.Qf2. An eight-second candidate
probe still missed moves 34 and 42. Extra time alone did not solve those decisions.
Local Stockfish analysis broadly confirmed the key defensive weaknesses. Its
node-limited analysis disagreed with the annotation about the ordering of moves
after 26.Bb3, so the references are diagnostics, not unique-solution assertions.

The eight exact positions are preserved in `positions.json`. This small set should
remain diagnostic: repeatedly tuning against two known games would overfit it.

**Confirmed issues addressed in the candidate**

| Issue | Consequence | Change |
|---|---|---|
| Root aspiration fail-low cached as exact | An upper bound can cause unjustified later cutoffs | Classify the bound against the original alpha |
| Search score written into the static-evaluation slot | A search estimate gets reused as a fresh NNUE evaluation in pruning | Store raw NNUE and search estimates separately |
| Quiescence misses stalemate | A terminal draw can be scored as a large loss | Detect legal-move existence before stand-pat, and before relevant early search cutoffs |
| Dead material scores nonzero | A drawn material trade can appear advantageous | Explicit insufficient-material detection |
| Fifty-move draw checked before mate | Mate on the boundary can be scored as a draw | Checkmate takes precedence |
| Null move advances the draw clock | An artificial pass can cause a fictitious draw | Reset the reversible-move count across null moves |
| Excluding the only legal move looks terminal | A singular-extension probe can return a false mate/draw | Return the exclusion-search bound |
| Draw contempt depends on a changing root score | Transpositions can carry inconsistent draw values | Use a consistent zero draw score |
| Quiescence drops quiet underpromotions | A queen promotion may stalemate while a rook promotion wins | Search every promotion type |
| Missing/corrupt weights produce random weights | A broken package can silently play with nonsense evaluation | Raise into the existing fallback path without generating weights |
| Background pondering between moves | Current platform suspends the process during the opponent's turn | Remove the background search and its stop/join overhead |

Performance work defers neural updates until evaluation is necessary, combines
accumulator copy/add/subtract operations, caches PSQT sums for all eight buckets,
and uses explicit 32-bit dense reductions. Sampled neural outputs are unchanged.
The timed pilot was approximately similar in NPS to v4.3; no speedup is claimed.
The existing v6 already contained the root-bound correction and a PSQT cache;
its files were left unchanged.

**What the training document establishes—and what needs checking**

The supplied account reports training the team's own 256/32/32 network on about
600 million positions, with training loss plateauing at epochs 30–36. The dataset
files are publicly listed at
[xushawn/test80-bt4-relabel](https://huggingface.co/datasets/xushawn/test80-bt4-relabel/tree/main).
The document is the source for the team's training history; the original checkpoint
and exact training revision are on another computer. Checkpoint-to-export parity
has therefore not been rerun here. The trainer in this repository produces an
older, different 768→128→1 architecture.

Several descriptions in the document differ from the running code and the local
trainer source referenced by the old test suite:

- Export merges the two king feature planes; it does not omit the friendly king.
  Both kings contribute to the engine's accumulator.
- Kings on files A–D are mirrored into E–H, opposite to the direction in the log.
- Dense output and PSQT are scaled separately before addition. The document's
  combined output equation mixes their units.
- v4.3 additionally applies a `461 / 1024` score scale. The old float parity numbers
  cannot automatically be treated as parity evidence for this later engine.
- The six displayed parity examples do not establish coverage of all eight
  material buckets. Validation should report coverage explicitly.
- The reported 0.20-second warm-up omits eager compilation during imports. Fresh
  imports in the initial local tests took about 22–24 seconds in total.

Reconstructing the trainer's activation-rounding order from the exported weights
gave a mean absolute difference of **1.818 cp**, maximum **10 cp**, over 1,500
random-play positions, retaining v4.3's score scale. That is evidence against a
large arithmetic mismatch on this sample. It does not prove complete checkpoint
parity or exclude rarer export problems. No rounding-order change was adopted.

**Experiments and practical interpretation**

- The initial 12-game pilot at 20s + 0.2s finished **+3 =5 -4**, with no engine
  failures. Its candidate lacked the baseline's tablebases, so this is not a clean
  strength comparison. The raw pilot report was removed during an external
  workspace change; this summary is retained from the completed tool output.
- A broader reduction in pruning brought back 25…Bd4 and 18.Nxg6 at the same
  three-second budget. It was rejected. This does not rule out carefully isolated
  pruning changes; it rules out adopting that particular bundle from these tests.
- The archived 20-game results were also inconclusive: v4.3 vs v4.2 was +4 =12 -4;
  v5 vs v4.3 +4 =11 -5; v5test +3 =12 -5; v6 +2 =15 -3. Those are small,
  draw-heavy samples with older local pondering conditions.

Fresh final results are saved in `candidate_checks.json`, `baseline_checks.json`,
`match_final_4g.json` and `gate_2g.json`. The match tool verifies matching data hashes
before play and saves the source/data hashes with the PGNs and logs. Treat four
games as a regression smoke test, not an Elo estimate.

**Highest-value next work**

1. On the training computer, validate the exact checkpoint→serializer→NumPy chain
   on held-out positions covering every bucket, king orientation and special move.
   Record training commit, command, checkpoint hash and export hash. Separate
   quantization error from score calibration.
2. Add positions reached by this engine's own search to the training mix: exposed
   kings, exchanges that remove defenders, passed pawns and late endgames. Obtain
   strong labels and split validation by game. Measure loss by position type and
   material bucket. More epochs of the same plateaued run is a lower priority.
3. Train a faster student with the same king-dependent feature transformer and a
   simpler bucketed output head. The current dense head uses 10,368 multiply-adds
   per evaluation. A direct head after the 256-value pooling is much cheaper, but
   its evaluation quality and whole-engine NPS must be measured. The arithmetic
   ratio is not a predicted engine speedup.
4. Test search changes one at a time on a held-out tactical/defensive suite, then
   paired opening matches. The coarse safer-pruning experiment did not help.
5. Use rated clock/depth logs to adjust time allocation around unstable decisions.
   Run a substantially larger match at 120s + 0.5s before changing the live build.

**Reproduction and platform limits**

With Python 3.12, NumPy 2.5.2, Numba 0.67.0 and chess 1.11.2 installed:

```text
python tools/review_v4.py --engine versions/v4_4_review --output docs/v4_review/candidate_checks.json --require-pass
python tools/review_v4.py --engine versions/v4_3 --output docs/v4_review/baseline_checks.json
python tools/review_v4.py --engine versions/v4_4_review --mode bench --seconds 3 --output docs/v4_review/candidate_bench.json
python tools/review_v4_match.py --games 100 --base-ms 120000 --increment-ms 500 --output docs/v4_review/match_100g.json
```

The current [agent contract](https://aichessathon.com/docs/agent-contract.md) and
[rules](https://aichessathon.com/docs/rules.md) were fetched directly. They specify
suspension during the opponent's turn and a draw at 600 plies. The repository's
quick reference and harness retain older pondering/material-adjudication behavior.
`harness/` was not changed. The comparison tool disables pondering through a
baseline wrapper, passes a 600-ply cap, and separately identifies obsolete cap
adjudication. Windows matches do not reproduce the platform's Linux single-core
container or replace its upload validation.

During the usage pause, an external workspace change removed the first candidate
and reports and added the test runtime to Git. Recovery used the surviving
experiment source, reversed its rejected pruning changes and wrote a new
`v4_4_review` directory. Existing Git history was preserved. Test dependencies and
analysis tools are excluded from the candidate archive.
