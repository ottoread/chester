**Version 4.3 review — 8 September 2026**

The review found reproducible search-correctness bugs, but has not established a
playing-strength improvement. `versions/v4_4` is a separate candidate using exactly
the v4.3 trained weights. The original v4.3, root submission, unfinished v6 and
existing match scripts are preserved. Do not infer an Elo gain from the bug fixes.

**What the two rated losses show**

The supplied round 65 game has a major turning point at 25…Bd4. The local analysis
engine also prefers 25…b3, and both archived v4.3 and the candidate find it with a
fresh three-second search. That makes the actual game clock, completed depth and
retained search state valuable evidence; the PGN alone cannot establish why the
live engine missed it.

Round 67 was a gradual deterioration, not a single early catastrophic blunder.
The engines still miss 34.gxh5, 39.Bxf4 and 42.Qf2 in the three-second probes.
Giving the candidate eight seconds on moves 34 and 42 still did not recover those
defensive choices. Fixing correctness and saving CPU therefore does not, by itself,
solve the observed weaknesses. Safer search pruning and better evaluation need
separate experiments.

The diagnostic references are taken from the user's annotations, not treated as
unique solutions. An independent, node-limited local analysis broadly confirmed
the key weaknesses but disagreed about the ordering of alternatives after 26.Bb3.
See `reference_analysis.json` for its depths, scores and lines. This analysis engine
is a development tool and is not included in any candidate submission.

**Confirmed issues and candidate changes**

| Issue | Why it matters | Candidate behavior |
|---|---|---|
| Root fail-low stored as an exact TT score | An aspiration-window bound can later cause an unjustified cutoff | Store an upper bound using the original alpha |
| Search bounds saved in the static-evaluation slot | A searched score gets reused as a fresh neural evaluation, feeding pruning decisions | Keep raw NNUE evaluation separate from the bound-adjusted search estimate |
| Quiescence misses stalemate | A terminal draw was evaluated as a large loss | Check for a legal move before using stand-pat; use a cheap pawn-push shortcut |
| Dead material evaluated as nonzero | Search can prefer a drawn material trade for an imagined advantage | Detect insufficient material explicitly |
| Fifty-move test precedes checkmate | A mating move on the boundary can be scored as a draw | Checkmate takes precedence |
| Null moves increment the draw clock | An imaginary pass can create a fictitious fifty-move draw | Reset the reversible-move count across a null move |
| Draw contempt depends on a changing root score | Cached results can carry a different draw value from the current search | Use a consistent zero draw score |
| Exclusion search can report a false terminal position | Excluding the sole legal move does not mean the actual position is mate/stalemate | Return the exclusion-search bound |
| Missing/corrupt weights silently produce random weights | A broken model package can quietly play nonsense | Raise into the existing fallback path; never generate weights at runtime |
| Pondering runs after every move | Current platform suspends agents between their turns | Remove the background search and avoid its stop/join overhead |

The performance work defers neural updates until a score is actually needed,
combines accumulator copy/add/subtract operations, caches all eight PSQT buckets,
and uses explicit 32-bit dense reductions. The fixed-depth and timed probes are
recorded separately. These are optimizations to benchmark, not a claim that more
nodes per second or greater strength has been established. The existing v6 already
contained the root-bound correction and a PSQT cache; this candidate also addresses
the other issues above and implements lazy, fused updates.

**Training-log findings**

The supplied account reports an independently trained 256/32/32 network, about
600 million positions, and a training-loss plateau around epochs 30–36. That is
useful provenance, but training loss is not validation loss or Elo. More epochs of
the same run are not the first experiment I would prioritize.

Some mathematical descriptions in the document should be corrected before using
it as an implementation specification:

- Export merges the two king feature planes; it does not simply omit the friendly
  king. The local trainer's export method and the engine both include both kings.
- The code mirrors kings on files A–D into E–H, not the reverse direction described
  in the log. The local trainer agrees with the engine.
- The engine scales the dense score into centipawns, then adds the separately
  scaled PSQT term. The document's combined output equation has different units.
- v4.3 applies an additional `461 / 1024` score scale. The old six-position float
  parity numbers cannot be assumed to establish parity for this later version.
- The six displayed parity positions do not establish coverage of all eight
  material buckets. Require explicit per-bucket, king-square and move-type coverage.
- The reported 0.20-second warm-up omits eager JIT compilation during module
  imports. The fresh-process checks here measured the whole import at about 22–24
  seconds on this Windows machine, using Python 3.12.14, NumPy 2.5.2 and Numba 0.67.0.

I reconstructed the trainer's activation-rounding order from the exported weights
and the locally available trainer source. Across 1,500 random-play positions, the
mean absolute difference was 1.818 cp and the maximum 10 cp after retaining v4.3's
score scaling. This rules out a large discrepancy on that sample, not every export
bug. The original checkpoint and exact training revision remain on the other
computer, so checkpoint-to-export parity has not been independently rerun here.

The dataset is available at
[xushawn/test80-bt4-relabel](https://huggingface.co/datasets/xushawn/test80-bt4-relabel/tree/main).
The public listing confirms the files; the supplied log is the source for this
team's actual training history. No training data or third-party engine is shipped
in the candidate.

**Next experiments, in priority order**

1. Run checkpoint/export parity on the training machine using the exact training
   commit, checkpoint, serializer arguments and file hashes. Test held-out positions
   in every material bucket and both king orientations. Keep score calibration
   separate from quantization error.
2. Compare current pruning against safer null-move and late-move reductions on a
   held-out defensive/tactical suite, then paired opening matches. The two supplied
   games are diagnostic fixtures, not a tuning set to repeatedly optimize against.
3. Fine-tune a copy of the team's own network on a mixture that includes positions
   actually reached by this engine's search: exposed kings, exchanges that remove
   defenders, passed pawns and late endgames. Label them with adequate analysis and
   validate on games excluded from training. Measure the loss by material bucket
   and position type, not just a pooled training average.
4. Train a faster student with the same king-dependent feature transformer and a
   much simpler bucketed output head. The current dense head performs 10,368
   multiply-adds per evaluation. A direct head after its 256-value pooling would
   use far fewer, but the loss in evaluation quality and the whole-engine speed
   gain must be measured; the operation ratio is not an NPS or Elo prediction.
5. Use rated per-move clock/depth logs to tune time allocation around unstable
   decisions. Do not simply spend eight seconds on every move; the longer probes
   already show that extra time alone does not fix all the defensive errors.

**Platform and local-test limitations**

The current [agent contract](https://aichessathon.com/docs/agent-contract.md) and
[rules](https://aichessathon.com/docs/rules.md) were fetched directly. They specify
suspension while the opponent moves and a draw at 600 plies. The repository's
quick reference and harness retain older pondering/material-adjudication behavior.
The harness was not edited. The comparison tool disables pondering through a
baseline wrapper, passes a 600-ply limit, and reports any cap adjudication separately.
Windows local matches are not a reproduction of the platform's Linux single-core
container and do not replace its upload validation.

The old local results also do not show a clear progression beyond v4.3: its
20-game match against v4.2 was +4 =12 -4; v5 scored +4 =11 -5, v5test +3 =12 -5,
and v6 +2 =15 -3 against v4.3. These small, draw-heavy samples do not establish
strength differences. Their older harness and pondering conditions also limit
comparison with the current platform.

The review scripts, exact diagnostic FENs, engine decisions and raw results live
beside this report. The team's earlier files and `harness/` have not been modified.
