**Review candidate based on v4.3 — strength improvement unproven**

Uses the same trained weights and 70 tablebase files as v4.3. Fixes search-cache,
draw and underpromotion handling, removes pondering, and defers/fuses neural updates.

See `docs/v4_review/REVIEW.md` at the repository root for findings and validation.
The root submission and archived v4.3 have not been replaced.

To package from this directory, with the repository on PYTHONPATH:

```text
python -m harness.package --include weights.npz --include syzygy
```

The archive must include agent.py, nbcore.py, nbsearch.py, nnue.py, fallback.py,
weights.npz and syzygy/. No test runtime or external analysis engine belongs in it.
