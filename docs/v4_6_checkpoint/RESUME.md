# Resume checkpoint audit

Later 2026-09-09: user explicitly requested removing pondering. Removed it from BOTH versions/v4_6 and versions/exp_v4_6_square_first (agent.py and fallback.py). Stop timer now cancels and joins before returning; history recording is preserved, speculative post-move search/state copying removed. Original v4_6 is therefore now modified by this authorized change. Earlier parity JSON source hashes describe the pre-removal files. Rounding changes remain isolated to the experimental nnue.py. Replay utility updated for the removed stop_pondering API.

Update 2026-09-09: see ROUND82.md for completed parity results, new match-log diagnosis, controlled spot checks and priorities. Audit script Ruff/mypy now pass; reviewable square_first.patch saved. Original engine unchanged; candidate still has no Elo validation.

User supplied `versions/v4_6/last.ckpt` to test export and evaluator parity. Work paused for usage on 2026-09-08. Continue this task from this note and the JSON results; do not retrain or change the live engine without evaluating the findings.

## Confirmed

- Checkpoint safely loaded with `torch.load(..., weights_only=True)`; epoch 35 (36th epoch), global_step 219708.
- Architecture matches 256/32/32 HalfKAv2_hm with 8 buckets.
- Every quantized tensor matches v4_6/weights.npz exactly after original trainer coalescing/quantization. Export is correct for this checkpoint.
- Trainer source on this computer: `C:/Users/otto/Downloads/nnue-pytorch-master/nnue-pytorch-master`. Exact original training commit is not established; source hashes recorded.
- v4_6 scores include an extra 461/1024 multiplier. Comparisons account for it.
- Original trainer CPU components imported directly (feature transformer, layer stacks, quantizer), avoiding Lightning CLI initialization. No arithmetic replaced in those components.
- Initial 4,362 diagnostic legal positions cover all 8 buckets, horizontal folds, colour mirrors, special move positions and 8 supplied JBG failures.
- Engine exactly matches independent int64 reference on that sample; 4,360 incremental children match full refresh. Float32 dense optimization is not the observed error source.
- Found rounding-order discrepancy: engine computes square after shifting hidden preactivation; trainer squares before quantizing. Diagnostic sample engine vs trainer fake-quantized output: mean absolute 3.069 cp, max 27.862 cp. Square-first integer reference: mean absolute 0.927 cp, max 1.841 cp. Residual includes final output flooring.
- Pure float checkpoint comparison is a separate metric: diagnostic mean absolute 12.246 cp, max 82.136 cp. Many random positions are extreme; do not present these as typical match errors or evidence of Elo loss.

## Files and remaining work

- `tools/check_checkpoint_parity.py`: reproducible audit. Supports --engine, --trainer, --output, --pgn, --checkpoint, --expect-square-first, --per-bucket.
- `docs/v4_6_checkpoint/parity.json`: completed expanded audit including actual 20-game match PGN, 7,303 positions total. Inspect by_cohort.match separately from diagnostic results.
- `versions/exp_v4_6_square_first/`: ignored experimental copy of v4_6 sources and weights; only nnue.py changed, no tablebases copied. The two squared activations now use `(si * si) >> 21` and `(si * si) >> 19`, respectively. Original v4_6 untouched.
- `docs/v4_6_checkpoint/square_first.json`: expanded candidate audit output exists; inspect confirmation and statistics.
- Need finish lint/mypy verification, summarize actual-match results, save a reviewable patch, and deliver concise findings. No matches of the candidate have been run; improved parity does NOT establish improved Elo. Do not recommend live replacement on parity alone.
- Last tool call was interrupted: candidate audit and lint/mypy commands dispatched through Promise.allSettled, outputs may have been lost. Both JSON outputs exist. Check results rather than assuming tests failed or restarting everything.
- A first run failed due to a wrong core helper name; fixed to `core.encode_uci(pos, mb, uci)`, subsequent baseline audit succeeded.
- Mypy initially complained records inferred as dict[str, object]; fixed annotation to `list[dict[str, Any]]`; final verification pending. Ruff passed before latest CLI/report additions.
- Existing user changes: untracked tools/match_20g_v4_6_vs_v4_4.py, versions/v4_6/last.ckpt, .review-native/llvmlite/binding/llvmlite.dll. Preserve them. Harness unchanged.

## Runtime / commands

Python: `C:/Users/otto/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe`

Set PowerShell `$env:PYTHONPATH = "$PWD/versions/exp_checkpoint_runtime"` from repo root. Ignored runtime includes torch 2.14.0 CPU, numpy 2.5.2, numba 0.67.0, chess 1.11.2, tyro, mypy. Torch version is test-runtime version, not a claim about platform requirements.

Ruff executable: `versions/exp_checkpoint_lint/bin/ruff.exe` (separate ignored install because pip omitted scripts when installing into an existing bin folder). Both runtime directories have inherited ACLs restored and should be usable in sandbox.

Baseline command arguments:
`tools/check_checkpoint_parity.py --engine versions/v4_6 --trainer C:/Users/otto/Downloads/nnue-pytorch-master/nnue-pytorch-master --output docs/v4_6_checkpoint/parity.json --pgn match_20g_v4_6_vs_v4_4.pgn`

Candidate: replace engine with `versions/exp_v4_6_square_first`, output with `docs/v4_6_checkpoint/square_first.json`, add `--checkpoint versions/v4_6/last.ckpt --expect-square-first`.

Checks: Ruff on new script and candidate nnue.py; Python `-m mypy --follow-imports=silent tools/check_checkpoint_parity.py`.
