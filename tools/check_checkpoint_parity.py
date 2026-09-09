"""Audit a HalfKAv2 checkpoint against an engine without changing either.

Uses the supplied trainer's original CPU feature-transformer, layer-stack and
quantizer modules. Package namespaces avoid importing its Lightning training CLI.
Requires torch, numpy, numba, chess and tyro; run in a fresh Python process.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import random
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import chess
import chess.pgn
import numpy as np
import torch


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trainer_modules(root: Path) -> tuple[Any, Any, Any, Any, Any]:
    """Import original modules with no changes to their arithmetic or parameters."""
    for suffix in ("", ".modules", ".modules.features", ".modules.feature_transformer"):
        name = "_parity_trainer" + suffix
        package = ModuleType(name)
        package.__path__ = [str(root / "model" / suffix.lstrip(".").replace(".", "/"))]
        sys.modules[name] = package
    prefix = "_parity_trainer."
    quant = importlib.import_module(prefix + "quantize")
    feature = importlib.import_module(prefix + "modules.features.halfka_v2_hm")
    ft = importlib.import_module(
        prefix + "modules.feature_transformer.composed_feature_transformer"
    )
    layers = importlib.import_module(prefix + "modules.layer_stacks")
    config = importlib.import_module(prefix + "modules.config")
    return quant, feature, ft, layers, config


SPECIAL = [
    chess.STARTING_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1",
    "8/k1P5/2K5/8/8/8/8/8 w - - 0 1",
]
JBG = [
    ("65:12", "rnbr2k1/p3ppbp/1p4p1/q1p5/3PP2P/2P1BN2/P2QBPP1/2R1K2R b K - 0 12"),
    ("65:24", "1r4k1/p3p3/r4pp1/q1pPn3/PpP1PB2/2b4R/2Q2PP1/2RB1K2 b - a3 0 24"),
    ("65:25", "1r4k1/p3p3/1r3pp1/q1pPn3/PpP1PB2/2b4R/4QPP1/2RB1K2 b - - 2 25"),
    ("65:26", "1r4k1/p3p3/1r3pp1/q1pPn3/PpPbPB2/1B5R/4QPP1/2R2K2 b - - 4 26"),
    ("67:18", "r1b1r1k1/1p1nqpb1/2n1p1pp/2pp4/p2P1N2/P1PBPNB1/1P2QPPP/3R2RK w - - 4 18"),
    ("67:34", "5qk1/1prbn1b1/3Np2p/7n/p2P1rPB/P4P2/1P2Q2P/1B1R2RK w - - 1 34"),
    ("67:39", "5qk1/1p4bn/2r1p2p/1Q1n4/p2P1rP1/P4PB1/1P5P/1B1R1R1K w - - 3 39"),
    ("67:42", "5qk1/1p3r1n/1r2pb1p/3n4/p2P2PP/P4PB1/1PQ5/1B1R1R1K w - - 3 42"),
]


def positions(per_bucket: int) -> list[chess.Board]:
    rng = random.Random(20260908)
    groups: list[list[chess.Board]] = [[] for _ in range(8)]
    seen: set[str] = set()
    board = chess.Board()
    for _ in range(300_000):
        bucket = (len(board.piece_map()) - 1) // 4
        key = board.epd()
        if len(groups[bucket]) < per_bucket and key not in seen:
            groups[bucket].append(board.copy(stack=False))
            seen.add(key)
        if all(len(g) == per_bucket for g in groups):
            break
        legal = list(board.legal_moves)
        if not legal or board.ply() > 600:
            board = chess.Board()
        else:
            captures = [m for m in legal if board.is_capture(m)]
            board.push(rng.choice(captures if captures and rng.random() < 0.55 else legal))
    assert all(len(g) == per_bucket for g in groups), [len(g) for g in groups]
    result = []
    for group in groups:
        for b in group:
            h = b.transform(chess.flip_horizontal)
            h.castling_rights = 0  # mirrored standard castling is not a legal right
            result.extend([b, b.mirror(), h, h.mirror()])
    for fen in SPECIAL:
        b = chess.Board(fen)
        result.extend([b, b.mirror()])
        for move in list(b.legal_moves):
            child = b.copy(stack=False)
            child.push(move)
            result.extend([child, child.mirror()])
    result.extend(chess.Board(fen) for _, fen in JBG)
    assert all(b.is_valid() for b in result)
    return result


def stats(values: list[float]) -> dict[str, Any]:
    x = np.asarray(values, dtype=np.float64)
    return {
        "n": len(x), "mean_signed": float(x.mean()),
        "mean_absolute": float(np.abs(x).mean()),
        "p95_absolute": float(np.percentile(np.abs(x), 95)),
        "p99_absolute": float(np.percentile(np.abs(x), 99)),
        "max_absolute": float(np.abs(x).max()),
        "over_5": int((np.abs(x) > 5).sum()),
    }


def integer_reference(
    board: chess.Board, feature: Any, weights: dict[str, Any], square_first: bool = False,
) -> tuple[int, int]:
    indices = []
    for pov in (chess.WHITE, chess.BLACK):
        ksq = board.king(pov)
        rows = []
        for sq, piece in board.piece_map().items():
            idx12 = feature._halfka_idx(pov, ksq, sq, piece)
            kb, plane_sq = divmod(idx12, 768)
            rows.append(kb * 704 + min(plane_sq // 64, 10) * 64 + plane_sq % 64)
        indices.append(rows)
    bucket = (len(board.piece_map()) - 1) // 4
    a = [np.clip(weights["ft_bias"] + weights["ft_weight"][i].sum(axis=0), 0, 255)
         for i in indices]
    ps = [int(weights["psqt_weight"][i, bucket].sum()) for i in indices]
    if not board.turn:
        a.reverse()
        ps.reverse()
    l0 = np.concatenate([(v[:128] * v[128:]) >> 9 for v in a])
    s1 = weights[f"b{bucket}_l1_weight"] @ l0 + weights[f"b{bucket}_l1_bias"]
    v1 = s1 >> 7
    sq1 = (s1 * s1) >> 21 if square_first else (v1 * v1) >> 7
    act1 = np.concatenate([np.clip(sq1, 0, 127), np.clip(v1, 0, 127)])
    s2 = weights[f"b{bucket}_l2_weight"] @ act1 + weights[f"b{bucket}_l2_bias"]
    v2 = s2 >> 6
    sq2 = (s2 * s2) >> 19 if square_first else (v2 * v2) >> 7
    act2 = np.concatenate([np.clip(sq2, 0, 127), np.clip(v2, 0, 127)])
    output = int(weights[f"b{bucket}_out_weight"].reshape(-1)
                 @ np.concatenate([act1, act2]))
    output += int(weights[f"b{bucket}_out_bias"][0] + s1[30] - s1[31])
    raw = output * 600 // 16384 + ((ps[0] - ps[1]) >> 1 >> 4)
    bound1 = np.abs(weights[f"b{bucket}_l1_bias"]) + (
        np.abs(weights[f"b{bucket}_l1_weight"]) @ l0)
    bound2 = np.abs(weights[f"b{bucket}_l2_bias"]) + (
        np.abs(weights[f"b{bucket}_l2_weight"]) @ act1)
    return raw * 461 >> 10, int(max(bound1.max(), bound2.max()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--trainer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-bucket", type=int, default=128)
    parser.add_argument("--pgn", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--expect-square-first", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    engine = args.engine.resolve()
    checkpoint_path = (args.checkpoint or engine / "last.ckpt").resolve()
    weights_path = engine / "weights.npz"
    source_hashes = {str(p): digest(p) for p in engine.glob("*.py")}
    source_hashes[str(checkpoint_path)] = digest(checkpoint_path)
    source_hashes[str(weights_path)] = digest(weights_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("model."): v for k, v in checkpoint["state_dict"].items()
             if k.startswith("model.")}
    quant, feature, ft_module, ls_module, config_module = trainer_modules(args.trainer)
    q = quant.QuantizationManager(quant.QuantizationConfig())
    ft = ft_module.ComposedFeatureTransformer([feature.HalfKav2Hm], 256, 8, q)
    layers = ls_module.LayerStacks(8, config_module.LayerStacksConfig(L1=256, L2=32, L3=32), q)
    ft.load_state_dict({k.removeprefix("input."): v for k, v in state.items()
                        if k.startswith("input.")}, strict=True)
    layers.load_state_dict({k.removeprefix("layer_stacks."): v for k, v in state.items()
                            if k.startswith("layer_stacks.")}, strict=True)
    ft.eval()
    layers.eval()
    report: dict[str, Any] = {
        "epoch_zero_based": checkpoint["epoch"], "global_step": checkpoint["global_step"],
        "source_hashes": source_hashes, "torch_version": torch.__version__,
        "numpy_version": np.__version__, "scale": "trainer * 600 * 461 / 1024",
        "trainer_files": {str(p.relative_to(args.trainer)): digest(p)
                          for p in (args.trainer / "model").rglob("*.py")},
    }
    with np.load(weights_path) as archive:
        exported = {k: archive[k] for k in archive.files}
    with torch.no_grad():
        fw = ft.get_export_weights()
        w, ps = q.quantize_feature_transformer_weights(fw[:, :256], fw[:, 256:])
        expected = {"ft_weight": w.numpy(), "psqt_weight": ps.numpy().reshape(-1),
                    "ft_bias": q.quantize_feature_transformer_bias(ft.bias[:256]).numpy()}
        for bucket, stack in enumerate(layers.get_coalesced_layer_stacks()):
            for layer, name, key in zip(stack, ("l1", "l2", "out"),
                                        ("ls_l1", "ls_l2", "ls_output"), strict=True):
                bias, weight = q.quantize_fc_layer(layer.bias, layer.weight, key)
                expected[f"b{bucket}_{name}_bias"] = bias.numpy()
                expected[f"b{bucket}_{name}_weight"] = weight.numpy()
    assert set(expected) == set(exported)
    report["export_tensors"] = {}
    for key, value in expected.items():
        actual = exported[key]
        assert actual.shape == value.shape and actual.dtype == value.dtype, key
        delta = actual.astype(np.int64) - value.astype(np.int64)
        report["export_tensors"][key] = {
            "elements": int(value.size), "mismatches": int(np.count_nonzero(delta)),
            "max_difference": int(np.abs(delta).max()),
        }
    report["export_exact"] = all(v["mismatches"] == 0
                                 for v in report["export_tensors"].values())
    print("Checkpoint export exact:", report["export_exact"], flush=True)
    boards = positions(args.per_bucket)
    diagnostic_count = len(boards)
    game_count = 0
    if args.pgn:
        report["pgn_sha256"] = digest(args.pgn)
        with args.pgn.open(encoding="utf-8-sig") as stream:
            while (game := chess.pgn.read_game(stream)) is not None:
                assert not game.errors, game.errors
                game_count += 1
                board = game.board()
                boards.append(board.copy(stack=False))
                for move in game.mainline_moves():
                    board.push(move)
                    assert board.is_valid(), board.fen()
                    boards.append(board.copy(stack=False))
    report["match_games"] = game_count
    print("Positions:", len(boards), flush=True)
    native: dict[str, list[float]] = {"float": [], "quantized_weights": [], "fake_quantized": []}
    with torch.no_grad():
        for start in range(0, len(boards), 128):
            batch = boards[start:start + 128]
            idx = []
            for pov in (chess.WHITE, chess.BLACK):
                idx.append(torch.tensor([
                    [feature._halfka_idx(pov, b.king(pov), sq, p)
                     for sq, p in b.piece_map().items()] + [-1] * (32 - len(b.piece_map()))
                    for b in batch], dtype=torch.int32))
            us = torch.tensor([[float(b.turn)] for b in batch])
            buckets = torch.tensor([(len(b.piece_map()) - 1) // 4 for b in batch])
            for label, acts, weights in (("float", False, False),
                                         ("quantized_weights", False, True),
                                         ("fake_quantized", True, True)):
                l0, wps, bps = ft(us, 1 - us, *idx, buckets, acts, weights, backend="torch")
                value = layers(l0, buckets, acts, weights) + (wps - bps) * (us - 0.5)
                native[label].extend((value.flatten() * (600 * 461 / 1024)).tolist())
    print("Trainer CPU evaluations complete; importing engine.", flush=True)
    sys.path.insert(0, str(engine))
    core = importlib.import_module("nbcore")
    nnue = importlib.import_module("nnue")
    pos, mb, _ = core.new_arrays()
    acc = np.zeros((core.MAX_PLY + 2, 2, 256), dtype=np.int16)
    int_weights = {k: v.astype(np.int64) for k, v in exported.items()}
    int_weights["psqt_weight"] = int_weights["psqt_weight"].reshape(22528, 8)
    records: list[dict[str, Any]] = []
    bound = 0
    incremental = 0
    for i, b in enumerate(boards):
        core.set_fen(pos, mb, b.fen(), acc)
        score = int(nnue.evaluate_nnue(pos, mb, 0, acc))
        reference, mx = integer_reference(b, feature, int_weights)
        square_first, _ = integer_reference(b, feature, int_weights, square_first=True)
        bound = max(bound, mx)
        required = square_first if args.expect_square_first else reference
        assert score == required, (b.fen(), score, required)
        # Compare one legal child per position to a complete refresh at row zero.
        legal = list(b.legal_moves)
        if legal:
            move = legal[i % len(legal)]
            encoded = core.encode_uci(pos, mb, move.uci())
            assert core.make_move(pos, mb, 0, encoded, acc)
            child_acc = acc[1].copy()
            child_score = int(nnue.evaluate_nnue(pos, mb, 1, acc))
            b_child = b.copy(stack=False)
            b_child.push(move)
            core.set_fen(pos, mb, b_child.fen(), acc)
            assert np.array_equal(child_acc, acc[0]), b_child.fen()
            assert child_score == nnue.evaluate_nnue(pos, mb, 0, acc), b_child.fen()
            incremental += 1
        records.append({"fen": b.fen(), "bucket": (len(b.piece_map()) - 1) // 4,
                        "engine": score, "square_first": square_first,
                        **{k: v[i] for k, v in native.items()}})
    report["positions"] = len(records)
    report["incremental_children"] = incremental
    report["integer_reference_mismatches"] = 0
    report["integer_reference_variant"] = (
        "square_first" if args.expect_square_first else "shift_first")
    report["float32_partial_sum_absolute_bound"] = bound
    assert bound < 2**24
    report["differences_engine_minus_reference"] = {
        label: stats([r["engine"] - r[label] for r in records]) for label in native}
    report["square_first_minus_fake_quantized"] = stats([
        r["square_first"] - r["fake_quantized"] for r in records])
    report["by_cohort"] = {}
    cohorts = {"diagnostic": records[:diagnostic_count]}
    if game_count:
        cohorts["match"] = records[diagnostic_count:]
    for label, cohort in cohorts.items():
        report["by_cohort"][label] = {
            "engine_minus_float": stats([r["engine"] - r["float"] for r in cohort]),
            "engine_minus_fake_quantized": stats([
                r["engine"] - r["fake_quantized"] for r in cohort]),
            "square_first_minus_fake_quantized": stats([
                r["square_first"] - r["fake_quantized"] for r in cohort]),
        }
    report["by_bucket_float_error"] = {
        str(b): stats([r["engine"] - r["float"] for r in records if r["bucket"] == b])
        for b in range(8)}
    report["worst_float_positions"] = sorted(
        records, key=lambda r: abs(r["engine"] - r["float"]), reverse=True)[:20]
    report["jbg_positions"] = [{"id": name, **records[diagnostic_count - len(JBG) + i]}
                               for i, (name, _) in enumerate(JBG)]
    for path, old_hash in source_hashes.items():
        assert digest(Path(path)) == old_hash, f"Input changed during test: {path}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("export_exact", "positions",
                     "incremental_children", "differences_engine_minus_reference",
                     "square_first_minus_fake_quantized")}, indent=2))
    assert report["export_exact"], "Checkpoint and deployed weights do not match"


if __name__ == "__main__":
    main()
