"""Train the evaluation net on self-play positions and export quantised weights.

Architecture (a small NNUE):
    768 piece-square inputs per perspective -> 128 (shared weights, clipped ReLU)
    concat [side to move, other side] (256) -> 1 output, in units of 400 centipawns.

Inputs: data/positions_*.npz from tools/gen_data.py.
Output: weights/nnue.npz with int16 W1[768,128], int16 b1[128], int16 W2[256], int32 b2,
plus the scales the engine needs to turn the integer output back into centipawns:
    activation 1.0 == 127, W2 scale 256, so centipawns = out * 400 / (127 * 256).

    python -m tools.train_nnue --epochs 8
"""

from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
HIDDEN = 128
SCALE_CP = 400.0
Q_ACT = 127
Q_W2 = 256


def load_positions(
    limit: int | None, data_dirs: list[Path]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bbs, sides, scores, results = [], [], [], []
    files = sorted(f for d in data_dirs for f in glob.glob(str(d / "positions_*.npz")))
    for f in files:
        d = np.load(f)
        bbs.append(d["bb"])
        sides.append(d["side"])
        scores.append(d["score"])
        results.append(d["result"])
    bb = np.concatenate(bbs)
    side = np.concatenate(sides)
    score = np.concatenate(scores)
    result = np.concatenate(results)
    if limit:
        idx = np.random.default_rng(0).permutation(len(bb))[:limit]
        bb, side, score, result = bb[idx], side[idx], score[idx], result[idx]
    return bb, side, score, result


def features(bb: np.ndarray, side: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (stm_indices, nstm_indices) as int32[N, 32] padded with -1.

    Feature index for a perspective = piece_kind * 64 + square, where piece_kind and
    square are relative to that perspective (colours swapped and ranks flipped for black).
    Works in blocks so the unpacked bit array never exceeds a few hundred MB.
    """
    n = len(bb)
    stm = np.full((n, 32), -1, dtype=np.int32)
    nstm = np.full((n, 32), -1, dtype=np.int32)
    block = 250_000
    for start in range(0, n, block):
        end = min(n, start + block)
        chunk = bb[start:end]
        m = len(chunk)
        bits = np.unpackbits(
            chunk.astype(np.uint64).view(np.uint8).reshape(m, 12, 8), axis=2, bitorder="little"
        ).reshape(m, 12, 64)  # [m, piece, square]
        white_view = np.full((m, 32), -1, dtype=np.int32)
        black_view = np.full((m, 32), -1, dtype=np.int32)
        counts = np.zeros(m, dtype=np.int64)
        for piece in range(12):
            for sq in range(64):
                rows = np.nonzero(bits[:, piece, sq])[0]
                if len(rows) == 0:
                    continue
                w_feat = piece * 64 + sq
                b_feat = ((piece + 6) % 12) * 64 + (sq ^ 56)
                slots = counts[rows]
                white_view[rows, slots] = w_feat
                black_view[rows, slots] = b_feat
                counts[rows] += 1
        s = side[start:end, None] == 0
        stm[start:end] = np.where(s, white_view, black_view)
        nstm[start:end] = np.where(s, black_view, white_view)
    return stm, nstm


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ft = nn.EmbeddingBag(768 + 1, HIDDEN, mode="sum", padding_idx=768)
        nn.init.normal_(self.ft.weight, std=0.03)  # ~30 active features: keep the clipped ReLU live
        self.ft_bias = nn.Parameter(torch.full((HIDDEN,), 0.1))
        self.out = nn.Linear(2 * HIDDEN, 1)
        nn.init.normal_(self.out.weight, std=0.05)
        nn.init.zeros_(self.out.bias)

    def forward(self, stm: torch.Tensor, nstm: torch.Tensor) -> torch.Tensor:
        a = torch.clamp(self.ft(stm) + self.ft_bias, 0.0, 1.0)
        b = torch.clamp(self.ft(nstm) + self.ft_bias, 0.0, 1.0)
        return self.out(torch.cat([a, b], dim=1)).squeeze(1)  # in units of 400 cp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--wdl", type=float, default=0.3, help="weight of the game result in the target"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "weights" / "nnue.npz")
    parser.add_argument("--data", type=Path, action="append", default=None, help="data dir (repeatable)")
    args = parser.parse_args()
    torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))

    t0 = time.time()
    bb, side, score, result = load_positions(args.limit, args.data or [ROOT / "data"])
    print(f"loaded {len(bb):,} positions in {time.time() - t0:.0f}s", flush=True)
    n = len(bb)
    stm, nstm = features(bb, side)
    del bb  # 384 MB we no longer need
    stm[stm < 0] = 768
    nstm[nstm < 0] = 768
    stm = stm.astype(np.int16)  # indices < 32768; widened per batch
    nstm = nstm.astype(np.int16)
    sign = np.where(side == 0, 1.0, -1.0)
    score_stm = score.astype(np.float32) * sign
    result_stm = result.astype(np.float32) * sign  # +1 win for side to move
    target = (1 - args.wdl) * (1 / (1 + np.exp(-score_stm / SCALE_CP))) + args.wdl * (
        result_stm + 1
    ) / 2

    perm = np.random.default_rng(1).permutation(n)
    n_val = min(100_000, n // 20)
    val, train = perm[:n_val], perm[n_val:]
    stm_t, nstm_t, tgt_t = (
        torch.from_numpy(stm),
        torch.from_numpy(nstm),
        torch.from_numpy(target.astype(np.float32)),
    )

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.epochs // 3), gamma=0.3)
    for epoch in range(args.epochs):
        net.train()
        order = torch.from_numpy(np.random.default_rng(epoch).permutation(train))
        total = 0.0
        for i in range(0, len(order), args.batch):
            idx = order[i : i + args.batch]
            pred = torch.sigmoid(net(stm_t[idx].long(), nstm_t[idx].long()))
            loss = torch.mean((pred - tgt_t[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        net.eval()
        with torch.no_grad():
            vidx = torch.from_numpy(val)
            vs, vn = stm_t[vidx].long(), nstm_t[vidx].long()
            vpred = torch.sigmoid(net(vs, vn))
            vloss = torch.mean((vpred - tgt_t[vidx]) ** 2).item()
            cp_err = torch.mean(
                torch.abs(
                    net(vs, vn) * SCALE_CP - torch.from_numpy(score_stm[val])
                )
            ).item()
        print(
            f"epoch {epoch + 1}: train {total / len(train):.5f}  val {vloss:.5f}  "
            f"mean |cp error| {cp_err:.0f}  ({time.time() - t0:.0f}s)",
            flush=True,
        )

    # Quantise and export.
    w1 = net.ft.weight.detach().numpy()[:768]  # [768, 128]
    b1 = net.ft_bias.detach().numpy()
    w2 = net.out.weight.detach().numpy()[0]  # [256]
    b2 = float(net.out.bias.detach().numpy()[0])
    W1 = np.clip(np.round(w1 * Q_ACT), -32767, 32767).astype(np.int16)
    B1 = np.clip(np.round(b1 * Q_ACT), -32767, 32767).astype(np.int16)
    W2 = np.clip(np.round(w2 * Q_W2), -32767, 32767).astype(np.int16)
    b2q = np.int32(round(b2 * Q_ACT * Q_W2))
    args.out.parent.mkdir(exist_ok=True)
    np.savez(args.out, W1=W1, b1=B1, W2=W2, b2=b2q)
    print(
        f"saved {args.out}  W1 [{W1.min()}, {W1.max()}]  W2 [{W2.min()}, {W2.max()}]  b2 {int(b2q)}"
    )

    # Quantisation check on a few validation positions.
    with torch.no_grad():
        vidx = torch.from_numpy(val[:2000])
        f_pred = net(stm_t[vidx].long(), nstm_t[vidx].long()).numpy() * SCALE_CP
    q_pred = []
    for i in val[:2000]:
        acc_s = B1.astype(np.int32) + W1[stm[i][stm[i] < 768]].astype(np.int32).sum(axis=0)
        acc_n = B1.astype(np.int32) + W1[nstm[i][nstm[i] < 768]].astype(np.int32).sum(axis=0)
        x = np.concatenate([np.clip(acc_s, 0, Q_ACT), np.clip(acc_n, 0, Q_ACT)])
        q_pred.append((int(np.dot(W2.astype(np.int64), x)) + int(b2q)) * SCALE_CP / (Q_ACT * Q_W2))
    print(f"quantisation error: mean |cp| {np.mean(np.abs(np.array(q_pred) - f_pred)):.1f}")


if __name__ == "__main__":
    main()
