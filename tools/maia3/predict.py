"""Batch human-move predictions with Maia-3. See README.md.

SPDX-License-Identifier: AGPL-3.0-only
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import chess
import numpy as np
import polars as pl
import torch
from huggingface_hub import hf_hub_download
from maia3.model_registry import MODEL_SPECS
from maia3.uci import load_model
from maia3.utils import get_all_possible_moves, mirror_move

MODEL = "maia3-23m"
HISTORY = 8
PART_ROWS = 40_000
WORKER_ROWS = 2_000

MOVES = get_all_possible_moves()
MOVE_INDEX = {uci: i for i, uci in enumerate(MOVES)}
CODES = {piece: i for i, piece in enumerate("PNBRQKpnbrqk")}  # own pieces 0-5, enemy 6-11
EMPTY = 12


def encode_board(fen: str) -> np.ndarray:
    """Piece code per square (a1 = 0) from the side to move's point of view."""
    placement, turn = fen.split()[:2]
    if turn == "b":  # mirror the board and swap colours
        placement = "/".join(reversed(placement.split("/"))).swapcase()
    out = np.full(64, EMPTY, dtype=np.uint8)
    for row, rank in enumerate(placement.split("/")):
        square = 8 * (7 - row)
        for ch in rank:
            if ch.isdigit():
                square += int(ch)
            else:
                out[square] = CODES[ch]
                square += 1
    return out


def encode_history(fens: list[str]) -> np.ndarray:
    """(HISTORY, 64) codes; a short history is padded with its earliest position."""
    boards = [encode_board(f) for f in fens[-HISTORY:]]
    return np.stack([boards[0]] * (HISTORY - len(boards)) + boards)


def legal_moves(fen: str) -> tuple[list[str], list[int]]:
    """Legal moves and their positions in the model's output."""
    board = chess.Board(fen)
    ucis = [m.uci() for m in board.legal_moves]
    if board.turn == chess.WHITE:
        return ucis, [MOVE_INDEX[u] for u in ucis]
    return ucis, [MOVE_INDEX[mirror_move(u)] for u in ucis]


def prepare(fens: list[list[str]]) -> tuple[np.ndarray, list[tuple[list[str], list[int]]]]:
    return np.stack([encode_history(f) for f in fens]), [legal_moves(f[-1]) for f in fens]


class Predictor:
    def __init__(self, device: str) -> None:
        spec = next(s for s in MODEL_SPECS if s.name == MODEL)
        path = hf_hub_download(spec.repo_id, spec.checkpoint_filename, revision=spec.revision)
        self.device = device
        self.model = load_model(
            SimpleNamespace(**spec.config, checkpoint_path=path, device=device)
        )

    @torch.inference_mode()
    def logits(self, codes: np.ndarray, self_elo: np.ndarray, oppo_elo: np.ndarray) -> torch.Tensor:
        c = torch.from_numpy(codes).to(self.device).long()  # (B, HISTORY, 64)
        planes = torch.nn.functional.one_hot(c, EMPTY + 1)[..., :EMPTY].float()
        tokens = planes.permute(0, 2, 1, 3).reshape(len(c), 64, HISTORY * EMPTY)
        elo = [torch.from_numpy(e.astype(np.int64)).to(self.device) for e in (self_elo, oppo_elo)]
        with torch.autocast("cuda", enabled=self.device == "cuda"):
            return self.model(tokens, *elo)[0].float()

    def __call__(
        self,
        codes: np.ndarray,
        moves: list[tuple[list[str], list[int]]],
        self_elo: np.ndarray,
        oppo_elo: np.ndarray,
    ) -> tuple[list[list[str]], list[list[float]]]:
        logits = self.logits(codes, self_elo, oppo_elo).cpu().numpy()
        ucis, probs = [], []
        for row, (names, idx) in zip(logits, moves, strict=True):
            z = row[idx]
            p = np.exp(z - z.max())
            p /= p.sum()
            order = np.argsort(-p, kind="stable")
            ucis.append([names[i] for i in order])
            probs.append(p[order].tolist())
        return ucis, probs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("requests", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--workers", type=int, default=8, help="processes preparing positions")
    p.add_argument("--limit", type=int, help="only the first N requests (for timing)")
    args = p.parse_args()

    requests = pl.read_parquet(
        args.requests, columns=["request_id", "fens", "self_elo", "oppo_elo"], n_rows=args.limit
    )
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": MODEL,
        "requests": requests.height,
        "requests_hash": str(requests["request_id"].hash().sum() + requests["self_elo"].sum()),
        "part_rows": PART_ROWS,
    }
    manifest_path = args.out / "_manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise SystemExit(f"{args.out} holds predictions for other requests; use a new folder")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = Predictor(device)
    print(f"{requests.height:,} requests on {device}", flush=True)
    t0, done = time.perf_counter(), 0
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for part, start in enumerate(range(0, requests.height, PART_ROWS)):
            path = args.out / f"part-{part:05d}.parquet"
            if path.exists():
                continue
            rows = requests.slice(start, PART_ROWS)
            fens = rows["fens"].to_list()
            chunks = [fens[i : i + WORKER_ROWS] for i in range(0, len(fens), WORKER_ROWS)]
            ucis: list[list[str]] = []
            probs: list[list[float]] = []
            offset = 0
            self_elo, oppo_elo = rows["self_elo"].to_numpy(), rows["oppo_elo"].to_numpy()
            for codes, moves in pool.map(prepare, chunks):
                for i in range(0, len(codes), args.batch):
                    b = slice(i, i + args.batch)
                    e = slice(offset + b.start, min(offset + b.stop, offset + len(codes)))
                    u, q = predictor(codes[b], moves[b], self_elo[e], oppo_elo[e])
                    ucis += u
                    probs += q
                offset += len(codes)
            out = pl.DataFrame(
                {"request_id": rows["request_id"], "uci": ucis, "p": probs},
                schema_overrides={"p": pl.List(pl.Float32)},
            )
            tmp = path.with_suffix(".tmp")
            out.write_parquet(tmp)
            tmp.replace(path)
            done += rows.height
            rate = done / (time.perf_counter() - t0)
            print(f"{start + rows.height:,}/{requests.height:,} | {rate:,.0f}/s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
