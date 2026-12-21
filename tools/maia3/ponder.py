"""Predict thinking times with Maia-3's "ponder" checkpoint. See README.md.

The checkpoint is not documented by its authors. It takes the time control and the clock as
extra inputs and has 30 outputs, which behave like ordered, roughly log-spaced classes of
thinking time. Only their mean is written: a score that orders decisions by time, not
seconds.

SPDX-License-Identifier: AGPL-3.0-only
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from huggingface_hub import hf_hub_download
from maia3.model_registry import MODEL_SPECS
from maia3.models import MAIA3Model

from predict import EMPTY, HISTORY, MODEL, WORKER_ROWS, encode_history

REPO, FILE = "UofTCSSLab/Maia3-23M-ponder", "maia3-23m-ponder.pt"
REVISION = "34ec2be9d651102e4ad0e9eda3d838acd69f5f9a"
CLASSES = 30
TIME_COLUMNS = ["base_s", "increment_s", "clock_s"]


def encode(fens: list[list[str]]) -> np.ndarray:
    return np.stack([encode_history(f) for f in fens])


def make_tokens(codes: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
    """(B, 64, 12 * HISTORY + 3): board planes, then base, increment and clock in 100 s."""
    planes = torch.nn.functional.one_hot(codes, EMPTY + 1)[..., :EMPTY].float()
    boards = planes.permute(0, 2, 1, 3).reshape(len(codes), 64, HISTORY * EMPTY)
    return torch.cat([boards, (times / 100)[:, None, :].expand(-1, 64, -1)], dim=2)


def load(device: str) -> MAIA3Model:
    config = next(s for s in MODEL_SPECS if s.name == MODEL).config
    cfg = SimpleNamespace(**{**config, "include_time_info": True})
    model = MAIA3Model(cfg)
    model.fc_ponder = torch.nn.Linear(cfg.head_hid_dim, CLASSES)
    path = hf_hub_download(REPO, FILE, revision=REVISION)
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("model_state_dict", state)
    model.load_state_dict({k.replace("smolgen", "gab"): v for k, v in state.items()})
    return model.to(device).eval()


@torch.inference_mode()
def score(model: MAIA3Model, codes: np.ndarray, rows: pl.DataFrame, device: str) -> np.ndarray:
    times = torch.from_numpy(rows.select(TIME_COLUMNS).to_numpy().astype(np.float32)).to(device)
    tokens = make_tokens(torch.from_numpy(codes).to(device).long(), times)
    elo = [torch.from_numpy(rows[c].to_numpy().astype(np.int64)).to(device)
           for c in ("self_elo", "oppo_elo")]  # fmt: skip
    with torch.autocast("cuda", enabled=device == "cuda"):
        logits = model(tokens, *elo)[2].float()
    return (logits.softmax(-1) @ torch.arange(CLASSES, device=device).float()).cpu().numpy()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("requests", type=Path)
    p.add_argument("out", type=Path, help="Parquet file with request_id and time_score")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    rows = pl.read_parquet(args.requests)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(device)
    fens = rows["fens"].to_list()
    chunks = [fens[i : i + WORKER_ROWS] for i in range(0, len(fens), WORKER_ROWS)]
    scores, done = [], 0
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for codes in pool.map(encode, chunks):
            for i in range(0, len(codes), args.batch):
                part = codes[i : i + args.batch]
                scores.append(score(model, part, rows.slice(done, len(part)), device))
                done += len(part)
    out = rows.select("request_id").with_columns(pl.Series("time_score", np.concatenate(scores)))
    tmp = args.out.with_suffix(".tmp")
    out.write_parquet(tmp)
    tmp.replace(args.out)
    print(f"{out.height:,} predictions on {device}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
