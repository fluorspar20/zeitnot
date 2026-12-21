"""SPDX-License-Identifier: AGPL-3.0-only"""

from types import SimpleNamespace

import chess
import numpy as np
import polars as pl
import torch
from maia3.dataset import get_historical_tokens, tokenize_board

from ponder import encode, load, make_tokens, score
from predict import HISTORY
from test_predict import history


def test_inputs_match_the_reference() -> None:
    cfg = SimpleNamespace(history=HISTORY, include_time_info=True)
    fens = [history(3), history(12)]
    times = torch.tensor([[180.0, 2.0, 95.0], [600.0, 0.0, 333.0]])
    ours = make_tokens(torch.from_numpy(encode(fens)).long(), times)
    for f, t, x in zip(fens, times.tolist(), ours, strict=True):
        boards = [tokenize_board(chess.Board(b)) for b in f[-HISTORY:]]
        # The last column of the reference is the label, which the model drops.
        assert torch.allclose(x, get_historical_tokens(boards, cfg, *t, 0.0)[:, :-1])


def test_more_time_means_longer_thinks() -> None:
    """The checkpoint loads completely and the scores order times in the right direction."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = pl.DataFrame({
        "self_elo": [1500, 1500], "oppo_elo": [1500, 1500], "base_s": [60, 1800],
        "increment_s": [0, 0], "clock_s": [20, 1500],
    })  # fmt: skip
    s = score(load(device), encode([history(12)] * 2), rows, device)
    assert np.isfinite(s).all() and s[1] > s[0]
