"""Our fast encoding must equal Maia-3's own. SPDX-License-Identifier: AGPL-3.0-only"""

from types import SimpleNamespace

import chess
import numpy as np
import torch
from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board

from predict import EMPTY, HISTORY, MOVE_INDEX, Predictor, encode_history, legal_moves

GAME = "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 f1e2 e7e5".split()
CFG = SimpleNamespace(history=HISTORY, include_time_info=False)


def history(n: int) -> list[str]:
    board = chess.Board()
    fens = [board.fen()]
    for uci in GAME[:n]:
        board.push_uci(uci)
        fens.append(board.fen())
    return fens


def reference(fens: list[str]) -> torch.Tensor:
    boards = [tokenize_board(chess.Board(f)) for f in fens[-HISTORY:]]
    return get_historical_tokens(boards, CFG, 0.0, 0.0, 0.0, 0.0)


def ours(fens: list[str]) -> torch.Tensor:
    codes = torch.from_numpy(encode_history(fens)).long()
    planes = torch.nn.functional.one_hot(codes, EMPTY + 1)[..., :EMPTY].float()
    return planes.permute(1, 0, 2).reshape(64, HISTORY * EMPTY)


def test_encoding_matches_the_reference() -> None:
    for n in range(len(GAME) + 1):  # both colours, short and full histories
        assert torch.equal(ours(history(n)), reference(history(n))[:, : HISTORY * EMPTY])


def test_legal_moves_match_the_reference() -> None:
    fens = [history(n)[-1] for n in (0, 1, 11, 12)]
    fens += ["4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "r3k2r/8/8/8/8/8/7p/R3K3 b Qkq - 0 1"]
    for fen in fens:
        _, idx = legal_moves(fen)
        mask = get_legal_moves_mask(chess.Board(fen), MOVE_INDEX)
        assert sorted(idx) == mask.nonzero().flatten().tolist()


def test_predictions_match_the_reference() -> None:
    predictor = Predictor("cuda" if torch.cuda.is_available() else "cpu")
    fens, elo = [history(11), history(12), history(3)], np.array([800, 1500, 2600])
    codes = np.stack([encode_history(f) for f in fens])
    ucis, probs = predictor(codes, [legal_moves(f[-1]) for f in fens], elo, elo)
    tokens = torch.stack([reference(f) for f in fens]).to(predictor.device)
    e = torch.from_numpy(elo).to(predictor.device)
    with torch.inference_mode():
        logits = predictor.model(tokens, e, e)[0].float().cpu()
    for fen, row, u, p in zip(fens, logits, ucis, probs, strict=True):
        names, idx = legal_moves(fen[-1])
        expected = dict(zip(names, row[idx].softmax(0).tolist(), strict=True))
        assert abs(sum(p) - 1) < 1e-5 and p == sorted(p, reverse=True)
        assert all(abs(expected[a] - b) < 5e-3 for a, b in zip(u, p, strict=True))
