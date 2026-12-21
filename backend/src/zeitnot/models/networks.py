"""Training loop shared by the neural models."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from zeitnot.config import NetworkConfig

Batch = tuple[torch.Tensor, ...]


def train_network(
    net: nn.Module,
    data: Batch,
    held_out: Batch,
    loss: Callable[[Batch], torch.Tensor],
    cfg: NetworkConfig,
) -> dict[str, Any]:
    """Minimize ``loss`` in place; keep the weights of the best epoch on ``held_out``."""
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    best, best_epoch, state = math.inf, 0, None
    history = []
    for epoch in range(1, cfg.max_epochs + 1):
        net.train()
        order = torch.randperm(len(data[0]), device=data[0].device)
        for i in range(0, len(order), cfg.batch_size):
            pick = order[i : i + cfg.batch_size]
            optimizer.zero_grad()
            loss(tuple(d[pick] for d in data)).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        net.eval()
        with torch.inference_mode():
            value = loss(held_out).item()
        history.append(round(value, 4))
        if value < best - 1e-5:
            best, best_epoch = value, epoch
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        elif epoch - best_epoch >= cfg.patience:
            break
    assert state is not None, "training never produced a finite validation loss"
    net.load_state_dict(state)
    return {"best_epoch": best_epoch, "valid_nll": round(best, 4), "history": history}
