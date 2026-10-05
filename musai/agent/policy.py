"""Utilidades para usar la red: convertir lotes de Rust a tensores y decidir."""
from __future__ import annotations

import numpy as np
import torch

import mus_engine as me

from .net import MusNet


def batch_from_rust(d: dict, n: int) -> dict:
    """Convierte el dict de bytes de `VecEnv.step/reset` en arrays de numpy (sin copias)."""
    return {
        "obs": np.frombuffer(d["obs"], np.float32).reshape(n, me.OBS_DIM),
        "tokens": np.frombuffer(d["tokens"], np.float32).reshape(n, me.MAX_TOKENS, me.TOKEN_DIM),
        "ntok": np.frombuffer(d["ntok"], np.int64),
        "hand": np.frombuffer(d["hand"], np.int64),
        "oracle": np.frombuffer(d["oracle"], np.int64).reshape(n, 3),
        "mask": np.frombuffer(d["mask"], np.uint8).reshape(n, me.RL_NUM_ACTIONS).astype(bool),
        "seat": np.frombuffer(d["seat"], np.int64),
        "reward_prev": np.frombuffer(d["reward_prev"], np.float32),
        "done": np.frombuffer(d["done"], np.uint8).astype(bool),
        "final_rew": np.frombuffer(d["final_rew"], np.float32).reshape(n, 4),
        "winner": np.frombuffer(d["winner"], np.int64),
        "learner_team": np.frombuffer(d["learner_team"], np.int64),
        "active": np.frombuffer(d["active"], np.uint8).astype(bool),
        "teacher": np.frombuffer(d["teacher"], np.int64),
        "rival": np.frombuffer(d["rival"], np.uint8).astype(bool),
    }


def to_tensors(b: dict, idx: np.ndarray | None, device) -> dict:
    """Tensores para la red (solo las filas `idx`), recortando los tokens al máximo necesario."""
    # np.array(...) copia: los buffers que vienen de Rust son de solo lectura
    sel = (lambda x: np.array(x)) if idx is None else (lambda x: x[idx])
    ntok = sel(b["ntok"])
    L = max(int(ntok.max()) if len(ntok) else 1, 1)
    return {
        "obs": torch.from_numpy(np.ascontiguousarray(sel(b["obs"]))).to(device),
        "tokens": torch.from_numpy(np.ascontiguousarray(sel(b["tokens"][:, :L]))).to(device),
        "ntok": torch.from_numpy(np.ascontiguousarray(ntok)).to(device),
        "hand": torch.from_numpy(np.ascontiguousarray(sel(b["hand"]))).to(device),
        "oracle": torch.from_numpy(np.ascontiguousarray(sel(b["oracle"]))).to(device),
        "mask": torch.from_numpy(np.ascontiguousarray(sel(b["mask"]))).to(device),
    }


@torch.no_grad()
def act(net: MusNet, t: dict, sample: bool = True, with_value: bool = True):
    """Devuelve (acciones, logp, valores) como arrays de numpy."""
    logits, value = net(t["obs"], t["tokens"], t["ntok"], t["hand"], t["mask"],
                        t["oracle"] if with_value else None)
    dist = torch.distributions.Categorical(logits=logits)
    a = dist.sample() if sample else logits.argmax(1)
    logp = dist.log_prob(a)
    v = value.cpu().numpy() if value is not None else None
    return a.cpu().numpy(), logp.cpu().numpy(), v
