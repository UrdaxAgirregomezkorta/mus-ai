"""El "cerebro": red de política y valor para el Mus.

Entradas (lo que ve un asiento, ver engine/src/obs.rs):
  - obs      [B, OBS_DIM]                 vector plano
  - tokens   [B, MAX_TOKENS, TOKEN_DIM]   historial de la mano (lo que ha visto)
  - ntok     [B]                          tokens reales
  - hand     [B]                          clase 0..329 de su mano
Solo para el crítico durante el entrenamiento ("oráculo", nunca para decidir):
  - oracle   [B, 3]                       clases de mano de los otros tres asientos

Salidas: logits [B, RL_NUM_ACTIONS] (ya enmascarados si se pasa `mask`) y valor [B].

Tamaño por defecto ≈ 0,4 M parámetros: entrena bien en CPU y vuela en GPU.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import mus_engine as me
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CLASSES = 330
NEG = -1e9


@dataclass
class NetConfig:
    hand_emb: int = 32
    d_tok: int = 64
    tok_heads: int = 4
    tok_layers: int = 1
    hidden: int = 256
    value_hidden: int = 256
    obs_dim: int = 0  # 0 = la observación completa actual (me.OBS_DIM)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "NetConfig":
        """Lee la configuración de un checkpoint. Los anteriores al 05/10/2026 no guardaban
        `obs_dim` y se entrenaron con los primeros 234 valores: siguen funcionando con ellos."""
        d = dict(d)
        d.setdefault("obs_dim", me.OBS_DIM_V1)
        return cls(**d)


class MusNet(nn.Module):
    def __init__(self, cfg: NetConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or NetConfig()
        if not cfg.obs_dim:
            cfg.obs_dim = me.OBS_DIM
        self.obs_dim = cfg.obs_dim
        self.hand_emb = nn.Embedding(N_CLASSES, cfg.hand_emb)

        # Historial: proyección + token CLS + transformer pequeño
        self.tok_in = nn.Linear(me.TOKEN_DIM, cfg.d_tok)
        self.pos = nn.Parameter(torch.zeros(me.MAX_TOKENS + 1, cfg.d_tok))
        self.cls = nn.Parameter(torch.zeros(1, 1, cfg.d_tok))
        layer = nn.TransformerEncoderLayer(
            cfg.d_tok, cfg.tok_heads, dim_feedforward=2 * cfg.d_tok, dropout=0.0, batch_first=True
        )
        self.tok_enc = nn.TransformerEncoder(layer, cfg.tok_layers, enable_nested_tensor=False)

        trunk_in = cfg.obs_dim + cfg.hand_emb + cfg.d_tok
        self.trunk = nn.Sequential(
            nn.Linear(trunk_in, cfg.hidden), nn.ReLU(),
            nn.Linear(cfg.hidden, cfg.hidden), nn.ReLU(),
        )
        self.pi = nn.Linear(cfg.hidden, me.RL_NUM_ACTIONS)

        # Crítico: tronco + manos ocultas (oráculo) → valor
        self.oracle_emb = nn.Embedding(N_CLASSES, cfg.hand_emb)
        self.v = nn.Sequential(
            nn.Linear(cfg.hidden + 3 * cfg.hand_emb, cfg.value_hidden), nn.ReLU(),
            nn.Linear(cfg.value_hidden, 1),
        )
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.cls, std=0.02)
        nn.init.zeros_(self.pi.bias)
        self.pi.weight.data.mul_(0.01)  # política inicial casi uniforme

    def features(self, obs, tokens, ntok, hand):
        B = obs.shape[0]
        L = int(ntok.max().item()) if B > 0 else 0
        L = max(L, 1)
        toks = tokens[:, :L]
        x = self.tok_in(toks)
        x = torch.cat([self.cls.expand(B, 1, -1), x], dim=1) + self.pos[: L + 1]
        idx = torch.arange(L, device=obs.device).unsqueeze(0)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=obs.device), idx >= ntok.unsqueeze(1)], dim=1)
        h_tok = self.tok_enc(x, src_key_padding_mask=pad)[:, 0]
        z = torch.cat([obs[:, : self.obs_dim], self.hand_emb(hand), h_tok], dim=1)
        return self.trunk(z)

    def forward(self, obs, tokens, ntok, hand, mask=None, oracle=None):
        h = self.features(obs, tokens, ntok, hand)
        logits = self.pi(h)
        if mask is not None:
            logits = logits.masked_fill(~mask, NEG)
        value = None
        if oracle is not None:
            o = self.oracle_emb(oracle).flatten(1)
            value = self.v(torch.cat([h, o], dim=1)).squeeze(1)
        return logits, value


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
