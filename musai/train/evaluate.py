"""Evaluación duplicada de la red contra los bots de Rust.

Cada semilla se juega dos veces (la red en la pareja 0 y luego en la 1) con las mismas cartas
por silla. Todas las partidas avanzan en paralelo y la red decide por lotes.

Uso:
    python -m musai.train.evaluate runs/prueba/ultimo.pt --rival heuristico --parejas 1000
"""
from __future__ import annotations

import argparse
import sys
import math

import numpy as np
import torch

import mus_engine as me

from musai.agent.net import MusNet, NetConfig
from musai.agent.policy import act, batch_from_rust, to_tensors

EVAL_SEED = 0xE7A1


def _salida_segura():
    """En Windows, si la salida va a un archivo o tubería se usa cp1252; un carácter que no
    exista ahí no debe tumbar un entrenamiento de horas: se sustituye por '?'."""
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def evaluate(net: MusNet, rival: str = "heuristico", n_parejas: int = 200, seed: int = EVAL_SEED,
             device="cpu", sample: bool = True, senas: bool = True, p_pillar: float = 0.2) -> dict:
    seeds = [(seed * 1_000_003 + i * 7919) % (2**62) for i in range(n_parejas)]
    seeds2 = [s for s in seeds for _ in (0, 1)]
    teams = [t for _ in seeds for t in (0, 1)]
    n = len(seeds2)
    env = me.VecEnv(1, senas=senas, p_pillar=p_pillar)
    env.reset_eval(seeds2, teams, rival)
    was_training = net.training
    net.eval()
    b = batch_from_rust(env.reset(), n)
    while b["active"].any():
        idx = np.nonzero(b["active"])[0]
        a, _, _ = act(net, to_tensors(b, idx, device), sample=sample, with_value=False)
        actions = np.zeros(n, dtype=np.int64)
        actions[idx] = a
        b = batch_from_rust(env.step(actions.tolist()), n)
    net.train(was_training)
    res = env.eval_results()
    wins = np.array([w == t for (w, t) in res], dtype=np.float64).reshape(n_parejas, 2).sum(1)
    m = wins.mean()
    var = wins.var(ddof=1) if n_parejas > 1 else 0.0
    return {
        "rival": rival,
        "win_rate": float(m / 2),
        "ci95": float(1.96 * math.sqrt(var / n_parejas) / 2),
        "partidas": n,
    }


def load_net(path: str, device="cpu") -> MusNet:
    """Carga un cerebro: un checkpoint completo (ultimo.pt, mejor.pt, modelos/...) o una versión
    de la liga (historia/it_XXXXXX.pt, que solo guarda los pesos)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    if "model" in ck:
        net = MusNet(NetConfig.from_dict(ck["net_cfg"])).to(device)
        net.load_state_dict(ck["model"])
        return net
    # Solo pesos: la configuración se deduce de su forma
    hand_emb = ck["hand_emb.weight"].shape[1]
    d_tok = ck["tok_in.weight"].shape[0]
    hidden, trunk_in = ck["trunk.0.weight"].shape
    cfg = NetConfig(hand_emb=hand_emb, d_tok=d_tok, hidden=hidden,
                    value_hidden=ck["v.0.weight"].shape[0], obs_dim=trunk_in - hand_emb - d_tok)
    net = MusNet(cfg).to(device)
    net.load_state_dict(ck)
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--rival", default="heuristico", choices=list(me.BOT_NAMES))
    ap.add_argument("--parejas", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()
    _salida_segura()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_net(args.checkpoint, device)
    r = evaluate(net, args.rival, args.parejas, args.seed, device)
    print(f"contra {r['rival']}: gana {100 * r['win_rate']:.1f}% ± {100 * r['ci95']:.1f} "
          f"({r['partidas']} partidas duplicadas)")


if __name__ == "__main__":
    main()
