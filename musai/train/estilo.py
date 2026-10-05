"""Estilo de juego de una red comparado con el heurístico, en las mismas situaciones.

La red juega partidas duplicadas contra el heurístico. En cada decisión suya se apunta qué hizo
y qué habría hecho el heurístico en ese mismo momento (con la misma información). Después se
resume por tipo de situación y por fuerza de la mano:

- fuerza = probabilidad de ganar ese lance con esa mano y esa posición, sin saber nada más
  (débil < 35 %, media 35-60 %, fuerte > 60 %);
- "envida con mano débil" es, en la práctica, un farol.

Uso:
    python -m musai.train.estilo runs/largo/mejor.pt --parejas 500
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

import numpy as np
import torch

import mus_engine as me

from musai.agent.policy import act, batch_from_rust, to_tensors
from musai.train.evaluate import load_net

OFF = {}
_o = 0
for _name, _len in me.OBS_LAYOUT:
    OFF[_name] = _o
    _o += _len

LANCES = ["grande", "chica", "pares", "juego", "punto"]
FUERZAS = ["débil", "media", "fuerte"]


def tipo_accion(a: int) -> str:
    if a == 0:
        return "mus"
    if a == 1:
        return "corta"
    if 2 <= a <= 16:
        return f"descarta {bin(a - 1).count('1')}"
    if a == 17:
        return "paso"
    if 18 <= a <= 25:
        return "envida"
    if 26 <= a <= 29:
        return "sube"
    if a == 30:
        return "órdago"
    if a == 31:
        return "quiero"
    if a == 32:
        return "no quiero"
    if a == 33:
        return "sin seña"
    return "seña"


def situacion(obs: np.ndarray, hand: int) -> tuple[str, str]:
    """(situación, fuerza) de una fila de observación."""
    fase = int(np.argmax(obs[OFF["fase"]: OFF["fase"] + 5]))
    if fase == 4:
        return "señas", "-"
    if fase == 0:
        return "mus o corte", "-"
    if fase == 1:
        return "descarte", "-"
    lance = int(np.argmax(obs[OFF["fase"] + 5: OFF["fase"] + 10]))
    r = int(np.argmax(obs[OFF["posicion"]: OFF["posicion"] + 4]))  # posición relativa de la mano
    pos = (4 - r) % 4  # mi posición contada desde la mano (0 = soy mano)
    e = me.equidad(hand, pos, lance)
    fuerza = FUERZAS[0] if e < 0.35 else FUERZAS[1] if e <= 0.6 else FUERZAS[2]
    ap = obs[OFF["apuesta_vigente"]: OFF["apuesta_vigente"] + 9]
    if ap[2] < 0.5:
        return f"{LANCES[lance]}: abre", fuerza
    if ap[4] > 0.5:
        return f"{LANCES[lance]}: ante órdago", fuerza
    return f"{LANCES[lance]}: ante envite", fuerza


def analizar(net, n_parejas: int = 500, seed: int = 4242, device="cpu") -> dict:
    seeds = [(seed * 1_000_003 + i * 7919) % (2**62) for i in range(n_parejas)]
    seeds2 = [s for s in seeds for _ in (0, 1)]
    teams = [t for _ in seeds for t in (0, 1)]
    n = len(seeds2)
    env = me.VecEnv(1)
    env.reset_eval(seeds2, teams, "heuristico")
    env.set_teacher(True, seed)
    net.eval()
    # cuenta[(situación, fuerza)][quién][tipo de acción]
    cuenta = defaultdict(lambda: {"red": defaultdict(int), "heur": defaultdict(int)})
    iguales = total = 0
    b = batch_from_rust(env.reset(), n)
    while b["active"].any():
        idx = np.nonzero(b["active"])[0]
        a, _, _ = act(net, to_tensors(b, idx, device), sample=True, with_value=False)
        for k, i in enumerate(idx):
            sit = situacion(b["obs"][i], int(b["hand"][i]))
            ar, ah = tipo_accion(int(a[k])), tipo_accion(int(b["teacher"][i]))
            cuenta[sit]["red"][ar] += 1
            cuenta[sit]["heur"][ah] += 1
            iguales += int(a[k]) == int(b["teacher"][i])
            total += 1
        actions = np.zeros(n, dtype=np.int64)
        actions[idx] = a
        b = batch_from_rust(env.step(actions.tolist()), n)
    res = env.eval_results()
    gana = float(np.mean([w == t for w, t in res]))
    return {"cuenta": cuenta, "coincide": iguales / max(total, 1), "decisiones": total,
            "partidas": n, "gana": gana}


ORDEN = ["mus o corte", "señas", "descarte"] + [f"{l}: {t}" for l in LANCES
                                                for t in ("abre", "ante envite", "ante órdago")]


def informe(r: dict) -> str:
    out = [f"Partidas: {r['partidas']} (la red gana el {100 * r['gana']:.1f} %) · "
           f"decisiones de la red: {r['decisiones']:,} · "
           f"misma jugada exacta que el heurístico: {100 * r['coincide']:.1f} %", ""]
    cuenta = r["cuenta"]
    claves = sorted(cuenta, key=lambda k: (ORDEN.index(k[0]) if k[0] in ORDEN else 99,
                                           FUERZAS.index(k[1]) if k[1] in FUERZAS else -1))
    for sit, fuerza in claves:
        c = cuenta[(sit, fuerza)]
        n_red, n_heur = sum(c["red"].values()), sum(c["heur"].values())
        if n_red < 30:
            continue
        acciones = sorted(set(c["red"]) | set(c["heur"]),
                          key=lambda a: -(c["red"].get(a, 0) + c["heur"].get(a, 0)))
        titulo = sit if fuerza == "-" else f"{sit} · mano {fuerza}"
        out.append(f"{titulo}  ({n_red:,} veces)")
        out.append(f"    {'acción':<14}{'red':>8}{'heurístico':>13}")
        for a in acciones:
            pr = 100 * c["red"].get(a, 0) / n_red
            ph = 100 * c["heur"].get(a, 0) / max(n_heur, 1)
            if pr < 0.5 and ph < 0.5:
                continue
            marca = "  <--" if abs(pr - ph) >= 15 else ""
            out.append(f"    {a:<14}{pr:>7.1f}%{ph:>12.1f}%{marca}")
        out.append("")
    out.append("<-- = la red y el heurístico se diferencian en 15 puntos o más.")
    return "\n".join(out)


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--parejas", type=int, default=500)
    ap.add_argument("--seed", type=int, default=4242)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_net(args.checkpoint, device)
    texto = informe(analizar(net, args.parejas, args.seed, device))
    print(texto)
    destino = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "estilo.txt")
    with open(destino, "w", encoding="utf-8") as f:
        f.write(texto + "\n")
    print(f"\n(guardado en {destino})")


if __name__ == "__main__":
    main()
