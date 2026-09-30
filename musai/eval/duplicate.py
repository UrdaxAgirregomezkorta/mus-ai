"""Evaluación duplicada para jugadores escritos en Python (p. ej. la red neuronal).

Misma idea que `mus_engine.duplicate_match` (que solo sirve para los bots en Rust): cada pareja
de partidas usa la misma semilla, de modo que cada silla recibe las mismas cartas mano a mano, y
se juega dos veces cambiando a los equipos de sitio. La suerte del reparto se cancela.

Un "jugador" es una fábrica `make(seed) -> policy`, donde `policy(state) -> id de acción` para el
jugador en turno. Ejemplo:

    from musai.eval.duplicate import duplicate_match, rust_bot
    r = duplicate_match(rust_bot("heuristico"), rust_bot("aleatorio"), n_parejas=200)
    print(r["win_rate"], r["ci95"])
"""
from __future__ import annotations

import math
import time
from typing import Callable

import mus_engine as me

Policy = Callable[[me.MusState], int]
Factory = Callable[[int], Policy]


def rust_bot(name: str) -> Factory:
    """Envuelve un bot de Rust (`me.BOT_NAMES`) como jugador de Python."""
    if name not in me.BOT_NAMES:
        raise ValueError(f"bot desconocido {name!r}; opciones: {me.BOT_NAMES}")

    def make(seed: int) -> Policy:
        counter = [0]

        def policy(state: me.MusState) -> int:
            counter[0] += 1
            return me.bot_action(state, name, seed * 1_000_003 + counter[0])

        return policy

    return make


def play_game(policies: list[Policy], seed: int, mejor_de: int = 3, senas: bool = True,
              p_pillar: float = 0.2) -> dict:
    s = me.MusState(mejor_de, seed=seed, mano=0, corrida=False, senas=senas, p_pillar=p_pillar)
    tantos = [0, 0]
    manos = 0
    while not s.is_terminal:
        s.apply(policies[s.turno](s))
        if s.manos_terminadas > manos:
            manos = s.manos_terminadas
            for pareja, t, _ in s.ultima_mano_cobros:
                tantos[pareja] += t
    return {"ganador": s.ganador, "manos": manos, "tantos": tantos, "vacas": s.vacas}


def duplicate_match(a: Factory, b: Factory, n_parejas: int = 1000, seed: int = 0,
                    mejor_de: int = 3, senas: bool = True, p_pillar: float = 0.2) -> dict:
    t0 = time.perf_counter()
    victorias = manos = tantos_a = tantos_b = 0
    scores = []
    for i in range(n_parejas):
        game_seed = (seed * 0x9E3779B1 + i * 0x85EBCA77) % (2**63)
        score = 0
        for vuelta in (0, 1):  # vuelta 0: A en 0 y 2; vuelta 1: A en 1 y 3
            policies = []
            for seat in range(4):
                es_a = (seat % 2 == 0) == (vuelta == 0)
                policies.append((a if es_a else b)(game_seed * 8 + vuelta * 4 + seat))
            g = play_game(policies, game_seed, mejor_de, senas, p_pillar)
            manos += g["manos"]
            tantos_a += g["tantos"][vuelta]
            tantos_b += g["tantos"][1 - vuelta]
            if g["ganador"] == vuelta:
                victorias += 1
                score += 1
        scores.append(score)
    n = len(scores)
    m = sum(scores) / n
    var = sum((x - m) ** 2 for x in scores) / max(n - 1, 1)
    return {
        "win_rate": victorias / (2 * n),
        "ci95": 1.96 * math.sqrt(var / n) / 2,
        "parejas": n,
        "partidas": 2 * n,
        "manos": manos,
        "tantos_por_mano": (tantos_a - tantos_b) / max(manos, 1),
        "segundos": time.perf_counter() - t0,
    }
