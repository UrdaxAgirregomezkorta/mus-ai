"""Test diferencial: mus_engine (Rust) frente a musarena (referencia en Python).

Ambos motores reciben exactamente el mismo azar: se juega primero en musarena, se lee qué
cartas se repartieron o robaron y se inyectan en Rust (`force_deal` / `force_draws`) antes de
aplicar la misma acción. Tras cada paso se compara el estado observable completo:
fase, turno, mano, mano corrida, marcador, vacas, lance, cartas de los 4 asientos, el conjunto
exacto de acciones legales y, al cerrar cada mano, la lista de cobros (pareja, tantos, lance).

Uso:
    pytest tests/test_diff_musarena.py -q
    python tests/test_diff_musarena.py --games 5000 --mejor-de 3
"""
from __future__ import annotations

import argparse
import random
import time

import mus_engine as me
from musarena.actions import (
    Descarte,
    Envido,
    Mus,
    NoHayMus,
    NoQuiero,
    Ordago,
    Paso,
    Quiero,
    Reenvido,
)
from musarena.cards import NUMEROS, Palo
from musarena.engine import apply, legal_actions, nueva_partida
from musarena.state import Fase

PALOS = list(Palo)


def cid(c) -> int:
    return PALOS.index(c.palo) * 10 + NUMEROS.index(c.numero)


def aid(a, hand) -> int:
    if isinstance(a, Mus):
        return 0
    if isinstance(a, NoHayMus):
        return 1
    if isinstance(a, Descarte):
        return 1 + sum(1 << i for i, c in enumerate(hand) if c in a.cartas)
    if isinstance(a, Paso):
        return 17
    if isinstance(a, Envido):
        return 16 + a.tantos
    if isinstance(a, Reenvido):
        return 55 + a.tantos
    if isinstance(a, Ordago):
        return 96
    if isinstance(a, Quiero):
        return 97
    if isinstance(a, NoQuiero):
        return 98
    raise TypeError(a)


def pick(legal, rng: random.Random):
    """Mezcla de política sesgada (partidas realistas) y uniforme (cubrir los extremos)."""
    if rng.random() < 0.15:
        return rng.choice(legal)
    kinds: dict[type, list] = {}
    for a in legal:
        kinds.setdefault(type(a), []).append(a)
    weights = {Mus: 6, NoHayMus: 4, Descarte: 1, Paso: 11, Envido: 7, Ordago: 0.6,
               Quiero: 8, NoQuiero: 8, Reenvido: 2.5}
    types = list(kinds)
    t = rng.choices(types, [weights[k] for k in types])[0]
    opts = kinds[t]
    if t is Envido and rng.random() < 0.8:
        small = [a for a in opts if a.tantos <= 5]
        return rng.choice(small or opts)
    return rng.choice(opts)


def compare(ms, rs, ctx: str) -> None:
    def check(name, a, b):
        if a != b:
            raise AssertionError(f"{ctx}: {name} difiere\n  musarena: {a}\n  rust:     {b}")

    check("fase", ms.fase.value, rs.fase)
    check("turno", ms.turno, rs.turno)
    check("mano", ms.mano, rs.mano)
    check("corrida", ms.corrida, rs.corrida)
    check("numero_mano", ms.numero_mano, rs.numero_mano)
    check("tantos", tuple(ms.tantos), tuple(rs.tantos))
    check("vacas", tuple(ms.vacas), tuple(rs.vacas))
    check("ganador", ms.ganador, rs.ganador)
    check("lance", ms.lance.value if ms.lance else None, rs.lance)
    if ms.fase is not Fase.FIN:
        check("cartas", [[cid(c) for c in h] for h in ms.cartas], rs.cartas)
        hand = ms.cartas[ms.turno]
        check("legales", sorted(aid(a, hand) for a in legal_actions(ms)), sorted(rs.legal_actions()))


def play_game(seed: int, mejor_de: int = 3) -> tuple[int, int]:
    rng = random.Random(seed * 7919 + 1)
    ms = nueva_partida(mejor_de=mejor_de, seed=seed)
    rs = me.MusState(mejor_de, seed=seed, mano=ms.mano, corrida=ms.corrida,
                     deal=[[cid(c) for c in h] for h in ms.cartas], senas=False)
    compare(ms, rs, f"seed={seed} inicio")
    steps = 0
    while ms.fase is not Fase.FIN:
        seat = ms.turno
        hand_before = list(ms.cartas[seat])
        n_hands = len(ms.manos_jugadas)
        a = pick(legal_actions(ms), rng)
        a_id = aid(a, hand_before)
        ms = apply(ms, a)

        # Inyectar en Rust el azar que acaba de ocurrir en musarena
        if isinstance(a, Descarte):
            kept = [c for c in hand_before if c not in a.cartas]
            drawn = [c for c in ms.cartas[seat] if c not in kept]
            rs.force_draws([cid(c) for c in drawn])
        if len(ms.manos_jugadas) > n_hands and ms.fase is not Fase.FIN:
            rs.force_deal([[cid(c) for c in h] for h in ms.cartas])

        rs.apply(a_id)
        steps += 1
        ctx = f"seed={seed} paso={steps} acción={a} (id {a_id})"
        if len(ms.manos_jugadas) > n_hands:
            cobros = [(c.pareja, c.tantos, c.lance.value) for c in ms.manos_jugadas[-1].cobros]
            if cobros != rs.ultima_mano_cobros:
                raise AssertionError(f"{ctx}: cobros difieren\n  musarena: {cobros}\n"
                                     f"  rust:     {rs.ultima_mano_cobros}")
        compare(ms, rs, ctx)
    return steps, len(ms.manos_jugadas)


def run(n_games: int, start_seed: int = 0, mejor_de: int = 3) -> dict:
    t = time.perf_counter()
    steps = hands = 0
    for seed in range(start_seed, start_seed + n_games):
        s, h = play_game(seed, mejor_de)
        steps += s
        hands += h
    return {"partidas": n_games, "manos": hands, "decisiones": steps,
            "segundos": round(time.perf_counter() - t, 1)}


# ------------------------------------------------------------------ pytest

def test_diferencial_mejor_de_3():
    run(150, start_seed=0, mejor_de=3)


def test_diferencial_mejor_de_5():
    run(50, start_seed=10_000, mejor_de=5)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mejor-de", type=int, default=3)
    args = ap.parse_args()
    print(run(args.games, args.seed, args.mejor_de))
