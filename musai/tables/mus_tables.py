"""
mus_tables.py — Abstracción sin pérdida de manos y tablas combinatorias del Mus (8 reyes / 8 ases).

En el Mus los palos no influyen en ningún lance, así que una mano de 4 cartas equivale
a un multiconjunto de 8 rangos efectivos:

    índice: 0   1  2  3  4  5  6  7
    rango : A   4  5  6  7  S  C  R      (los doses cuentan como ases, los treses como reyes)
    copias: 8   4  4  4  4  4  4  8      -> 40 cartas

Número de clases de mano = C(8+4-1, 4) = 330. Ese es el "vocabulario" de cartas del agente.

Genera:
  - hands.npy         (330, 8)  conteos por rango de cada clase
  - hand_table.csv    features + clave de fuerza por lance + prob. a priori de cada clase
  - equity_seat.csv   P(ganar cada lance | mi clase, mi asiento) sin mus, por Monte Carlo

Uso:  python mus_tables.py --samples 20000
"""
from __future__ import annotations

import argparse
import itertools
import math

import numpy as np

RANKS = ["A", "4", "5", "6", "7", "S", "C", "R"]
COPIES = np.array([8, 4, 4, 4, 4, 4, 4, 8])
POINTS = np.array([1, 4, 5, 6, 7, 10, 10, 10])  # valor para juego / punto
JUEGO_ORDER = [31, 32, 40, 37, 36, 35, 34, 33]    # de mejor a peor
PARES_PAYOUT = {0: 0, 1: 1, 2: 2, 3: 3}           # nada / pareja / medias / duples


# ---------------------------------------------------------------- clases de mano
def enumerate_hands() -> np.ndarray:
    hands = []
    for combo in itertools.combinations_with_replacement(range(8), 4):
        c = np.bincount(combo, minlength=8)
        if np.all(c <= COPIES):
            hands.append(c)
    return np.array(hands, dtype=np.int8)


def prior_prob(counts: np.ndarray) -> float:
    num = math.prod(math.comb(int(COPIES[r]), int(counts[r])) for r in range(8))
    return num / math.comb(40, 4)


# ---------------------------------------------------------------- claves de fuerza
# Clave entera: mayor = mejor. Empates se resuelven fuera, a favor de quien esté más cerca de mano.
def grande_key(c: np.ndarray) -> int:
    ranks_desc = sorted(np.repeat(np.arange(8), c), reverse=True)
    return int("".join(str(r) for r in ranks_desc))


def chica_key(c: np.ndarray) -> int:
    ranks_asc = sorted(np.repeat(np.arange(8), c))
    return -int("".join(str(r) for r in ranks_asc))


def pares_info(c: np.ndarray) -> tuple[int, int]:
    """Devuelve (tipo, clave). tipo: 0 nada, 1 pareja, 2 medias, 3 duples."""
    if c.max() == 4:                               # cuatro iguales = duples de ese rango
        r = int(np.argmax(c))
        return 3, 300 + r * 8 + r
    pairs = sorted([r for r in range(8) if c[r] == 2], reverse=True)
    if len(pairs) == 2:
        return 3, 300 + pairs[0] * 8 + pairs[1]
    if c.max() == 3:
        return 2, 200 + int(np.argmax(c))
    if len(pairs) == 1:
        return 1, 100 + pairs[0]
    return 0, 0


def juego_info(c: np.ndarray) -> tuple[int, bool, int]:
    """Devuelve (suma, tiene_juego, clave juego-o-punto). Juego siempre > punto."""
    s = int((c * POINTS).sum())
    if s >= 31:
        return s, True, 1000 - JUEGO_ORDER.index(s)
    return s, False, s                              # punto: más cerca de 30 = mejor


def build_hand_table(hands: np.ndarray) -> dict[str, np.ndarray]:
    t = {k: [] for k in ["grande", "chica", "pares_tipo", "pares", "suma", "juego", "jp", "prior"]}
    for c in hands:
        t["grande"].append(grande_key(c))
        t["chica"].append(chica_key(c))
        pt, pk = pares_info(c)
        t["pares_tipo"].append(pt)
        t["pares"].append(pk)
        s, j, jp = juego_info(c)
        t["suma"].append(s)
        t["juego"].append(j)
        t["jp"].append(jp)
        t["prior"].append(prior_prob(c))
    out = {k: np.array(v) for k, v in t.items()}
    # Las claves de grande/chica se re-rankean a enteros densos para comparar rápido
    for k in ("grande", "chica"):
        out[k] = np.unique(out[k], return_inverse=True)[1]
    return out


# ---------------------------------------------------------------- equity por Monte Carlo
def team_wins(keys: np.ndarray, eligible: np.ndarray | None = None) -> np.ndarray:
    """keys: (N, 4) en orden de asiento (0 = mano). Devuelve el asiento ganador (N,),
    -1 si no hay elegibles. Empate -> gana el asiento más cercano a mano (argmax toma el primero)."""
    k = keys.astype(np.int64).copy()
    if eligible is not None:
        k = np.where(eligible, k, np.iinfo(np.int64).min)
    winner = np.argmax(k, axis=1)
    if eligible is not None:
        winner = np.where(eligible.any(axis=1), winner, -1)
    return winner


def equity_tables(hands: np.ndarray, tab: dict, n: int, seed: int = 0) -> np.ndarray:
    """P(mi pareja gana el lance | mi clase, mi asiento), reparto aleatorio sin mus.
    Salida (330, 4 asientos, 6): grande, chica, pares, juego_o_punto, P(hay pares en la mesa),
    P(alguien tiene juego)."""
    rng = np.random.default_rng(seed)
    index = {tuple(h): i for i, h in enumerate(hands)}
    lookup = np.full((5,) * 8, -1, dtype=np.int32)  # conteo -> id de clase
    for h, i in index.items():
        lookup[h] = i

    G, Ch, P, PT, JP, J = (tab[k] for k in ("grande", "chica", "pares", "pares_tipo", "jp", "juego"))
    out = np.zeros((len(hands), 4, 6))

    for hid, c in enumerate(hands):
        rest = np.repeat(np.arange(8), COPIES - c)                    # 36 cartas restantes
        perm = np.argsort(rng.random((n, rest.size)), axis=1)[:, :12]
        others = rest[perm].reshape(n, 3, 4)
        oc = np.stack([(others == r).sum(axis=2) for r in range(8)], axis=2)   # (n,3,8)
        oid = lookup[tuple(oc[..., r] for r in range(8))]                      # (n,3)

        for seat in range(4):
            ids = np.empty((n, 4), dtype=np.int32)
            other_seats = [s for s in range(4) if s != seat]
            ids[:, seat] = hid
            ids[:, other_seats] = oid
            my_team = seat % 2

            w = team_wins(G[ids]);  out[hid, seat, 0] = np.mean(w % 2 == my_team)
            w = team_wins(Ch[ids]); out[hid, seat, 1] = np.mean(w % 2 == my_team)
            has_p = PT[ids] > 0
            w = team_wins(P[ids], has_p)
            out[hid, seat, 2] = np.mean((w >= 0) & (w % 2 == my_team))
            out[hid, seat, 4] = np.mean(has_p.any(axis=1))
            w = team_wins(JP[ids]); out[hid, seat, 3] = np.mean(w % 2 == my_team)
            out[hid, seat, 5] = np.mean(J[ids].any(axis=1))
    return out


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=20000)
    args = ap.parse_args()

    hands = enumerate_hands()
    tab = build_hand_table(hands)
    assert len(hands) == 330, len(hands)
    assert abs(tab["prior"].sum() - 1.0) < 1e-12
    np.save("hands.npy", hands)

    names = ["".join(RANKS[r] * int(k) for r in range(7, -1, -1) for k in [c[r]]) for c in hands]
    with open("hand_table.csv", "w") as f:
        f.write("id,mano,grande_rank,chica_rank,pares_tipo,pares_key,suma,juego,jp_key,prior\n")
        for i, nm in enumerate(names):
            f.write(f"{i},{nm},{tab['grande'][i]},{tab['chica'][i]},{tab['pares_tipo'][i]},"
                    f"{tab['pares'][i]},{tab['suma'][i]},{int(tab['juego'][i])},{tab['jp'][i]},"
                    f"{tab['prior'][i]:.8f}\n")

    eq = equity_tables(hands, tab, args.samples)
    cols = ["p_grande", "p_chica", "p_pares", "p_juego_punto", "p_hay_pares", "p_hay_juego"]
    with open("equity_seat.csv", "w") as f:
        f.write("id,mano,asiento," + ",".join(cols) + "\n")
        for i, nm in enumerate(names):
            for s in range(4):
                f.write(f"{i},{nm},{s}," + ",".join(f"{x:.4f}" for x in eq[i, s]) + "\n")

    # Chequeos de cordura rápidos
    w = tab["prior"]
    print(f"clases de mano: {len(hands)}")
    print(f"P(tener pares)  = {w[tab['pares_tipo'] > 0].sum():.4f}")
    print(f"P(tener juego)  = {w[tab['juego']].sum():.4f}")
    print(f"P(31)           = {w[tab['suma'] == 31].sum():.4f}")
    rrrr = names.index("RRRR")
    print(f"RRRR mano -> {dict(zip(cols, eq[rrrr, 0].round(3)))}")
    # Consistencia: la suma ponderada de P(ganar grande) sobre los 4 asientos debe ~ 0.5 por pareja
    print(f"media P(grande) pareja mano = {(eq[:, 0, 0] * w).sum():.4f}  (≈ ventaja de ser mano)")


if __name__ == "__main__":
    main()
