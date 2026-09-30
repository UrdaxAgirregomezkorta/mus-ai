"""Tests de la observación expuesta a Python (la prueba de no-fuga completa está en Rust:
engine/src/obs.rs::obs_no_filtra_informacion_oculta)."""
import random

import mus_engine as me


def test_forma_y_rango():
    assert me.OBS_DIM == sum(n for _, n in me.OBS_LAYOUT)
    rng = random.Random(0)
    for seed in range(30):
        s = me.MusState(3, seed=seed)
        while not s.is_terminal:
            for seat in range(4):
                o = s.observation(seat)
                assert len(o["flat"]) == me.OBS_DIM
                assert len(o["tokens"]) == me.MAX_TOKENS
                assert all(len(t) == me.TOKEN_DIM for t in o["tokens"])
                assert 0 <= o["n_tokens"] <= me.MAX_TOKENS
                assert all(0.0 <= x <= 1.0 for x in o["flat"])
                assert o["hand_class"] == s.hand_class(seat)
            s.apply(rng.choice(s.legal_actions()))


def test_cada_asiento_ve_cosas_distintas():
    s = me.MusState(3, seed=7)
    vistas = {tuple(s.observation(seat)["flat"]) for seat in range(4)}
    assert len(vistas) == 4
