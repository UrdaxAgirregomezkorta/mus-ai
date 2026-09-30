"""Tests de los bots de referencia y de la evaluación duplicada desde Python."""
import mus_engine as me
from musai.eval.duplicate import duplicate_match, rust_bot


def test_bot_action_es_legal():
    for seed in range(20):
        s = me.MusState(3, seed=seed)
        while not s.is_terminal:
            a = me.bot_action(s, "heuristico", seed)
            assert a in s.legal_actions()
            s.apply(a)


def test_rust_heuristico_gana_al_aleatorio():
    r = me.duplicate_match("heuristico", "aleatorio", n_parejas=300, seed=3)
    assert r["win_rate"] - r["ci95"] > 0.8


def test_harness_python_coincide_con_rust():
    """El arnés en Python (para la red) mide lo mismo que el de Rust (para los bots)."""
    py = duplicate_match(rust_bot("heuristico"), rust_bot("aleatorio"), n_parejas=150, seed=5)
    rs = me.duplicate_match("heuristico", "aleatorio", n_parejas=3000, seed=5)
    assert abs(py["win_rate"] - rs["win_rate"]) < py["ci95"] + rs["ci95"] + 0.03
