"""Pruebas rápidas del cerebro y del entrenador (no entrenan de verdad; comprueban que todo encaja)."""
import subprocess
import sys

import numpy as np
import torch

import mus_engine as me
from musai.agent.net import MusNet
from musai.agent.policy import act, batch_from_rust, to_tensors
from musai.train.evaluate import evaluate, load_net
from musai.train.rollout import Tr, gae


def test_red_solo_elige_acciones_legales():
    n = 32
    env = me.VecEnv(n, pool=[("self", 1.0)], seed=3)
    net = MusNet()
    b = batch_from_rust(env.reset(), n)
    for _ in range(200):
        a, logp, v = act(net, to_tensors(b, None, "cpu"))
        assert b["mask"][np.arange(n), a].all()
        assert np.isfinite(logp).all() and np.isfinite(v).all()
        b = batch_from_rust(env.step(a.tolist()), n)


def test_gae_sin_descuento_suma_recompensas():
    chain = [Tr(None, None, 0, 0, None, None, 0, 0.0, value=0.0, reward=r) for r in (0.1, -0.2, 1.0)]
    adv, ret = gae(chain, gamma=1.0, lam=1.0)
    assert np.allclose(ret, [0.9, 0.8, 1.0])


def test_evaluacion_con_red_sin_entrenar():
    torch.manual_seed(0)
    r = evaluate(MusNet(), "heuristico", n_parejas=20)
    assert r["partidas"] == 40 and r["win_rate"] < 0.5


def test_entrenador_una_iteracion_y_reanudar(tmp_path):
    out = tmp_path / "run"
    base = [sys.executable, "-m", "musai.train.ppo", "--out", str(out), "--envs", "8", "--batch", "512",
            "--minibatch", "256", "--epochs", "1", "--iters", "1", "--eval-every", "1", "--eval-pairs", "5"]
    subprocess.run(base, check=True, capture_output=True)
    subprocess.run(base + ["--resume", str(out / "ultimo.pt")], check=True, capture_output=True)
    ck = torch.load(out / "ultimo.pt", weights_only=False)
    assert ck["iter"] == 2
    assert load_net(str(out / "ultimo.pt")) is not None


def test_entrenador_con_procesos_actores(tmp_path):
    out = tmp_path / "act"
    cmd = [sys.executable, "-m", "musai.train.ppo", "--out", str(out), "--envs", "8", "--batch", "512",
           "--minibatch", "256", "--epochs", "1", "--iters", "2", "--bc-iters", "1", "--actores", "2",
           "--eval-every", "0"]
    r = subprocess.run(cmd, check=True, capture_output=True, text=True, errors="replace")
    assert "actores: 2" in r.stdout and "IMIT" in r.stdout and "PPO" in r.stdout
    assert torch.load(out / "ultimo.pt", weights_only=False)["iter"] == 2
