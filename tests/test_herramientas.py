"""Liga, gráficas y análisis de estilo."""
import os
import subprocess
import sys

import torch

from musai.agent.net import MusNet
from musai.train.estilo import analizar, informe
from musai.train.grafica import generar


def test_liga_guarda_versiones_y_juega_contra_ellas(tmp_path):
    out = tmp_path / "liga"
    cmd = [sys.executable, "-m", "musai.train.ppo", "--out", str(out), "--envs", "8", "--batch", "512",
           "--minibatch", "256", "--epochs", "1", "--iters", "4", "--bc-iters", "1", "--actores", "0",
           "--pool", "pasado:1", "--snapshot-every", "2", "--eval-every", "2", "--eval-pairs", "5"]
    r = subprocess.run(cmd, check=True, capture_output=True, text=True, errors="replace")
    versiones = sorted(os.listdir(out / "historia"))
    assert versiones == ["it_000001.pt", "it_000002.pt", "it_000004.pt"], versiones
    assert "liga it_" in r.stdout
    assert (out / "grafica.html").exists()
    from musai.train.evaluate import load_net
    assert load_net(str(out / "historia" / "it_000004.pt")).obs_dim == load_net(str(out / "ultimo.pt")).obs_dim


def test_liga_con_actores(tmp_path):
    out = tmp_path / "liga2"
    cmd = [sys.executable, "-m", "musai.train.ppo", "--out", str(out), "--envs", "8", "--batch", "512",
           "--minibatch", "256", "--epochs", "1", "--iters", "3", "--bc-iters", "1", "--actores", "2",
           "--pool", "pasado:1", "--snapshot-every", "1", "--eval-every", "0"]
    subprocess.run(cmd, check=True, capture_output=True, text=True, errors="replace")
    assert torch.load(out / "ultimo.pt", weights_only=False)["iter"] == 3


def test_grafica_sin_datos_y_con_datos(tmp_path):
    assert os.path.exists(generar(str(tmp_path)))  # sin log: página vacía pero válida
    (tmp_path / "log.csv").write_text(
        "iter,minutos,decisiones,partidas,dec_por_s,loss_pi,loss_v,entropia,kl_iman,kl_aprox,"
        "eval_heur,eval_heur_ci,eval_alea,eval_alea_ci\n"
        "1,0.1,1000,10,500,0,1,1.3,0,0,,,,\n"
        "2,0.2,2000,20,600,0,0.9,1.2,0,0,0.42,0.03,0.9,0.02\n"
        "2,0.2,2000,20,600,0,0.9,1.2,0,0,0.45,0.03,0.9,0.02\n", encoding="utf-8")
    html = open(generar(str(tmp_path)), encoding="utf-8").read()
    assert "45,0 %" in html and "<svg" in html


def test_estilo():
    r = analizar(MusNet(), n_parejas=10)
    assert r["decisiones"] > 100 and 0 <= r["coincide"] <= 1
    assert "mus o corte" in informe(r)
