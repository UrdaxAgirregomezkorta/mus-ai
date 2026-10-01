"""Entrenamiento por self-play: PPO con regularización hacia un "imán" (estilo MMD / R-NaD).

- Juegan `--envs` partidas en paralelo (VecEnv en Rust). Cada partida nueva elige rival del
  `--pool`: "self" (los 4 asientos son la red) o un bot de Rust (la red juega una pareja).
- Las decisiones de cada asiento forman una cadena; cuando acaba la partida se calcula la
  ventaja (GAE) de cada cadena y pasa al lote de entrenamiento. Las partidas a medias siguen en
  la siguiente iteración.
- Pérdida: PPO recortado + valor + entropía + `kl_coef` · KL(π ‖ π_imán). El imán es una copia
  congelada de la red que se renueva cada `--magnet-every` iteraciones.
- El crítico ve las manos de los otros tres (solo para aprender; la política nunca las ve).
- Arranque por imitación (`--bc-iters`): las primeras iteraciones la red aprende a imitar al
  heurístico (acción del "maestro" calculada en Rust para cada estado) y su crítico aprende de
  esas partidas; con `--bc-mix` una parte de las jugadas las hace la propia red (estilo DAgger).
  Al terminar la imitación, el imán pasa a ser esa red: el PPO mejora a partir de ella.
- Guarda checkpoints (`ultimo.pt`, y `mejor.pt` con la mejor evaluación contra el heurístico)
  y se puede reanudar con `--resume`. Ctrl+C termina la iteración en curso y guarda.

Ejemplos:
    python -m musai.train.ppo --out runs/prueba --minutes 30
    python -m musai.train.ppo --out runs/prueba --resume runs/prueba/ultimo.pt --hours 8
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import signal
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

import mus_engine as me

from musai.agent.net import MusNet, NetConfig, n_params
from musai.agent.policy import act, batch_from_rust, to_tensors
from musai.train.evaluate import evaluate


@dataclass
class Tr:
    obs: np.ndarray
    tokens: np.ndarray  # float16, recortado a ntok filas
    ntok: int
    hand: int
    oracle: np.ndarray
    mask: np.ndarray
    action: int
    logp: float
    value: float
    reward: float = 0.0
    teacher: int = -1


def gae(chain: list[Tr], gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    T = len(chain)
    adv = np.zeros(T, np.float32)
    last = 0.0
    for t in reversed(range(T)):
        v_next = chain[t + 1].value if t + 1 < T else 0.0  # fin de partida: valor 0
        delta = chain[t].reward + gamma * v_next - chain[t].value
        last = delta + gamma * lam * last
        adv[t] = last
    ret = adv + np.array([c.value for c in chain], np.float32)
    return adv, ret


def make_minibatch(data: list[Tr], idx: np.ndarray, adv: np.ndarray, ret: np.ndarray, device):
    L = max(max(data[i].ntok for i in idx), 1)
    tokens = np.zeros((len(idx), L, me.TOKEN_DIM), np.float32)
    for k, i in enumerate(idx):
        n = data[i].ntok
        if n:
            tokens[k, :n] = data[i].tokens
    st = lambda f, dt: torch.from_numpy(np.array([f(data[i]) for i in idx], dtype=dt)).to(device)
    return {
        "obs": torch.from_numpy(np.stack([data[i].obs for i in idx])).to(device),
        "tokens": torch.from_numpy(tokens).to(device),
        "ntok": st(lambda d: d.ntok, np.int64),
        "hand": st(lambda d: d.hand, np.int64),
        "oracle": torch.from_numpy(np.stack([data[i].oracle for i in idx])).to(device),
        "mask": torch.from_numpy(np.stack([data[i].mask for i in idx])).to(device),
        "action": st(lambda d: d.action, np.int64),
        "teacher": st(lambda d: d.teacher, np.int64),
        "logp": st(lambda d: d.logp, np.float32),
        "adv": torch.from_numpy(adv[idx]).to(device),
        "ret": torch.from_numpy(ret[idx]).to(device),
    }


def parse_pool(s: str) -> list[tuple[str, float]]:
    out = []
    for part in s.split(","):
        name, w = part.split(":")
        out.append((name.strip(), float(w)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/prueba")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--minutes", type=float, default=None)
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16384, help="decisiones por actualización")
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--ent-coef", type=float, default=0.003)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--kl-coef", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=5.0)
    ap.add_argument("--bc-iters", type=int, default=0, help="iteraciones iniciales imitando al heurístico")
    ap.add_argument("--bc-mix", type=float, default=0.25, help="fracción de jugadas propias durante la imitación")
    ap.add_argument("--magnet-every", type=int, default=25)
    ap.add_argument("--pool", default="self:0.5,heuristico:0.35,aleatorio:0.15")
    ap.add_argument("--senas", type=int, default=1)
    ap.add_argument("--p-pillar", type=float, default=0.2)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-pairs", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--threads", type=int, default=0, help="hilos de PyTorch en CPU (0 = auto)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    limit_s = (args.minutes or 0) * 60 + (args.hours or 0) * 3600 or None

    # --- red, imán, optimizador (o reanudar) ------------------------------------------------
    start_iter, decisions, games, best = 0, 0, 0, -1.0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        net_cfg = NetConfig(**ck["net_cfg"])
    else:
        ck, net_cfg = None, NetConfig()
    net = MusNet(net_cfg).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    magnet = copy.deepcopy(net)
    if ck:
        net.load_state_dict(ck["model"])
        magnet.load_state_dict(ck["magnet"])
        opt.load_state_dict(ck["opt"])
        start_iter, decisions, games = ck["iter"], ck["decisions"], ck["games"]
        best = ck.get("best_eval", -1.0)
    for p in magnet.parameters():
        p.requires_grad_(False)

    print(f"dispositivo: {device} · hilos CPU: {torch.get_num_threads()} · parámetros: {n_params(net):,}")
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({"args": vars(args), "net": net_cfg.to_dict()}, f, indent=2)
    log_path = os.path.join(args.out, "log.csv")
    new_log = not os.path.exists(log_path)
    log_f = open(log_path, "a", newline="")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(["iter", "minutos", "decisiones", "partidas", "dec_por_s", "loss_pi", "loss_v",
                      "entropia", "kl_iman", "kl_aprox",
                      "eval_heur", "eval_heur_ci", "eval_alea", "eval_alea_ci"])

    # --- entorno --------------------------------------------------------------------------
    n = args.envs
    env = me.VecEnv(n, pool=parse_pool(args.pool), seed=args.seed * 7919 + start_iter,
                    senas=bool(args.senas), p_pillar=args.p_pillar)
    b = batch_from_rust(env.reset(), n)
    chains: list[list[list[Tr]]] = [[[] for _ in range(4)] for _ in range(n)]
    t0 = time.time()
    it = start_iter

    def save(tag="ultimo"):
        torch.save({"model": net.state_dict(), "magnet": magnet.state_dict(), "opt": opt.state_dict(),
                    "iter": it, "decisions": decisions, "games": games, "net_cfg": net_cfg.to_dict(),
                    "best_eval": best, "args": vars(args)}, os.path.join(args.out, f"{tag}.pt"))

    rng = np.random.default_rng(args.seed + start_iter)
    stop = {"flag": False}

    def _sigint(sig, frame):
        if stop["flag"]:
            raise KeyboardInterrupt
        stop["flag"] = True
        print("Ctrl+C: termino esta iteración, guardo y salgo (otro Ctrl+C para salir ya)", flush=True)

    signal.signal(signal.SIGINT, _sigint)
    while True:
        bc = it < args.bc_iters
        env.set_teacher(bc, args.seed + it)
        # ---------------- recoger experiencia hasta tener `batch` decisiones de partidas acabadas
        ready: list[Tr] = []
        adv_l, ret_l = [], []
        t_col = time.time()
        steps_col = 0
        net.eval()
        while len(ready) < args.batch:
            t = to_tensors(b, None, device)
            a, logp, v = act(net, t, sample=True, with_value=True)
            teacher = b["teacher"]
            if bc:
                propia = (rng.random(n) < args.bc_mix) | (teacher < 0)  # -1: sin maestro en este lote
                a = np.where(propia, a, teacher)
            for i in range(n):
                s = int(b["seat"][i])
                tr = Tr(b["obs"][i].copy(), b["tokens"][i, : b["ntok"][i]].astype(np.float16),
                        int(b["ntok"][i]), int(b["hand"][i]), b["oracle"][i].copy(), b["mask"][i].copy(),
                        int(a[i]), float(logp[i]), float(v[i]), teacher=int(teacher[i]))
                chains[i][s].append(tr)
            b = batch_from_rust(env.step(a.tolist()), n)
            steps_col += n
            for i in range(n):
                if b["done"][i]:
                    for s in range(4):
                        ch = chains[i][s]
                        if ch:
                            ch[-1].reward += float(b["final_rew"][i, s])
                            adv, ret = gae(ch, args.gamma, args.lam)
                            ready.extend(ch)
                            adv_l.append(adv)
                            ret_l.append(ret)
                    chains[i] = [[] for _ in range(4)]
                    games += 1
                ch = chains[i][int(b["seat"][i])]
                if ch:
                    ch[-1].reward += float(b["reward_prev"][i])
        decisions += steps_col
        dps = steps_col / (time.time() - t_col)

        # ---------------- actualización PPO
        net.train()
        adv_all = np.concatenate(adv_l)
        ret_all = np.concatenate(ret_l)
        # normalizar las ventajas sobre todo el lote (no por minilote: uno de 1 elemento daría NaN)
        adv_all = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-8)
        N = len(ready)
        n_mb = max(1, round(N / args.minibatch))
        skipped = 0
        sums = {"pi": 0.0, "v": 0.0, "ent": 0.0, "klm": 0.0, "kla": 0.0, "acc": 0.0, "n": 0}
        for _ in range(args.epochs):
            perm = np.random.permutation(N)
            for idx in np.array_split(perm, n_mb):  # minilotes de tamaño casi igual
                mb = make_minibatch(ready, idx, adv_all, ret_all, device)
                logits, value = net(mb["obs"], mb["tokens"], mb["ntok"], mb["hand"], mb["mask"], mb["oracle"])
                logp_all = F.log_softmax(logits, dim=1)
                logp = logp_all.gather(1, mb["action"].unsqueeze(1)).squeeze(1)
                p_all = logp_all.exp()
                ent = -(p_all * logp_all.masked_fill(~mb["mask"], 0.0)).sum(1).mean()
                if bc:
                    loss_pi = F.nll_loss(logp_all, mb["teacher"], ignore_index=-1)  # imitar al maestro
                    ok = mb["teacher"] >= 0
                    sums["acc"] += (logits.argmax(1)[ok] == mb["teacher"][ok]).float().mean().item()
                else:
                    ratio = (logp - mb["logp"]).exp()
                    adv = mb["adv"]
                    loss_pi = -torch.min(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv).mean()
                loss_v = F.mse_loss(value, mb["ret"])
                with torch.no_grad():
                    mlogits, _ = magnet(mb["obs"], mb["tokens"], mb["ntok"], mb["hand"], mb["mask"])
                    mlogp = F.log_softmax(mlogits, dim=1)
                kl_m = (p_all * (logp_all - mlogp).masked_fill(~mb["mask"], 0.0)).sum(1).mean()
                if bc:
                    loss = loss_pi + args.vf_coef * loss_v
                else:
                    loss = loss_pi + args.vf_coef * loss_v - args.ent_coef * ent + args.kl_coef * kl_m
                if not torch.isfinite(loss):
                    skipped += 1  # nunca aplicar un paso con NaN/inf
                    continue
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), args.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    kla = (mb["logp"] - logp).mean().item()
                sums["pi"] += loss_pi.item(); sums["v"] += loss_v.item(); sums["ent"] += ent.item()
                sums["klm"] += kl_m.item(); sums["kla"] += kla; sums["n"] += 1
        it += 1
        k = max(sums["n"], 1)
        if skipped:
            print(f"aviso: {skipped} minilotes con pérdida no finita descartados", flush=True)
        if not all(torch.isfinite(p).all() for p in net.parameters()):
            raise RuntimeError("pesos no finitos: reanuda desde el último checkpoint")
        if it % args.magnet_every == 0 or it == args.bc_iters:
            magnet.load_state_dict(net.state_dict())

        # ---------------- evaluación y registro
        minutes = (time.time() - t0) / 60
        ev = {}
        if args.eval_every and it % args.eval_every == 0:
            for rival in ("heuristico", "aleatorio"):
                ev[rival] = evaluate(net, rival, args.eval_pairs, device=device,
                                     senas=bool(args.senas), p_pillar=args.p_pillar)
        line = (f"{'IMIT' if bc else 'PPO '} it {it:5d} · {minutes:6.1f} min · {decisions:,} decisiones · {games:,} partidas · "
                f"{dps:,.0f} dec/s · pi {sums['pi']/k:+.3f} v {sums['v']/k:.3f} "
                + (f"acierto {100*sums['acc']/k:.1f}%" if bc else
                 f"ent {sums['ent']/k:.2f} kl_imán {sums['klm']/k:.3f} kl {sums['kla']/k:.4f}"))
        if ev:
            line += (f" · EVAL heurístico {100*ev['heuristico']['win_rate']:.1f}%±{100*ev['heuristico']['ci95']:.1f}"
                     f" aleatorio {100*ev['aleatorio']['win_rate']:.1f}%±{100*ev['aleatorio']['ci95']:.1f}")
        print(line, flush=True)
        log.writerow([it, round(minutes, 2), decisions, games, round(dps), sums["pi"]/k, sums["v"]/k,
                      sums["ent"]/k, sums["klm"]/k, sums["kla"]/k,
                      ev.get("heuristico", {}).get("win_rate", ""), ev.get("heuristico", {}).get("ci95", ""),
                      ev.get("aleatorio", {}).get("win_rate", ""), ev.get("aleatorio", {}).get("ci95", "")])
        log_f.flush()
        if ev and not bc and ev["heuristico"]["win_rate"] > best:
            best = ev["heuristico"]["win_rate"]
            save("mejor")  # el mejor cerebro según la evaluación contra el heurístico
            print(f"  nuevo mejor: {100 * best:.1f}% contra el heurístico → mejor.pt", flush=True)
        if it % args.save_every == 0:
            save()

        done = (args.iters is not None and it - start_iter >= args.iters) or \
               (limit_s is not None and time.time() - t0 >= limit_s) or stop["flag"]
        if done:
            save()
            print(f"fin: {it} iteraciones, {decisions:,} decisiones, {games:,} partidas. "
                  f"Checkpoint en {os.path.join(args.out, 'ultimo.pt')}")
            break
    log_f.close()


if __name__ == "__main__":
    main()
