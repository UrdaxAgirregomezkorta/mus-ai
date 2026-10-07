"""Entrenamiento por self-play: PPO con regularización hacia un "imán" (estilo MMD / R-NaD).

- Juegan `--envs` partidas en paralelo (VecEnv en Rust) en cada uno de `--actores` procesos
  (por defecto, con GPU: núcleos físicos − 1, máx. 8; sin GPU: 0 = todo en el proceso principal). Cada partida nueva elige rival del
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
    python -m musai.train.ppo --out runs/prueba --bc-iters 30 --minutes 30
    python -m musai.train.ppo --out runs/prueba --resume runs/prueba/ultimo.pt --hours 8
"""
from __future__ import annotations

import argparse
import sys
import copy
import gc
import csv
import json
import os
import signal
import time

import numpy as np
import torch
import torch.nn.functional as F

import mus_engine as me

from musai.agent.net import MusNet, NetConfig, n_params
from musai.train.evaluate import evaluate
from musai.train.grafica import generar as generar_grafica
from musai.train.rollout import ActorPool, Collector, Tr, gae  # noqa: F401 (Tr y gae se reexportan)


def to_device(arr: dict, device) -> dict:
    return {k: torch.from_numpy(v).to(device) for k, v in arr.items()}


def _salida_segura():
    """En Windows, si la salida va a un archivo o tubería se usa cp1252; un carácter que no
    exista ahí no debe tumbar un entrenamiento de horas: se sustituye por '?'."""
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def physical_cores() -> int:
    """Núcleos físicos (los hilos SMT apenas ayudan a los actores). Sin psutil, se asume SMT."""
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n:
            return n
    except ImportError:
        pass
    return max((os.cpu_count() or 2) // 2, 1)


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
    ap.add_argument("--envs", type=int, default=64, help="partidas en paralelo por actor")
    ap.add_argument("--actores", type=int, default=-1,
                    help="procesos que juegan en paralelo (-1 = auto: núcleos físicos - 1 con GPU; 0 = en el proceso principal)")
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
    ap.add_argument("--pool", default="self:0.4,pasado:0.3,heuristico:0.2,aleatorio:0.1",
                    help="rivales: self (contra sí misma), pasado (versiones antiguas), bots de Rust")
    ap.add_argument("--snapshot-every", type=int, default=100,
                    help="cada cuántas iteraciones se guarda una versión para la liga")
    ap.add_argument("--senas", type=int, default=1)
    ap.add_argument("--p-pillar", type=float, default=0.2)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-pairs", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--threads", type=int, default=0, help="hilos de PyTorch en CPU (0 = auto)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    _salida_segura()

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
        net_cfg = NetConfig.from_dict(ck["net_cfg"])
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

    # --- quién juega las partidas ---------------------------------------------------------
    n_act = args.actores
    if n_act < 0:
        n_act = min(max(physical_cores() - 1, 1), 8) if device == "cuda" else 0
    col_kw = dict(n_envs=args.envs, pool=parse_pool(args.pool), seed=args.seed * 7919 + start_iter,
                  senas=bool(args.senas), p_pillar=args.p_pillar, gamma=args.gamma, lam=args.lam)
    if n_act > 0:
        actors = ActorPool(n_act, net_cfg=net_cfg.to_dict(), **col_kw)
        collector = None
    else:
        actors = None
        collector = Collector(device=device, **col_kw)
    print(f"actores: {n_act or 'ninguno (todo en el proceso principal)'} · partidas en paralelo: "
          f"{args.envs * max(n_act, 1)}", flush=True)
    t0 = time.time()
    it = start_iter

    # --- liga: versiones antiguas guardadas en <out>/historia ---------------------------------
    hist_dir = os.path.join(args.out, "historia")
    os.makedirs(hist_dir, exist_ok=True)
    liga_rng = np.random.default_rng(args.seed + 977 + start_iter)

    def versiones() -> list[str]:
        return sorted(f for f in os.listdir(hist_dir) if f.endswith(".pt"))

    def elegir_rival() -> tuple[dict | None, str]:
        """Mitad de las veces una de las 3 más recientes, mitad cualquiera (evita olvidar)."""
        vs = versiones()
        if not vs:
            return None, "-"
        pool_v = vs[-3:] if liga_rng.random() < 0.5 else vs
        f = pool_v[int(liga_rng.integers(len(pool_v)))]
        state = torch.load(os.path.join(hist_dir, f), map_location="cpu", weights_only=True)
        return state, f[:-3]

    def guardar_version():
        torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()},
                   os.path.join(hist_dir, f"it_{it:06d}.pt"))

    rival_net_local = None
    if not actors:
        rival_net_local = MusNet(net_cfg).to(device)
        rival_net_local.eval()

    def save(tag="ultimo"):
        torch.save({"model": net.state_dict(), "magnet": magnet.state_dict(), "opt": opt.state_dict(),
                    "iter": it, "decisions": decisions, "games": games, "net_cfg": net_cfg.to_dict(),
                    "best_eval": best, "args": vars(args)}, os.path.join(args.out, f"{tag}.pt"))

    stop = {"flag": False}

    def _sigint(sig, frame):
        if stop["flag"]:
            raise KeyboardInterrupt
        stop["flag"] = True
        print("Ctrl+C: termino esta iteración, guardo y salgo (otro Ctrl+C para salir ya)", flush=True)

    signal.signal(signal.SIGINT, _sigint)
    sin_memoria = 0
    try:
        while True:
            try:
                bc = it < args.bc_iters
                # ---------------- recoger experiencia hasta tener `batch` decisiones de partidas acabadas
                t_col = time.time()
                rival_state, rival_nombre = elegir_rival()
                if actors:
                    arr, steps_col, g = actors.collect(net, args.batch, bc, args.bc_mix, args.seed + it,
                                                       rival_state)
                else:
                    rn = None
                    if rival_state is not None:
                        rival_net_local.load_state_dict(rival_state)
                        rn = rival_net_local
                    arr, steps_col, g = collector.collect(net, args.batch, bc, args.bc_mix, args.seed + it, rn)
                games += g
                decisions += steps_col
                t_jugar = time.time() - t_col
                dps = steps_col / t_jugar
                t_upd = time.time()

                # ---------------- actualización PPO
                net.train()
                D = to_device(arr, device)
                # normalizar las ventajas sobre todo el lote (no por minilote: uno de 1 elemento daría NaN)
                D["adv"] = (D["adv"] - D["adv"].mean()) / (D["adv"].std() + 1e-8)
                N = D["action"].shape[0]
                n_mb = max(1, round(N / args.minibatch))
                skipped = 0
                sums = {"pi": 0.0, "v": 0.0, "ent": 0.0, "klm": 0.0, "kla": 0.0, "acc": 0.0, "n": 0}
                for _ in range(args.epochs):
                    perm = torch.randperm(N, device=device)
                    for idx in perm.tensor_split(n_mb):  # minilotes de tamaño casi igual
                        ntok = D["ntok"][idx]
                        L = max(int(ntok.max()), 1)
                        mb = {k: D[k][idx] for k in ("obs", "hand", "oracle", "mask", "action", "teacher",
                                                     "logp", "adv", "ret")}
                        mb["tokens"] = D["tokens"][idx, :L].float()
                        mb["ntok"] = ntok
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
                del D
                if device == "cuda":
                    torch.cuda.synchronize()
                t_aprender = time.time() - t_upd
            except (MemoryError, torch.cuda.OutOfMemoryError) as e:
                # Falta de memoria (RAM o tarjeta): no tirar horas de entrenamiento. Se libera
                # lo posible, se espera un poco y se repite la iteración; si pasa muchas veces
                # seguidas, se guarda y se sale.
                arr = D = None
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
                sin_memoria += 1
                print(f"aviso: sin memoria en la iteración {it + 1} ({e}); intento {sin_memoria} de 5", flush=True)
                if sin_memoria >= 5 or stop["flag"]:
                    save()
                    print("demasiados fallos de memoria seguidos: guardado en ultimo.pt. Cierra programas "
                          "(navegador...) y reanuda con --resume, o baja --batch.", flush=True)
                    break
                time.sleep(30)
                continue
            sin_memoria = 0
            it += 1
            k = max(sums["n"], 1)
            if skipped:
                print(f"aviso: {skipped} minilotes con pérdida no finita descartados", flush=True)
            if not all(torch.isfinite(p).all() for p in net.parameters()):
                raise RuntimeError("pesos no finitos: reanuda desde el último checkpoint")
            if (not bc and args.snapshot_every and it % args.snapshot_every == 0) or it == args.bc_iters:
                guardar_version()  # nueva versión para la liga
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
                    f"{dps:,.0f} dec/s · jugar {t_jugar:.1f}s aprender {t_aprender:.1f}s · pi {sums['pi']/k:+.3f} v {sums['v']/k:.3f} "
                    + (f"acierto {100*sums['acc']/k:.1f}%" if bc else
                     f"ent {sums['ent']/k:.2f} kl_imán {sums['klm']/k:.3f} kl {sums['kla']/k:.4f}"))
            if "pasado" in args.pool:
                line += f" · liga {rival_nombre}"
            if ev:
                line += (f" · EVAL heurístico {100*ev['heuristico']['win_rate']:.1f}%±{100*ev['heuristico']['ci95']:.1f}"
                         f" aleatorio {100*ev['aleatorio']['win_rate']:.1f}%±{100*ev['aleatorio']['ci95']:.1f}")
            print(line, flush=True)
            log.writerow([it, round(minutes, 2), decisions, games, round(dps), sums["pi"]/k, sums["v"]/k,
                          sums["ent"]/k, sums["klm"]/k, sums["kla"]/k,
                          ev.get("heuristico", {}).get("win_rate", ""), ev.get("heuristico", {}).get("ci95", ""),
                          ev.get("aleatorio", {}).get("win_rate", ""), ev.get("aleatorio", {}).get("ci95", "")])
            log_f.flush()
            if ev:
                try:
                    generar_grafica(args.out)  # <out>/grafica.html
                except Exception as e:  # una gráfica nunca debe parar el entrenamiento
                    print(f"aviso: no se pudo generar la gráfica ({e})", flush=True)
            if ev and not bc and ev["heuristico"]["win_rate"] > best:
                best = ev["heuristico"]["win_rate"]
                save("mejor")  # el mejor cerebro según la evaluación contra el heurístico
                print(f"  nuevo mejor: {100 * best:.1f}% contra el heurístico -> mejor.pt", flush=True)
            if it % args.save_every == 0:
                save()

            done = (args.iters is not None and it - start_iter >= args.iters) or \
                   (limit_s is not None and time.time() - t0 >= limit_s) or stop["flag"]
            if done:
                save()
                print(f"fin: {it} iteraciones, {decisions:,} decisiones, {games:,} partidas. "
                      f"Checkpoint en {os.path.join(args.out, 'ultimo.pt')}")
                break
    finally:
        if actors:
            actors.close()
        log_f.close()


if __name__ == "__main__":
    main()
