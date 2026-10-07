"""Recogida de experiencia: partidas en paralelo → lotes de arrays listos para el PPO.

- `Collector`: un VecEnv (n partidas) + la red decidiendo por lotes. Guarda las decisiones de
  cada asiento como una cadena; al acabar la partida calcula la ventaja (GAE) y la cadena pasa
  al lote. Las partidas a medias siguen en la siguiente llamada.
- `ActorPool`: varios procesos "actores", cada uno con su Collector y una copia de la red en CPU.
  El proceso principal (con la GPU) les manda los pesos, ellos juegan y devuelven arrays.
  Funciona en Windows (procesos `spawn`).
"""
from __future__ import annotations

import gc
import multiprocessing as mp
import signal
from dataclasses import dataclass

import numpy as np
import torch

import mus_engine as me

from musai.agent.net import MusNet, NetConfig
from musai.agent.policy import act, batch_from_rust, to_tensors

FIELDS = ("obs", "tokens", "ntok", "hand", "oracle", "mask", "action", "teacher", "logp", "adv", "ret")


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


def to_arrays(trs: list[Tr], adv: np.ndarray, ret: np.ndarray) -> dict:
    N = len(trs)
    L = max([t.ntok for t in trs] + [1])
    tokens = np.zeros((N, L, me.TOKEN_DIM), np.float16)
    for k, t in enumerate(trs):
        if t.ntok:
            tokens[k, : t.ntok] = t.tokens
    return {
        "obs": np.stack([t.obs for t in trs]).astype(np.float32),
        "tokens": tokens,
        "ntok": np.array([t.ntok for t in trs], np.int64),
        "hand": np.array([t.hand for t in trs], np.int64),
        "oracle": np.stack([t.oracle for t in trs]).astype(np.int64),
        "mask": np.stack([t.mask for t in trs]).astype(bool),
        "action": np.array([t.action for t in trs], np.int64),
        "teacher": np.array([t.teacher for t in trs], np.int64),
        "logp": np.array([t.logp for t in trs], np.float32),
        "adv": adv.astype(np.float32),
        "ret": ret.astype(np.float32),
    }


def concat(parts: list[dict]) -> dict:
    """Une los lotes de los actores. Los tokens se copian directamente en un array reservado
    una vez (sin copias intermedias rellenadas): es el array más grande del lote."""
    L = max(p["tokens"].shape[1] for p in parts)
    N = sum(p["tokens"].shape[0] for p in parts)
    out = {}
    for f in FIELDS:
        if f == "tokens":
            tok = np.zeros((N, L, parts[0]["tokens"].shape[2]), np.float16)
            o = 0
            for p in parts:
                n, l = p[f].shape[:2]
                tok[o:o + n, :l] = p[f]
                o += n
            out[f] = tok
        else:
            out[f] = np.concatenate([p[f] for p in parts])
    return out


class Collector:
    def __init__(self, n_envs: int, pool: list[tuple[str, float]], seed: int, senas: bool,
                 p_pillar: float, gamma: float, lam: float, device="cpu"):
        self.n = n_envs
        self.env = me.VecEnv(n_envs, pool=pool, seed=seed, senas=senas, p_pillar=p_pillar)
        self.b = batch_from_rust(self.env.reset(), n_envs)
        self.chains: list[list[list[Tr]]] = [[[] for _ in range(4)] for _ in range(n_envs)]
        self.gamma, self.lam, self.device = gamma, lam, device
        self.rng = np.random.default_rng(seed)

    def collect(self, net: MusNet, target: int, bc: bool = False, bc_mix: float = 0.25,
                teacher_seed: int = 0, rival_net: MusNet | None = None) -> tuple[dict, int, int]:
        """Juega hasta tener `target` decisiones de partidas acabadas.
        En las partidas contra "pasado", los rivales juegan con `rival_net` (una versión antigua;
        si no hay, con la red actual) y sus decisiones no se guardan como experiencia.
        Devuelve (arrays, decisiones del que aprende, partidas acabadas)."""
        n, b = self.n, self.b
        self.env.set_teacher(bc, teacher_seed)
        ready: list[Tr] = []
        adv_l, ret_l = [], []
        steps = games = 0
        net.eval()
        while len(ready) < target:
            t = to_tensors(b, None, self.device)
            a, logp, v = act(net, t, sample=True, with_value=True)
            rival = b["rival"]
            if rival_net is not None and rival.any():
                idx = np.nonzero(rival)[0]
                a_r, _, _ = act(rival_net, to_tensors(b, idx, self.device), sample=True, with_value=False)
                a[idx] = a_r
            teacher = b["teacher"]
            if bc:
                propia = (self.rng.random(n) < bc_mix) | (teacher < 0)  # -1: sin maestro en este lote
                a = np.where(propia | rival, a, teacher)
            for i in range(n):
                if rival[i]:
                    continue  # decisión de una versión antigua: no es experiencia del que aprende
                self.chains[i][int(b["seat"][i])].append(
                    Tr(b["obs"][i].copy(), b["tokens"][i, : b["ntok"][i]].astype(np.float16),
                       int(b["ntok"][i]), int(b["hand"][i]), b["oracle"][i].copy(), b["mask"][i].copy(),
                       int(a[i]), float(logp[i]), float(v[i]), teacher=int(teacher[i])))
            steps += int(n - rival.sum())
            b = batch_from_rust(self.env.step(a.tolist()), n)
            for i in range(n):
                if b["done"][i]:
                    for s in range(4):
                        ch = self.chains[i][s]
                        if ch:
                            ch[-1].reward += float(b["final_rew"][i, s])
                            adv, ret = gae(ch, self.gamma, self.lam)
                            ready.extend(ch)
                            adv_l.append(adv)
                            ret_l.append(ret)
                    self.chains[i] = [[] for _ in range(4)]
                    games += 1
                ch = self.chains[i][int(b["seat"][i])]
                if ch:
                    ch[-1].reward += float(b["reward_prev"][i])
        self.b = b
        return to_arrays(ready, np.concatenate(adv_l), np.concatenate(ret_l)), steps, games


# ------------------------------------------------------------------ procesos actores

def _actor_main(rank: int, kw: dict, net_cfg: dict, cmd_q, res_q):
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C lo gestiona el proceso principal
    torch.set_num_threads(1)
    net = MusNet(NetConfig.from_dict(net_cfg))
    rival_net = MusNet(NetConfig.from_dict(net_cfg))
    col = Collector(device="cpu", **kw)
    while True:
        msg = cmd_q.get()
        if msg is None:
            break
        state, rival_state, target, bc, bc_mix, teacher_seed = msg
        net.load_state_dict(state)
        rn = None
        if rival_state is not None:
            rival_net.load_state_dict(rival_state)
            rn = rival_net
        try:
            res_q.put((rank,) + col.collect(net, target, bc, bc_mix, teacher_seed, rn))
        except MemoryError:
            # sin memoria: se avisa al proceso principal (que esperaría para siempre) y se
            # empiezan partidas nuevas
            col.chains = [[[] for _ in range(4)] for _ in range(col.n)]
            col.b = batch_from_rust(col.env.reset(), col.n)
            gc.collect()
            res_q.put((rank, None, 0, 0))


class ActorPool:
    """`n` procesos que juegan en paralelo con una copia en CPU de la red."""

    def __init__(self, n: int, n_envs: int, pool, seed: int, senas: bool, p_pillar: float,
                 gamma: float, lam: float, net_cfg: dict):
        ctx = mp.get_context("spawn")
        self.res_q = ctx.Queue()
        self.cmd_qs = [ctx.Queue() for _ in range(n)]
        self.procs = []
        for r in range(n):
            kw = dict(n_envs=n_envs, pool=pool, seed=seed * 1000 + r, senas=senas, p_pillar=p_pillar,
                      gamma=gamma, lam=lam)
            p = ctx.Process(target=_actor_main, args=(r, kw, net_cfg, self.cmd_qs[r], self.res_q), daemon=True)
            p.start()
            self.procs.append(p)

    def collect(self, net: MusNet, target: int, bc: bool, bc_mix: float, teacher_seed: int,
                rival_state: dict | None = None):
        state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        per = -(-target // len(self.procs))
        for r, q in enumerate(self.cmd_qs):
            q.put((state, rival_state, per, bc, bc_mix, teacher_seed * 1000 + r))
        parts, steps, games, fallos = [], 0, 0, 0
        for _ in self.procs:
            _, arr, s, g = self.res_q.get()
            if arr is None:
                fallos += 1
                continue
            parts.append(arr)
            steps += s
            games += g
        if fallos:
            del parts
            raise MemoryError(f"{fallos} actor(es) sin memoria")
        return concat(parts), steps, games

    def close(self):
        for q in self.cmd_qs:
            q.put(None)
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
