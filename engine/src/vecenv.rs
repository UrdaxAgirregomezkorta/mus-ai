//! Entorno por lotes para el entrenamiento: `n` partidas en paralelo dentro de Rust.
//!
//! En cada llamada a `step`, cada partida avanza hasta que le toca decidir a un asiento
//! controlado por el que aprende (los asientos de los rivales fijos los juegan los bots de Rust
//! sin salir de aquí). Se devuelve, para cada partida, lo que ve ese asiento.
//!
//! ## Recompensa (por asiento, se entrega al decidir de nuevo o al acabar la partida)
//! Al terminar cada mano: `Δ(diferencia de tantos) / 40`. Si en esa mano se gana la vaca, la
//! recompensa es `±1 − (diferencia antes de la mano) / 40`, de modo que la suma a lo largo de una
//! vaca es exactamente +1 para quien la gana y −1 para quien la pierde (es una recompensa
//! "moldeada" que no cambia qué estrategia es la mejor).
//!
//! ## Rivales
//! Cada partida nueva elige rival del `pool` (p. ej. `[("self", 0.5), ("heuristico", 0.5)]`).
//! `pasado` = los rivales los decide Python con otra red (una versión antigua: la "liga");
//! esas filas llegan marcadas con `rival = 1` y no son experiencia del que aprende.
//! `self` = los cuatro asientos son del que aprende (self-play). Con un bot, el que aprende
//! juega con una pareja elegida al azar.
//!
//! ## Modo evaluación
//! `reset_eval(semillas, parejas, rival)`: cada partida se juega una sola vez, con mano en el
//! asiento 0 y sin mano corrida (igual que `eval.rs`), y luego queda inactiva.

use crate::bots::{make_bot, Bot, HeuristicBot};
use crate::hands::hand_class;
use crate::obs::{encode, MAX_TOKENS, OBS_DIM, TOKEN_DIM};
use crate::rl::{nearest_rl, rl_legal_mask, rl_to_engine, RL_NUM_ACTIONS};
use crate::rng::Rng;
use crate::state::*;

struct Slot {
    s: MusState,
    bots: [Option<Box<dyn Bot>>; 4],
    pending: [f32; 4],
    prev_tantos: [u8; 2],
    prev_vacas: [u8; 2],
    prev_manos: u32,
    learner_team: u8, // 255 = self-play
    python_rival: bool, // los asientos rivales los decide Python con otra red ("pasado")
    active: bool,
    eval_bot_seed: u64,
}

/// Lo que devuelve un `step`, en buffers planos listos para `numpy.frombuffer`.
#[derive(Default)]
pub struct Batch {
    pub obs: Vec<f32>,       // n * OBS_DIM
    pub tokens: Vec<f32>,    // n * MAX_TOKENS * TOKEN_DIM
    pub ntok: Vec<i64>,      // n
    pub hand: Vec<i64>,      // n
    pub oracle: Vec<i64>,    // n * 3: clases de mano de los asientos relativos 1, 2, 3
    pub mask: Vec<u8>,       // n * RL_NUM_ACTIONS
    pub seat: Vec<i64>,      // n
    pub reward_prev: Vec<f32>, // n: recompensa de la decisión anterior de ese asiento
    pub done: Vec<u8>,       // n: la partida anterior acabó en este paso
    pub final_rew: Vec<f32>, // n * 4: recompensas pendientes de cada asiento al acabar
    pub winner: Vec<i64>,    // n: pareja ganadora de la partida acabada (-1 si no acabó)
    pub learner_team: Vec<i64>, // n: pareja del que aprendía en la partida acabada (-1 self-play)
    pub active: Vec<u8>,     // n
    pub teacher: Vec<i64>,   // n: acción RL del heurístico en este estado (-1 si desactivado)
    pub rival: Vec<u8>,      // n: 1 = este turno es de un rival que decide Python (liga)
}

pub struct VecEnv {
    slots: Vec<Slot>,
    cfg: Config,
    pool: Vec<(String, f32)>,
    rng: Rng,
    eval_mode: bool,
    results: Vec<(i64, i64)>,
    teacher: Option<HeuristicBot>,
}

fn mix(a: u64, b: u64) -> u64 {
    let mut z = a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z ^ (z >> 31)
}

impl VecEnv {
    pub fn new(n: usize, cfg: Config, pool: Vec<(String, f32)>, seed: u64) -> Result<VecEnv, String> {
        if pool.is_empty() || pool.iter().any(|(_, w)| *w < 0.0) || pool.iter().map(|p| p.1).sum::<f32>() <= 0.0 {
            return Err("pool de rivales vacío o con pesos no válidos".into());
        }
        for (name, _) in &pool {
            if name != "self" && name != "pasado" {
                make_bot(name, 0)?;
            }
        }
        let mut v = VecEnv { slots: Vec::with_capacity(n), cfg, pool, rng: Rng::new(seed), eval_mode: false, results: vec![], teacher: None };
        for _ in 0..n {
            let slot = v.new_training_slot();
            v.slots.push(slot);
        }
        Ok(v)
    }

    /// Activa/desactiva el cálculo de la acción del heurístico en cada estado (para imitarlo).
    pub fn set_teacher(&mut self, on: bool, seed: u64) {
        self.teacher = on.then(|| HeuristicBot::new(seed, true));
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    fn pick_opponent(&mut self) -> String {
        let total: f32 = self.pool.iter().map(|p| p.1).sum();
        let mut x = self.rng.f64() as f32 * total;
        for (name, w) in &self.pool {
            if x < *w {
                return name.clone();
            }
            x -= w;
        }
        self.pool.last().unwrap().0.clone()
    }

    fn make_slot(s: MusState, opponent: &str, learner_team: u8, bot_seed: u64) -> Slot {
        let bots: [Option<Box<dyn Bot>>; 4] = std::array::from_fn(|seat| {
            if opponent == "self" || opponent == "pasado" || seat as u8 % 2 == learner_team {
                None
            } else {
                Some(make_bot(opponent, mix(bot_seed, seat as u64)).unwrap())
            }
        });
        Slot {
            prev_tantos: s.tantos,
            prev_vacas: s.vacas,
            prev_manos: s.manos_terminadas,
            s,
            bots,
            pending: [0.0; 4],
            learner_team: if opponent == "self" { 255 } else { learner_team },
            python_rival: opponent == "pasado",
            active: true,
            eval_bot_seed: bot_seed,
        }
    }

    fn new_training_slot(&mut self) -> Slot {
        let seed = self.rng.next_u64();
        let opp = self.pick_opponent();
        let team = self.rng.below(2) as u8;
        let s = MusState::with_config(self.cfg, seed, None, None, None).unwrap();
        let bot_seed = self.rng.next_u64();
        Self::make_slot(s, &opp, team, bot_seed)
    }

    /// Prepara una tanda de evaluación: una partida por semilla, el que aprende en `teams[i]`.
    pub fn reset_eval(&mut self, seeds: &[u64], teams: &[u8], opponent: &str) -> Result<(), String> {
        if seeds.len() != teams.len() {
            return Err("seeds y teams deben tener la misma longitud".into());
        }
        if opponent == "self" {
            return Err("la evaluación necesita un rival (un bot o \"pasado\")".into());
        }
        if opponent != "pasado" {
            make_bot(opponent, 0)?;
        }
        self.eval_mode = true;
        self.results = vec![(-1, -1); seeds.len()];
        self.slots = seeds
            .iter()
            .zip(teams)
            .map(|(&seed, &team)| {
                let s = MusState::with_config(self.cfg, seed, Some(0), Some(false), None).unwrap();
                Self::make_slot(s, opponent, team % 2, mix(seed, 77 + team as u64))
            })
            .collect();
        Ok(())
    }

    /// Resultados de la evaluación: (pareja ganadora, pareja del que aprende) por partida.
    pub fn eval_results(&self) -> Vec<(i64, i64)> {
        self.results.clone()
    }

    /// Recompensas de las manos terminadas desde la última comprobación.
    fn account_hands(slot: &mut Slot) {
        let s = &slot.s;
        if s.manos_terminadas == slot.prev_manos {
            return;
        }
        // Puede haber terminado solo una mano entre dos comprobaciones (se comprueba tras cada acción).
        let before = slot.prev_tantos[0] as f32 - slot.prev_tantos[1] as f32;
        let vaca_ganada = (0..2).find(|&p| s.vacas[p] > slot.prev_vacas[p]);
        let r0 = match vaca_ganada {
            Some(0) => 1.0 - before / 40.0,
            Some(_) => -1.0 - before / 40.0,
            None => ((s.tantos[0] as f32 - s.tantos[1] as f32) - before) / 40.0,
        };
        for seat in 0..4 {
            slot.pending[seat] += if seat % 2 == 0 { r0 } else { -r0 };
        }
        slot.prev_tantos = s.tantos;
        slot.prev_vacas = s.vacas;
        slot.prev_manos = s.manos_terminadas;
    }

    /// Avanza la partida `i` hasta un turno del que aprende. Devuelve info de fin de partida.
    fn advance(&mut self, i: usize) -> Option<([f32; 4], i64, i64)> {
        let mut finished = None;
        loop {
            let slot = &mut self.slots[i];
            if !slot.active {
                return finished;
            }
            Self::account_hands(slot);
            if slot.s.is_terminal() {
                let info = (
                    slot.pending,
                    slot.s.ganador.unwrap() as i64,
                    if slot.learner_team == 255 { -1 } else { slot.learner_team as i64 },
                );
                if self.eval_mode {
                    self.results[i] = (info.1, info.2);
                    slot.active = false;
                    return Some(info);
                }
                finished = Some(info);
                self.slots[i] = self.new_training_slot();
                continue;
            }
            let seat = slot.s.turno.unwrap() as usize;
            match slot.bots[seat].as_mut() {
                Some(bot) => {
                    let a = bot.act(&slot.s);
                    slot.s.apply(a).expect("acción ilegal de un bot");
                }
                None => return finished,
            }
        }
    }

    fn write(&mut self, i: usize, b: &mut Batch) {
        let slot = &mut self.slots[i];
        let n_tok = MAX_TOKENS * TOKEN_DIM;
        if !slot.active {
            b.obs.extend(std::iter::repeat(0.0).take(OBS_DIM));
            b.tokens.extend(std::iter::repeat(0.0).take(n_tok));
            b.ntok.push(0);
            b.hand.push(0);
            b.oracle.extend([0, 0, 0]);
            b.mask.extend(std::iter::repeat(0).take(RL_NUM_ACTIONS));
            b.seat.push(0);
            b.reward_prev.push(0.0);
            b.active.push(0);
            b.teacher.push(-1);
            b.rival.push(0);
            return;
        }
        let seat = slot.s.turno.unwrap();
        let o = encode(&slot.s, seat);
        b.obs.extend_from_slice(&o.flat);
        b.tokens.extend_from_slice(&o.tokens);
        b.ntok.push(o.n_tokens as i64);
        b.hand.push(o.hand_class as i64);
        for k in 1..4u8 {
            b.oracle.push(hand_class(&slot.s.cartas[((seat + k) % 4) as usize]) as i64);
        }
        let m = rl_legal_mask(&slot.s);
        b.mask.extend((0..RL_NUM_ACTIONS).map(|a| ((m >> a) & 1) as u8));
        b.seat.push(seat as i64);
        b.reward_prev.push(std::mem::take(&mut slot.pending[seat as usize]));
        b.active.push(1);
        b.rival.push((slot.python_rival && seat % 2 != slot.learner_team) as u8);
        b.teacher.push(match self.teacher.as_mut() {
            Some(t) => nearest_rl(&slot.s, t.act(&slot.s)) as i64,
            None => -1,
        });
    }

    fn new_batch(&self) -> Batch {
        let n = self.slots.len();
        Batch {
            obs: Vec::with_capacity(n * OBS_DIM),
            tokens: Vec::with_capacity(n * MAX_TOKENS * TOKEN_DIM),
            ntok: Vec::with_capacity(n),
            hand: Vec::with_capacity(n),
            oracle: Vec::with_capacity(n * 3),
            mask: Vec::with_capacity(n * RL_NUM_ACTIONS),
            seat: Vec::with_capacity(n),
            reward_prev: Vec::with_capacity(n),
            done: vec![0; n],
            final_rew: vec![0.0; n * 4],
            winner: vec![-1; n],
            learner_team: vec![-1; n],
            active: Vec::with_capacity(n),
            teacher: Vec::with_capacity(n),
            rival: Vec::with_capacity(n),
        }
    }

    fn record_end(b: &mut Batch, i: usize, info: Option<([f32; 4], i64, i64)>) {
        if let Some((rew, w, lt)) = info {
            b.done[i] = 1;
            b.final_rew[i * 4..i * 4 + 4].copy_from_slice(&rew);
            b.winner[i] = w;
            b.learner_team[i] = lt;
        }
    }

    /// Observaciones iniciales (avanza cada partida hasta el primer turno del que aprende).
    pub fn reset(&mut self) -> Batch {
        let mut b = self.new_batch();
        for i in 0..self.slots.len() {
            let info = self.advance(i);
            Self::record_end(&mut b, i, info);
            self.write(i, &mut b);
        }
        b
    }

    /// Aplica una acción RL por partida (se ignoran las de partidas inactivas).
    pub fn step(&mut self, actions: &[i64]) -> Result<Batch, String> {
        if actions.len() != self.slots.len() {
            return Err(format!("se esperaban {} acciones", self.slots.len()));
        }
        let mut b = self.new_batch();
        for i in 0..self.slots.len() {
            if self.slots[i].active {
                let a = actions[i];
                if a < 0 || a as usize >= RL_NUM_ACTIONS {
                    return Err(format!("acción {a} fuera de rango en la partida {i}"));
                }
                let slot = &mut self.slots[i];
                slot.s.apply(rl_to_engine(a as usize)).map_err(|e| format!("partida {i}: {e}"))?;
            }
            let info = self.advance(i);
            Self::record_end(&mut b, i, info);
            self.write(i, &mut b);
        }
        Ok(b)
    }

    /// Para tests: estado de la partida `i`.
    pub fn state(&self, i: usize) -> &MusState {
        &self.slots[i].s
    }

    pub fn eval_bot_seed(&self, i: usize) -> u64 {
        self.slots[i].eval_bot_seed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pick_legal(mask: &[u8], rng: &mut Rng) -> i64 {
        let legal: Vec<usize> = (0..RL_NUM_ACTIONS).filter(|&a| mask[a] == 1).collect();
        legal[rng.below(legal.len() as u32) as usize] as i64
    }

    /// En self-play la suma de recompensas de una partida es ±(vacas ganadas − perdidas) por
    /// pareja, y las dos parejas suman cero.
    #[test]
    fn recompensas_suman_vacas() {
        let cfg = Config { senas: true, ..Config::default() };
        let mut env = VecEnv::new(8, cfg, vec![("self".into(), 1.0)], 3).unwrap();
        let mut rng = Rng::new(1);
        let mut b = env.reset();
        let mut acc = vec![[0f32; 4]; 8];
        let mut partidas = 0;
        for _ in 0..20_000 {
            for i in 0..8 {
                acc[i][b.seat[i] as usize] += b.reward_prev[i];
            }
            let acts: Vec<i64> = (0..8).map(|i| pick_legal(&b.mask[i * RL_NUM_ACTIONS..(i + 1) * RL_NUM_ACTIONS], &mut rng)).collect();
            // vacas de la partida actual antes del paso
            let vacas: Vec<[u8; 2]> = (0..8).map(|i| env.state(i).vacas).collect();
            b = env.step(&acts).unwrap();
            for i in 0..8 {
                if b.done[i] == 1 {
                    for s in 0..4 {
                        acc[i][s] += b.final_rew[i * 4 + s];
                    }
                    let a = acc[i];
                    assert!((a[0] - a[2]).abs() < 1e-4 && (a[1] - a[3]).abs() < 1e-4);
                    assert!((a[0] + a[1]).abs() < 1e-4);
                    // el ganador termina con 2 vacas; el perdedor con 0 o 1
                    let w = b.winner[i] as usize;
                    let v = a[w];
                    assert!((v - 2.0).abs() < 1e-3 || (v - 1.0).abs() < 1e-3, "suma {v}, vacas antes {:?}", vacas[i]);
                    acc[i] = [0.0; 4];
                    partidas += 1;
                }
            }
        }
        assert!(partidas > 50, "{partidas}");
    }

    #[test]
    fn contra_bot_solo_decide_la_pareja_del_que_aprende() {
        let cfg = Config::default();
        let mut env = VecEnv::new(16, cfg, vec![("heuristico".into(), 1.0)], 5).unwrap();
        let mut rng = Rng::new(2);
        let mut b = env.reset();
        let mut team: Vec<u8> = (0..16).map(|i| env.slots[i].learner_team).collect();
        for _ in 0..3000 {
            for i in 0..16 {
                assert_eq!(b.seat[i] as u8 % 2, team[i]);
            }
            let acts: Vec<i64> = (0..16).map(|i| pick_legal(&b.mask[i * RL_NUM_ACTIONS..(i + 1) * RL_NUM_ACTIONS], &mut rng)).collect();
            b = env.step(&acts).unwrap();
            team = (0..16).map(|i| env.slots[i].learner_team).collect();
        }
    }

    /// Con rival "pasado", las filas del rival llegan marcadas y son siempre de la otra pareja.
    #[test]
    fn liga_marca_las_filas_del_rival() {
        let cfg = Config::default();
        let mut env = VecEnv::new(16, cfg, vec![("pasado".into(), 1.0)], 9).unwrap();
        let mut rng = Rng::new(3);
        let mut b = env.reset();
        let (mut propias, mut rivales) = (0, 0);
        for _ in 0..2000 {
            for i in 0..16 {
                let team = env.slots[i].learner_team;
                assert_eq!(b.rival[i] == 1, b.seat[i] as u8 % 2 != team);
                if b.rival[i] == 1 { rivales += 1 } else { propias += 1 }
            }
            let acts: Vec<i64> = (0..16).map(|i| pick_legal(&b.mask[i * RL_NUM_ACTIONS..(i + 1) * RL_NUM_ACTIONS], &mut rng)).collect();
            b = env.step(&acts).unwrap();
        }
        assert!(propias > 5000 && rivales > 5000);
    }

    #[test]
    fn evaluacion_termina_y_desactiva() {
        let cfg = Config { senas: true, ..Config::default() };
        let mut env = VecEnv::new(1, cfg, vec![("self".into(), 1.0)], 0).unwrap();
        let seeds: Vec<u64> = (0..20).collect();
        let teams: Vec<u8> = (0..20).map(|i| (i % 2) as u8).collect();
        env.reset_eval(&seeds, &teams, "aleatorio").unwrap();
        let mut rng = Rng::new(4);
        let mut b = env.reset();
        let mut pasos = 0;
        while b.active.iter().any(|&x| x == 1) {
            let acts: Vec<i64> = (0..20)
                .map(|i| if b.active[i] == 1 { pick_legal(&b.mask[i * RL_NUM_ACTIONS..(i + 1) * RL_NUM_ACTIONS], &mut rng) } else { 0 })
                .collect();
            b = env.step(&acts).unwrap();
            pasos += 1;
            assert!(pasos < 100_000);
        }
        assert!(env.eval_results().iter().all(|&(w, t)| w >= 0 && t >= 0));
    }
}
