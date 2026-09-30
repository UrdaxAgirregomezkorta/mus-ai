//! Bots de referencia: B0 aleatorio y B1 heurístico ("la vara de medir").
//!
//! B1 decide con tablas precalculadas de probabilidad de ganar cada lance para cada una de las
//! 330 clases de mano, cada posición respecto a la mano y **cada seña posible del compañero**,
//! más reglas sencillas: cortar con buena mano, descartar buscando la mejor mano esperada,
//! envidar con ventaja, querer según lo que se arriesga, algún farol y órdagos en los finales.
//! Hace siempre su seña de mayor prioridad y lee la de su compañero; no explota las señas
//! rivales que pilla (eso queda para el agente que aprende).
//!
//! **Solo usa información legítima** de su asiento: sus cartas, lo público y las señas que ha
//! visto. Lo comprueba `heuristico_no_hace_trampas`.

use crate::cards::*;
use crate::hands::*;
use crate::rng::Rng;
use crate::state::*;
use std::sync::OnceLock;

/// Un jugador automático: recibe el estado y devuelve una acción legal para `s.turno`.
pub trait Bot: Send {
    fn act(&mut self, s: &MusState) -> u16;
}

pub const BOT_NAMES: [&str; 3] = ["aleatorio", "heuristico", "heuristico_sin_senas"];

pub fn make_bot(name: &str, seed: u64) -> Result<Box<dyn Bot>, String> {
    match name {
        "aleatorio" => Ok(Box::new(RandomBot { rng: Rng::new(seed) })),
        "heuristico" => Ok(Box::new(HeuristicBot::new(seed, true))),
        "heuristico_sin_senas" => Ok(Box::new(HeuristicBot::new(seed, false))),
        _ => Err(format!("bot desconocido '{name}'; opciones: {BOT_NAMES:?}")),
    }
}

// ------------------------------------------------------------------ B0

pub struct RandomBot {
    rng: Rng,
}

impl Bot for RandomBot {
    fn act(&mut self, s: &MusState) -> u16 {
        random_biased_action(s, &mut self.rng)
    }
}

// ------------------------------------------------------------------ tablas

/// Columna de las tablas según lo que sé de la seña de mi compañero:
/// 0..11 = hizo la seña k; `SIN_SENA` = no tenía ninguna seña que hacer; `DESCONOCIDA` = no lo sé.
pub const SIN_SENA: usize = 11;
pub const DESCONOCIDA: usize = 12;
pub const N_COLS: usize = 13;

/// Probabilidades (por clase de mano, posición 0..4 respecto a la mano y columna de seña del
/// compañero) de que **mi pareja** gane cada lance, con el resto de cartas al azar. Las `_cond`
/// están condicionadas a que ese lance se juegue con apuestas (el rival también tiene la jugada /
/// nadie tiene juego). Se suponen compañeros que hacen su seña de mayor prioridad.
pub struct Tables {
    pub grande: Vec<[[f32; N_COLS]; 4]>,
    pub chica: Vec<[[f32; N_COLS]; 4]>,
    pub pares_cond: Vec<[[f32; N_COLS]; 4]>,
    pub juego_cond: Vec<[[f32; N_COLS]; 4]>,
    pub punto_cond: Vec<[[f32; N_COLS]; 4]>,
    /// Valor aproximado de la mano en tantos esperados (para cortar el mus y descartar).
    pub valor: Vec<[[f32; N_COLS]; 4]>,
    /// Umbral de valor para cortar: el 40 % de manos más fuertes (sin saber la seña).
    pub umbral_corte: f32,
}

const MC_SAMPLES: u32 = 20_000;
/// Suavizado hacia la probabilidad sin seña cuando hay pocas muestras de una seña rara.
const PRIOR_M: f32 = 30.0;

pub fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(build_tables)
}

/// Seña que haría un jugador con esta mano (la de mayor prioridad), o `SIN_SENA`.
pub fn sena_elegida(h: &Hand) -> usize {
    let m = senas_verdaderas(h);
    PRIORIDAD_SENAS.iter().find(|&&k| m & (1 << k) != 0).map_or(SIN_SENA, |&k| k as usize)
}

fn build_tables() -> Tables {
    let counts = class_counts();
    let n = counts.len();
    let hands: Vec<Hand> = counts.iter().map(rep_hand).collect();
    let kg: Vec<u32> = hands.iter().map(clave_grande).collect();
    let kc: Vec<u32> = hands.iter().map(clave_chica).collect();
    let kp: Vec<u32> = hands.iter().map(clave_pares).collect();
    let tp: Vec<u8> = hands.iter().map(tipo_pares).collect();
    let kj: Vec<u32> = hands.iter().map(clave_juego).collect();
    let bj: Vec<u8> = hands.iter().map(bonus_juego).collect();
    let pt: Vec<u32> = hands.iter().map(|h| puntos(h) as u32).collect();
    let sena: Vec<usize> = hands.iter().map(sena_elegida).collect();

    let z = vec![[[0.0; N_COLS]; 4]; n];
    let mut t = Tables {
        grande: z.clone(),
        chica: z.clone(),
        pares_cond: z.clone(),
        juego_cond: z.clone(),
        punto_cond: z.clone(),
        valor: z,
        umbral_corte: 0.0,
    };
    let mut rng = Rng::new(0x5EED_7AB1E5);

    // Ganador entre posiciones 0..4 (orden desde la mano): el primero con clave máxima.
    let best = |ids: &[usize; 4], key: &dyn Fn(usize) -> Option<u32>| -> Option<usize> {
        let mut w: Option<(usize, u32)> = None;
        for p in 0..4 {
            if let Some(k) = key(ids[p]) {
                if w.map_or(true, |(_, bk)| k > bk) {
                    w = Some((p, k));
                }
            }
        }
        w.map(|(p, _)| p)
    };

    for c in 0..n {
        let mut rest: Vec<u8> = Vec::with_capacity(36);
        for r in 0..8 {
            for _ in 0..(RANK_COPIES[r] - counts[c][r]) {
                rest.push(r as u8);
            }
        }
        // acc[pos][col]: [n, grande, chica, pares_w, pares_n, juego_w, juego_n,
        //                 punto_w, punto_n, pares_u, juego_u, punto_u]
        let mut acc = [[[0u32; 12]; N_COLS]; 4];
        for _ in 0..MC_SAMPLES {
            for i in 0..12 {
                let j = i + rng.below((rest.len() - i) as u32) as usize;
                rest.swap(i, j);
            }
            let mut others = [0usize; 3];
            for o in 0..3 {
                let mut cnt = [0u8; 8];
                for &r in &rest[o * 4..o * 4 + 4] {
                    cnt[r as usize] += 1;
                }
                others[o] = class_of_counts(&cnt) as usize;
            }
            for pos in 0..4 {
                let mut ids = [0usize; 4];
                let mut k = 0;
                for p in 0..4 {
                    if p == pos {
                        ids[p] = c;
                    } else {
                        ids[p] = others[k];
                        k += 1;
                    }
                }
                let mine = |w: Option<usize>| w.map_or(false, |p| p % 2 == pos % 2) as u32;
                let g = mine(best(&ids, &|x| Some(kg[x])));
                let ch = mine(best(&ids, &|x| Some(kc[x])));
                let wp = mine(best(&ids, &|x| (tp[x] > 0).then_some(kp[x])));
                let opp_pares = (0..4).any(|p| p % 2 != pos % 2 && tp[ids[p]] > 0) as u32;
                let wjo = best(&ids, &|x| (kj[x] > 0).then_some(kj[x]));
                let wj = mine(wjo);
                let opp_juego = (0..4).any(|p| p % 2 != pos % 2 && kj[ids[p]] > 0) as u32;
                let (pw, pn) = if wjo.is_none() { (mine(best(&ids, &|x| Some(pt[x]))), 1) } else { (0, 0) };
                let socio = sena[ids[(pos + 2) % 4]];
                for col in [socio, DESCONOCIDA] {
                    let a = &mut acc[pos][col];
                    a[0] += 1;
                    a[1] += g;
                    a[2] += ch;
                    a[3] += wp * opp_pares;
                    a[4] += opp_pares;
                    a[5] += wj * opp_juego;
                    a[6] += opp_juego;
                    a[7] += pw;
                    a[8] += pn;
                    a[9] += wp;
                    a[10] += wj;
                    a[11] += pw;
                }
            }
        }
        for pos in 0..4 {
            // Primero la columna "desconocida" (sin condicionar), que sirve de prior al resto.
            for col in std::iter::once(DESCONOCIDA).chain(0..DESCONOCIDA) {
                let a = acc[pos][col];
                let u = |tab: &Vec<[[f32; N_COLS]; 4]>| tab[c][pos][DESCONOCIDA];
                let est = |w: u32, d: u32, prior: f32| {
                    if col == DESCONOCIDA {
                        if d == 0 { 0.5 } else { w as f32 / d as f32 }
                    } else {
                        (w as f32 + PRIOR_M * prior) / (d as f32 + PRIOR_M)
                    }
                };
                let g = est(a[1], a[0], u(&t.grande));
                let ch = est(a[2], a[0], u(&t.chica));
                let pc = est(a[3], a[4], u(&t.pares_cond));
                let jc = est(a[5], a[6], u(&t.juego_cond));
                let pu = est(a[7], a[8], u(&t.punto_cond));
                let vu = if col == DESCONOCIDA { 0.0 } else { u(&t.valor) };
                let valor_raw = if a[0] == 0 {
                    vu
                } else {
                    let n = a[0] as f32;
                    g + ch
                        + a[9] as f32 / n * (tp[c] as f32 + 1.0)
                        + a[10] as f32 / n * (bj[c] as f32 + 1.0)
                        + a[11] as f32 / n
                };
                let v = if col == DESCONOCIDA {
                    valor_raw
                } else {
                    (valor_raw * a[0] as f32 + PRIOR_M * vu) / (a[0] as f32 + PRIOR_M)
                };
                t.grande[c][pos][col] = g;
                t.chica[c][pos][col] = ch;
                t.pares_cond[c][pos][col] = pc;
                t.juego_cond[c][pos][col] = jc;
                t.punto_cond[c][pos][col] = pu;
                t.valor[c][pos][col] = v;
            }
        }
    }

    // Umbral de corte: cuantil 60 % del valor (sin saber la seña), ponderado por la frecuencia.
    let total = (40.0f64 * 39.0 * 38.0 * 37.0) / 24.0;
    let mut vs: Vec<(f32, f64)> = (0..n)
        .map(|c| {
            let prior: f64 = (0..8)
                .map(|r| binom(RANK_COPIES[r] as u64, counts[c][r] as u64) as f64)
                .product::<f64>()
                / total;
            ((0..4).map(|p| t.valor[c][p][DESCONOCIDA]).sum::<f32>() / 4.0, prior)
        })
        .collect();
    vs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let mut acc = 0.0;
    for (v, p) in vs {
        acc += p;
        if acc >= 0.6 {
            t.umbral_corte = v;
            break;
        }
    }
    t
}

fn binom(n: u64, k: u64) -> u64 {
    (0..k).fold(1, |acc, i| acc * (n - i) / (i + 1))
}

// ------------------------------------------------------------------ B1

pub struct HeuristicBot {
    rng: Rng,
    pub use_senas: bool,
}

/// Orden de preferencia al hacer una seña (la más valiosa primero).
pub const PRIORIDAD_SENAS: [u8; 11] = [10, 6, 5, 1, 4, 3, 0, 2, 7, 8, 9];

impl HeuristicBot {
    pub fn new(seed: u64, use_senas: bool) -> Self {
        HeuristicBot { rng: Rng::new(seed), use_senas }
    }

    /// Columna de tablas según la seña de mi compañero en esta ronda. Mi compañero (otro B1)
    /// siempre hace su seña de mayor prioridad y yo siempre la veo, así que no ver ninguna
    /// significa que no tenía seña que hacer.
    fn columna_socio(s: &MusState, seat: u8) -> usize {
        let socio = (seat + 2) % 4;
        let mut hubo_fase = false;
        for e in &s.hist {
            if e.seat != socio || e.ronda_mus != s.ronda_mus || e.vis & (1 << seat) == 0 {
                continue;
            }
            if let Some(Action::Sena(k)) = Action::from_id(e.action) {
                return k as usize;
            }
        }
        // ¿Ha pasado ya el turno de señas de mi compañero en esta ronda?
        if s.senas && s.fase != Fase::Senas {
            hubo_fase = true;
        }
        if hubo_fase { SIN_SENA } else { DESCONOCIDA }
    }

    fn legal(s: &MusState, id: u16) -> bool {
        s.legal_mask() & (1u128 << id) != 0
    }

    fn valor_esperado_descarte(&mut self, cnt: &[u8; 8], hand: &Hand, mask: u8, pos: usize, col: usize) -> f32 {
        let t = tables();
        let mut kept = [0u8; 8];
        let mut n = 0;
        for (i, &c) in hand.iter().enumerate() {
            if mask & (1 << i) == 0 {
                kept[rank_idx(c) as usize] += 1;
            } else {
                n += 1;
            }
        }
        let mut pool: Vec<u8> = Vec::with_capacity(36);
        for r in 0..8 {
            for _ in 0..(RANK_COPIES[r] - cnt[r]) {
                pool.push(r as u8);
            }
        }
        const K: usize = 16;
        let mut total = 0.0;
        for _ in 0..K {
            let mut nc = kept;
            for i in 0..n {
                let j = i + self.rng.below((pool.len() - i) as u32) as usize;
                pool.swap(i, j);
                nc[pool[i] as usize] += 1;
            }
            total += t.valor[class_of_counts(&nc) as usize][pos][col];
        }
        total / K as f32
    }
}

impl Bot for HeuristicBot {
    fn act(&mut self, s: &MusState) -> u16 {
        let t = tables();
        let seat = s.turno.expect("no es turno de nadie");
        let pos = ((seat + 4 - s.mano) % 4) as usize;
        let hand = s.cartas[seat as usize];
        let c = hand_class(&hand) as usize;
        let team = (seat % 2) as usize;
        let (mine, opp) = (s.tantos[team], s.tantos[1 - team]);
        let col = if self.use_senas { Self::columna_socio(s, seat) } else { DESCONOCIDA };

        match s.fase {
            Fase::Senas => {
                if self.use_senas {
                    for k in PRIORIDAD_SENAS {
                        if Self::legal(s, A_SENA0 + k as u16) {
                            return A_SENA0 + k as u16;
                        }
                    }
                }
                A_SIN_SENA
            }
            Fase::Mus => {
                let v = t.valor[c][pos][col];
                if v >= t.umbral_corte || s.ronda_mus >= 3 { A_NO_HAY_MUS } else { A_MUS }
            }
            Fase::Descarte => {
                let mut cnt = [0u8; 8];
                for &x in &hand {
                    cnt[rank_idx(x) as usize] += 1;
                }
                let mut best = (f32::MIN, 1u8);
                for mask in 1..16u8 {
                    let v = self.valor_esperado_descarte(&cnt, &hand, mask, pos, col);
                    if v > best.0 {
                        best = (v, mask);
                    }
                }
                Action::Descarte(best.1).id()
            }
            Fase::Lance => {
                let lance = s.lance.unwrap();
                let ap = s.apuesta.as_ref().unwrap();
                let e = match lance {
                    Lance::Grande => t.grande[c][pos][col],
                    Lance::Chica => t.chica[c][pos][col],
                    Lance::Pares => t.pares_cond[c][pos][col],
                    Lance::Juego => t.juego_cond[c][pos][col],
                    Lance::Punto => t.punto_cond[c][pos][col],
                };
                let final_de_vaca = mine >= 30 || opp >= 30;
                let pick = |ids: &[u16]| ids.iter().copied().find(|&a| Self::legal(s, a));

                if ap.apostadora.is_none() {
                    let a = if e >= 0.9 && final_de_vaca {
                        A_ORDAGO
                    } else if e >= 0.8 {
                        Action::Envido(5).id()
                    } else if e >= 0.62 || self.rng.f64() < 0.06 {
                        Action::Envido(2).id()
                    } else {
                        A_PASO
                    };
                    return pick(&[a, A_PASO]).unwrap();
                }
                if ap.ordago {
                    return if e >= 0.72 || (opp >= 36 && e >= 0.45) { A_QUIERO } else { A_NO_QUIERO };
                }
                if e >= 0.85 {
                    if e >= 0.9 && final_de_vaca && Self::legal(s, A_ORDAGO) {
                        return A_ORDAGO;
                    }
                    let subida = (2..=5u8).rev().map(|n| Action::Reenvido(n).id()).find(|&a| Self::legal(s, a));
                    return subida.unwrap_or(A_QUIERO);
                }
                let b = ap.tantos.max(1) as f32;
                let umbral = 0.5 - ap.deje as f32 / (2.0 * b) + 0.05;
                if e >= umbral { A_QUIERO } else { A_NO_QUIERO }
            }
            Fase::Fin => panic!("partida terminada"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tablas_razonables() {
        let t = tables();
        let rrrr = class_of_counts(&[0, 0, 0, 0, 0, 0, 0, 4]) as usize;
        let aaaa = class_of_counts(&[4, 0, 0, 0, 0, 0, 0, 0]) as usize;
        let d = DESCONOCIDA;
        assert!(t.grande[rrrr][0][d] > 0.99 && t.chica[aaaa][0][d] > 0.99);
        assert!(t.valor[rrrr][0][d] > t.umbral_corte);
        // ser mano ayuda en grande (empates) para una mano normal
        let rcs4 = class_of_counts(&[0, 1, 0, 0, 0, 1, 1, 1]) as usize;
        assert!(t.grande[rcs4][0][d] >= t.grande[rcs4][3][d]);
        // saber que el compañero tiene tres reyes (seña 1) sube mi grande; ciego (9) la baja
        assert!(t.grande[rcs4][1][1] > t.grande[rcs4][1][d] + 0.1);
        assert!(t.grande[rcs4][1][9] < t.grande[rcs4][1][d]);
    }

    #[test]
    fn heuristico_solo_juega_acciones_legales() {
        let cfg = Config { senas: true, ..Config::default() };
        for g in 0..200 {
            let mut s = MusState::with_config(cfg, g, None, None, None).unwrap();
            let mut bots: Vec<Box<dyn Bot>> = (0..4).map(|i| make_bot("heuristico", g * 4 + i).unwrap()).collect();
            while !s.is_terminal() {
                let a = bots[s.turno.unwrap() as usize].act(&s);
                s.apply(a).unwrap();
            }
        }
    }

    /// Mismo estado visto por el asiento en turno, con todo lo oculto cambiado → misma decisión.
    #[test]
    fn heuristico_no_hace_trampas() {
        let cfg = Config { senas: true, p_pillar: 0.3, ..Config::default() };
        let mut scr = Rng::new(9);
        let mut comprobaciones = 0;
        for g in 0..150 {
            let mut s = MusState::with_config(cfg, g, None, None, None).unwrap();
            let mut jugador = HeuristicBot::new(g, true);
            while !s.is_terminal() {
                let seat = s.turno.unwrap();
                for k in 0..2 {
                    let t = s.scramble_hidden_unchecked(seat, &mut scr);
                    let a = HeuristicBot::new(1000 + k, true).act(&s);
                    let b = HeuristicBot::new(1000 + k, true).act(&t);
                    assert_eq!(a, b, "decide distinto con información que no debería ver (fase {:?})", s.fase);
                    comprobaciones += 1;
                }
                let a = jugador.act(&s);
                s.apply(a).unwrap();
            }
        }
        assert!(comprobaciones > 5000);
    }
}
