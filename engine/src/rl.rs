//! Espacio de acciones para el aprendizaje (RL): un subconjunto del reglamento completo.
//!
//! El motor admite cualquier envite de 2 a 40; el agente, cuando **apuesta**, elige en una
//! rejilla con las cantidades habituales en la mesa. Para **responder** no hay recorte: quiero,
//! no quiero, subir u órdago ante cualquier apuesta, y la observación ve la cantidad exacta.
//!
//! | índice RL | acción                                   |
//! |-----------|------------------------------------------|
//! | 0 / 1     | Mus / No hay mus                         |
//! | 2..=16    | Descarte (máscara 1..15)                 |
//! | 17        | Paso                                     |
//! | 18..=25   | Envido 2, 3, 4, 5, 7, 10, 15, 20         |
//! | 26..=29   | Reenvido +2, +3, +5, +10                 |
//! | 30        | Órdago                                   |
//! | 31 / 32   | Quiero / No quiero                       |
//! | 33        | Sin seña                                 |
//! | 34..=44   | Seña k (k = 0..11)                       |

use crate::state::*;

pub const ENVIDOS_RL: [u8; 8] = [2, 3, 4, 5, 7, 10, 15, 20];
pub const REENVIDOS_RL: [u8; 4] = [2, 3, 5, 10];
pub const RL_NUM_ACTIONS: usize = 45;

/// Id del motor de cada acción RL.
pub const RL_TO_ENGINE: [u16; RL_NUM_ACTIONS] = {
    let mut t = [0u16; RL_NUM_ACTIONS];
    let mut i = 0;
    while i < 17 {
        t[i] = i as u16; // mus, no hay mus, descartes (ids 0..=16 coinciden)
        i += 1;
    }
    t[17] = A_PASO;
    let mut k = 0;
    while k < 8 {
        t[18 + k] = 16 + ENVIDOS_RL[k] as u16;
        k += 1;
    }
    k = 0;
    while k < 4 {
        t[26 + k] = 55 + REENVIDOS_RL[k] as u16;
        k += 1;
    }
    t[30] = A_ORDAGO;
    t[31] = A_QUIERO;
    t[32] = A_NO_QUIERO;
    t[33] = A_SIN_SENA;
    k = 0;
    while k < 11 {
        t[34 + k] = A_SENA0 + k as u16;
        k += 1;
    }
    t
};

#[inline]
pub fn rl_to_engine(a: usize) -> u16 {
    RL_TO_ENGINE[a]
}

/// Índice RL de una acción del motor, si está en la rejilla.
pub fn engine_to_rl(id: u16) -> Option<usize> {
    RL_TO_ENGINE.iter().position(|&x| x == id)
}

/// Máscara de acciones RL legales (bit i = acción RL i).
pub fn rl_legal_mask(s: &MusState) -> u64 {
    let m = s.legal_mask();
    let mut out = 0u64;
    for (i, &id) in RL_TO_ENGINE.iter().enumerate() {
        if m & (1u128 << id) != 0 {
            out |= 1 << i;
        }
    }
    out
}

/// Acción RL legal más parecida a una acción del motor (para imitar a un bot que envida o
/// sube cantidades fuera de la rejilla): misma acción si está; si no, el envite/subida legal de
/// la rejilla más cercano por debajo (o el más pequeño); en último caso, quiero.
pub fn nearest_rl(s: &MusState, id: u16) -> usize {
    let mask = rl_legal_mask(s);
    let legal = |a: usize| mask & (1 << a) != 0;
    if let Some(a) = engine_to_rl(id) {
        if legal(a) {
            return a;
        }
    }
    let pick = |base: usize, vals: &[u8], n: u8| -> Option<usize> {
        let below = (0..vals.len()).rev().find(|&k| vals[k] <= n && legal(base + k));
        below.or_else(|| (0..vals.len()).find(|&k| legal(base + k))).map(|k| base + k)
    };
    match Action::from_id(id) {
        Some(Action::Envido(n)) => pick(18, &ENVIDOS_RL, n).unwrap_or(17),
        Some(Action::Reenvido(n)) => pick(26, &REENVIDOS_RL, n).unwrap_or(31),
        _ => (0..RL_NUM_ACTIONS).find(|&a| legal(a)).expect("sin acciones legales"),
    }
}

pub fn rl_action_name(a: usize) -> String {
    Action::from_id(RL_TO_ENGINE[a]).map(|x| x.name()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bots::Bot;
    use crate::rng::Rng;

    #[test]
    fn ida_y_vuelta_y_sin_duplicados() {
        for a in 0..RL_NUM_ACTIONS {
            assert_eq!(engine_to_rl(rl_to_engine(a)), Some(a));
        }
    }

    /// En todo estado de toda partida hay al menos una acción RL legal, y todas son legales
    /// en el motor. Además, siempre se puede responder a cualquier apuesta.
    #[test]
    fn siempre_hay_accion_rl() {
        let mut rng = Rng::new(11);
        for g in 0..500 {
            let cfg = Config { senas: g % 2 == 0, ..Config::default() };
            let mut s = MusState::with_config(cfg, g, None, None, None).unwrap();
            while !s.is_terminal() {
                let rl = rl_legal_mask(&s);
                assert!(rl != 0, "sin acciones RL en fase {:?}", s.fase);
                for a in 0..RL_NUM_ACTIONS {
                    if rl & (1 << a) != 0 {
                        assert!(s.legal_mask() & (1u128 << rl_to_engine(a)) != 0);
                    }
                }
                let teacher = crate::bots::HeuristicBot::new(g, true).act(&s);
                assert!(rl & (1 << nearest_rl(&s, teacher)) != 0);
                if let Some(ap) = &s.apuesta {
                    if ap.apostadora.is_some() {
                        assert!(rl & (1 << 31) != 0 && rl & (1 << 32) != 0);
                    }
                }
                s.apply(random_biased_action(&s, &mut rng)).unwrap();
            }
        }
    }
}
