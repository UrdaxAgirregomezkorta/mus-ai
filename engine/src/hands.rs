//! Evaluación de lances. Cada clave es un `u32` donde **mayor gana**; los empates se
//! deshacen en `ganador` a favor del más cercano a la mano (misma semántica que musarena).

use crate::cards::*;
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u8)]
pub enum Lance {
    Grande = 0,
    Chica = 1,
    Pares = 2,
    Juego = 3,
    Punto = 4,
}

impl Lance {
    pub fn name(self) -> &'static str {
        match self {
            Lance::Grande => "grande",
            Lance::Chica => "chica",
            Lance::Pares => "pares",
            Lance::Juego => "juego",
            Lance::Punto => "punto",
        }
    }
}

/// Orden del juego de mejor a peor (38 y 39 no se pueden formar).
pub const ORDEN_JUEGO: [u8; 8] = [31, 32, 40, 37, 36, 35, 34, 33];

#[inline]
fn pack4(d: [u8; 4]) -> u32 {
    d.iter().fold(0u32, |acc, &x| acc * 13 + x as u32)
}

#[inline]
pub fn clave_grande(h: &Hand) -> u32 {
    let mut r = h.map(rango);
    r.sort_unstable_by(|a, b| b.cmp(a));
    pack4(r)
}

#[inline]
pub fn clave_chica(h: &Hand) -> u32 {
    let mut r = h.map(rango);
    r.sort_unstable();
    pack4(r.map(|x| 13 - x))
}

#[inline]
fn counts_by_rango(h: &Hand) -> [u8; 13] {
    let mut c = [0u8; 13];
    for &card in h {
        c[rango(card) as usize] += 1;
    }
    c
}

/// 0 nada, 1 par, 2 medias, 3 duples (dos pares o cuatro iguales). Es también lo que cobra.
#[inline]
pub fn tipo_pares(h: &Hand) -> u8 {
    let c = counts_by_rango(h);
    let mut max = 0;
    let mut pairs = 0;
    for &n in &c {
        max = max.max(n);
        if n == 2 {
            pairs += 1;
        }
    }
    if max == 4 || pairs == 2 {
        3
    } else if max == 3 {
        2
    } else if max == 2 {
        1
    } else {
        0
    }
}

#[inline]
pub fn clave_pares(h: &Hand) -> u32 {
    let tipo = tipo_pares(h);
    if tipo == 0 {
        return 0;
    }
    let c = counts_by_rango(h);
    let (a, b) = if tipo == 3 {
        let mut ranks = [0u8; 2];
        let mut k = 0;
        for r in (0..13).rev() {
            if c[r] == 4 {
                ranks = [r as u8, r as u8];
                break;
            }
            if c[r] == 2 {
                ranks[k] = r as u8;
                k += 1;
            }
        }
        (ranks[0], ranks[1])
    } else {
        let r = (0..13).rev().find(|&r| c[r] >= 2).unwrap();
        (r as u8, 0)
    };
    tipo as u32 * 169 + a as u32 * 13 + b as u32
}

#[inline]
pub fn puntos(h: &Hand) -> u8 {
    h.iter().map(|&c| valor_juego(c)).sum()
}

#[inline]
pub fn tiene_juego(h: &Hand) -> bool {
    puntos(h) >= 31
}

#[inline]
pub fn clave_juego(h: &Hand) -> u32 {
    let p = puntos(h);
    if p < 31 {
        return 0;
    }
    let idx = ORDEN_JUEGO.iter().position(|&x| x == p).unwrap();
    (ORDEN_JUEGO.len() - idx) as u32
}

#[inline]
pub fn bonus_juego(h: &Hand) -> u8 {
    match puntos(h) {
        31 => 3,
        p if p > 31 => 2,
        _ => 0,
    }
}

#[inline]
pub fn clave(lance: Lance, h: &Hand) -> u32 {
    match lance {
        Lance::Grande => clave_grande(h),
        Lance::Chica => clave_chica(h),
        Lance::Pares => clave_pares(h),
        Lance::Juego => clave_juego(h),
        Lance::Punto => puntos(h) as u32,
    }
}

/// Asiento ganador entre `parts` (ya en orden de palabra desde la mano).
/// Solo se sustituye al mejor si la nueva mano es **estrictamente** mejor.
#[inline]
pub fn ganador(lance: Lance, parts: &[u8], cartas: &[Hand; 4]) -> u8 {
    let mut best = parts[0];
    let mut best_k = clave(lance, &cartas[best as usize]);
    for &s in &parts[1..] {
        let k = clave(lance, &cartas[s as usize]);
        if k > best_k {
            best = s;
            best_k = k;
        }
    }
    best
}

// ------------------------------------------------------------------ clases de mano (330)

fn class_table() -> &'static Vec<u16> {
    static TABLE: OnceLock<Vec<u16>> = OnceLock::new();
    TABLE.get_or_init(|| {
        // Mismo orden que itertools.combinations_with_replacement(range(8), 4) en mus_tables.py
        let mut t = vec![u16::MAX; 5usize.pow(8)];
        let mut id = 0u16;
        for a in 0..8 {
            for b in a..8 {
                for c in b..8 {
                    for d in c..8 {
                        let mut cnt = [0u8; 8];
                        for r in [a, b, c, d] {
                            cnt[r] += 1;
                        }
                        if cnt.iter().zip(RANK_COPIES.iter()).any(|(x, m)| x > m) {
                            continue;
                        }
                        t[counts_key(&cnt)] = id;
                        id += 1;
                    }
                }
            }
        }
        assert_eq!(id, 330);
        t
    })
}

#[inline]
fn counts_key(cnt: &[u8; 8]) -> usize {
    cnt.iter().rev().fold(0usize, |acc, &x| acc * 5 + x as usize)
}

/// Clase de mano 0..330 (abstracción sin pérdida; coincide con `mus_tables.py`).
pub fn hand_class(h: &Hand) -> u16 {
    let mut cnt = [0u8; 8];
    for &c in h {
        cnt[rank_idx(c) as usize] += 1;
    }
    class_table()[counts_key(&cnt)]
}

/// Clase a partir de los conteos por rango abstracto (A,4,5,6,7,S,C,R).
pub fn class_of_counts(cnt: &[u8; 8]) -> u16 {
    class_table()[counts_key(cnt)]
}

/// Una carta física representante de cada rango abstracto (el palo no importa en los lances).
pub const REP_CARD: [Card; 8] = [0, 3, 4, 5, 6, 7, 8, 9];

/// Conteos por rango de cada una de las 330 clases.
pub fn class_counts() -> &'static Vec<[u8; 8]> {
    static T: OnceLock<Vec<[u8; 8]>> = OnceLock::new();
    T.get_or_init(|| {
        let mut v = vec![[0u8; 8]; 330];
        for a in 0..8 {
            for b in a..8 {
                for c in b..8 {
                    for d in c..8 {
                        let mut cnt = [0u8; 8];
                        for r in [a, b, c, d] {
                            cnt[r] += 1;
                        }
                        if cnt.iter().zip(RANK_COPIES.iter()).all(|(x, m)| x <= m) {
                            v[class_of_counts(&cnt) as usize] = cnt;
                        }
                    }
                }
            }
        }
        v
    })
}

/// Mano representante (cartas físicas, quizá repetidas) de unos conteos: vale para evaluar lances.
pub fn rep_hand(cnt: &[u8; 8]) -> Hand {
    let mut h = [0u8; 4];
    let mut k = 0;
    for r in 0..8 {
        for _ in 0..cnt[r] {
            h[k] = REP_CARD[r];
            k += 1;
        }
    }
    h
}

// ------------------------------------------------------------------ señas

/// Señas tradicionales (vocabulario fijo). Solo se puede hacer una seña **verdadera**.
pub const SENAS: [&str; 11] = [
    "dos reyes",   // morderse el labio inferior
    "tres reyes",  // morderse el labio inferior de lado
    "dos ases",    // sacar la punta de la lengua de frente
    "tres ases",   // sacar la punta de la lengua de lado
    "medias",      // torcer los labios cerrados hacia un lado
    "duples",      // levantar las cejas
    "31",          // guiñar un ojo
    "30",          // alzar ambos hombros
    "29",          // alzar un hombro
    "ciego",       // cerrar ambos ojos
    "solomillo",   // beso sin sonido: tres reyes y un as
];
pub const N_SENAS: usize = SENAS.len();

/// Máscara (bit k = seña k) de las señas que son verdad para esta mano.
pub fn senas_verdaderas(h: &Hand) -> u16 {
    let mut reyes = 0;
    let mut ases = 0;
    for &c in h {
        match rank_idx(c) {
            7 => reyes += 1,
            0 => ases += 1,
            _ => {}
        }
    }
    let tp = tipo_pares(h);
    let p = puntos(h);
    let conds = [
        reyes == 2,
        reyes == 3,
        ases == 2,
        ases == 3,
        tp == 2,
        tp == 3,
        p == 31,
        p == 30,
        p == 29,
        tp == 0 && p < 29,
        reyes == 3 && ases == 1,
    ];
    conds.iter().enumerate().fold(0u16, |m, (k, &b)| if b { m | (1 << k) } else { m })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Construye una mano con cartas de números dados, repartiendo palos para no repetir.
    fn mano(nums: [u8; 4]) -> Hand {
        let mut used = [false; 40];
        nums.map(|n| {
            let idx = NUMEROS.iter().position(|&x| x == n).unwrap() as u8;
            let c = (0..4).map(|p| p * 10 + idx).find(|&c| !used[c as usize]).unwrap();
            used[c as usize] = true;
            c
        })
    }

    #[test]
    fn grande_y_chica() {
        assert!(clave_grande(&mano([12, 3, 12, 11])) > clave_grande(&mano([12, 12, 11, 10])));
        assert_eq!(clave_grande(&mano([12, 12, 3, 3])), clave_grande(&mano([3, 3, 12, 12])));
        assert!(clave_chica(&mano([1, 2, 1, 4])) > clave_chica(&mano([1, 1, 4, 5])));
        assert!(clave_chica(&mano([1, 1, 1, 1])) > clave_chica(&mano([1, 1, 1, 4])));
    }

    #[test]
    fn pares() {
        assert_eq!(tipo_pares(&mano([12, 3, 12, 3])), 3);
        assert_eq!(tipo_pares(&mano([12, 12, 11, 11])), 3);
        assert_eq!(tipo_pares(&mano([12, 12, 3, 5])), 2);
        assert_eq!(tipo_pares(&mano([2, 1, 5, 6])), 1);
        assert_eq!(tipo_pares(&mano([12, 11, 10, 7])), 0);
        // duples de reyes (4 reyes) > reyes y caballos > medias de reyes
        let rrrr = clave_pares(&mano([12, 12, 3, 3]));
        let rrcc = clave_pares(&mano([12, 12, 11, 11]));
        let medias = clave_pares(&mano([12, 12, 12, 1]));
        assert!(rrrr > rrcc && rrcc > medias);
    }

    #[test]
    fn juego() {
        let j31 = clave_juego(&mano([12, 11, 10, 1]));
        let j32 = clave_juego(&mano([12, 11, 10, 2]) /* 2 = as → 31 */);
        assert_eq!(j31, j32);
        let j40 = clave_juego(&mano([12, 12, 12, 12]));
        let j33 = clave_juego(&mano([12, 11, 7, 6]));
        assert!(j31 > j40 && j40 > j33 && j33 > 0);
        assert_eq!(bonus_juego(&mano([12, 11, 10, 1])), 3);
        assert_eq!(bonus_juego(&mano([12, 12, 12, 12])), 2);
    }

    #[test]
    fn clases() {
        assert_eq!(hand_class(&mano([1, 1, 1, 1])), 0);
        assert_eq!(hand_class(&mano([12, 12, 3, 3])), 329);
        assert_eq!(hand_class(&mano([2, 1, 2, 1])), 0);
    }

    #[test]
    fn senas() {
        let nombres = |m: u16| -> Vec<&str> { (0..N_SENAS).filter(|k| m & (1 << k) != 0).map(|k| SENAS[k]).collect() };
        // tres reyes y un as: solomillo, pero también tres reyes, medias y la 31
        assert_eq!(nombres(senas_verdaderas(&mano([12, 3, 12, 1]))), ["tres reyes", "medias", "31", "solomillo"]);
        assert_eq!(nombres(senas_verdaderas(&mano([12, 12, 1, 2]))), ["dos reyes", "dos ases", "duples"]);
        assert_eq!(nombres(senas_verdaderas(&mano([12, 11, 7, 4]))), ["31"]); // 10+10+7+4
        assert_eq!(nombres(senas_verdaderas(&mano([12, 11, 6, 4]))), ["30"]);
        assert_eq!(nombres(senas_verdaderas(&mano([12, 7, 5, 4]))), ["ciego"]); // 26, sin pares
        assert_eq!(nombres(senas_verdaderas(&mano([12, 12, 12, 3]))), ["duples"]); // 4 reyes = 40
    }
}
