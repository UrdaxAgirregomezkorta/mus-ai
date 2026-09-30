//! Evaluación duplicada: cada "pareja de partidas" usa la misma semilla (mismas cartas mano a
//! mano en cada silla) y se juega dos veces cambiando a los equipos de sitio. Así la suerte del
//! reparto se cancela y lo que queda es la diferencia de nivel.

use crate::bots::{make_bot, Bot};
use crate::state::*;

#[derive(Clone, Copy, Debug, Default)]
pub struct GameResult {
    pub ganador: u8, // pareja ganadora (0 = asientos 0 y 2)
    pub manos: u32,
    pub tantos: [u32; 2],
    pub vacas: [u8; 2],
}

/// Juega una partida completa. `bots[s]` juega en el asiento `s`. Mano fija en el asiento 0 y
/// sin mano corrida, para que las dos partidas de una pareja sean simétricas.
pub fn play_game(bots: &mut [Box<dyn Bot>], cfg: Config, seed: u64) -> GameResult {
    let mut s = MusState::with_config(cfg, seed, Some(0), Some(false), None).unwrap();
    let mut r = GameResult::default();
    let mut manos = 0;
    while !s.is_terminal() {
        let seat = s.turno.unwrap() as usize;
        let a = bots[seat].act(&s);
        s.apply(a).unwrap_or_else(|e| panic!("el bot del asiento {seat} jugó ilegal: {e}"));
        if s.manos_terminadas > manos {
            manos = s.manos_terminadas;
            for c in &s.ultima_mano_cobros {
                r.tantos[c.pareja as usize] += c.tantos as u32;
            }
        }
    }
    r.ganador = s.ganador.unwrap();
    r.manos = s.manos_terminadas;
    r.vacas = s.vacas;
    r
}

#[derive(Clone, Debug, Default)]
pub struct MatchResult {
    pub parejas: u64,
    pub partidas: u64,
    pub victorias_a: u64,
    pub manos: u64,
    pub tantos_a: u64,
    pub tantos_b: u64,
    pub vacas_a: u64,
    pub vacas_b: u64,
    /// Suma y suma de cuadrados de la puntuación por pareja (victorias de A: 0, 1 o 2).
    suma: u64,
    suma2: u64,
}

impl MatchResult {
    /// % de partidas ganadas por A.
    pub fn win_rate(&self) -> f64 {
        self.victorias_a as f64 / self.partidas.max(1) as f64
    }
    /// Margen del intervalo de confianza del 95 % para `win_rate` (varianza por parejas).
    pub fn ci95(&self) -> f64 {
        let n = self.parejas.max(1) as f64;
        let m = self.suma as f64 / n;
        let var = (self.suma2 as f64 / n - m * m).max(0.0) * n / (n - 1.0).max(1.0);
        1.96 * (var / n).sqrt() / 2.0
    }
    /// Diferencia de tantos por mano a favor de A.
    pub fn tantos_por_mano(&self) -> f64 {
        (self.tantos_a as f64 - self.tantos_b as f64) / self.manos.max(1) as f64
    }
    fn add(&mut self, o: &MatchResult) {
        self.parejas += o.parejas;
        self.partidas += o.partidas;
        self.victorias_a += o.victorias_a;
        self.manos += o.manos;
        self.tantos_a += o.tantos_a;
        self.tantos_b += o.tantos_b;
        self.vacas_a += o.vacas_a;
        self.vacas_b += o.vacas_b;
        self.suma += o.suma;
        self.suma2 += o.suma2;
    }
}

fn mix(a: u64, b: u64) -> u64 {
    let mut z = a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z ^ (z >> 31)
}

/// Enfrenta al bot `a` contra el bot `b` en `n_parejas` parejas de partidas duplicadas.
pub fn duplicate_match(
    a: &str,
    b: &str,
    n_parejas: u64,
    seed: u64,
    cfg: Config,
    hilos: usize,
) -> Result<MatchResult, String> {
    make_bot(a, 0)?;
    make_bot(b, 0)?;
    let hilos = if hilos == 0 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    } else {
        hilos
    }
    .max(1);
    let mut total = MatchResult::default();
    std::thread::scope(|sc| {
        let handles: Vec<_> = (0..hilos)
            .map(|h| {
                sc.spawn(move || {
                    let mut r = MatchResult::default();
                    let mut i = h as u64;
                    while i < n_parejas {
                        let game_seed = mix(seed, i);
                        let mut score = 0u64;
                        for vuelta in 0..2u64 {
                            // vuelta 0: A en 0 y 2; vuelta 1: A en 1 y 3 (mismas cartas por silla)
                            let mut bots: Vec<Box<dyn Bot>> = (0..4u64)
                                .map(|seat| {
                                    let es_a = (seat % 2 == 0) == (vuelta == 0);
                                    let bs = mix(game_seed, 10 + vuelta * 4 + seat);
                                    make_bot(if es_a { a } else { b }, bs).unwrap()
                                })
                                .collect();
                            let g = play_game(&mut bots, cfg, game_seed);
                            let pa = vuelta as usize; // pareja en la que juega A
                            r.partidas += 1;
                            r.manos += g.manos as u64;
                            r.tantos_a += g.tantos[pa] as u64;
                            r.tantos_b += g.tantos[1 - pa] as u64;
                            r.vacas_a += g.vacas[pa] as u64;
                            r.vacas_b += g.vacas[1 - pa] as u64;
                            if g.ganador as usize == pa {
                                r.victorias_a += 1;
                                score += 1;
                            }
                        }
                        r.parejas += 1;
                        r.suma += score;
                        r.suma2 += score * score;
                        i += hilos as u64;
                    }
                    r
                })
            })
            .collect();
        for h in handles {
            total.add(&h.join().unwrap());
        }
    });
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::Hand;

    /// Dos partidas con la misma semilla reciben las mismas cartas en cada mano,
    /// aunque se juegue de forma distinta.
    #[test]
    fn duplicado_reparte_igual() {
        let cfg = Config { senas: true, ..Config::default() };
        let repartos = |bot: &str, bot_seed: u64| -> Vec<[Hand; 4]> {
            let mut s = MusState::with_config(cfg, 42, Some(0), Some(false), None).unwrap();
            let mut bots: Vec<Box<dyn Bot>> = (0..4).map(|i| make_bot(bot, bot_seed + i).unwrap()).collect();
            let mut v = vec![s.cartas];
            let mut n = s.manos_terminadas;
            while !s.is_terminal() {
                let a = bots[s.turno.unwrap() as usize].act(&s);
                s.apply(a).unwrap();
                if s.manos_terminadas > n && !s.is_terminal() {
                    n = s.manos_terminadas;
                    v.push(s.cartas);
                }
            }
            v
        };
        let x = repartos("aleatorio", 1);
        let y = repartos("heuristico", 99);
        let comunes = x.len().min(y.len());
        assert!(comunes >= 2);
        assert_eq!(x[..comunes], y[..comunes]);
    }

    #[test]
    fn heuristico_gana_al_aleatorio() {
        let cfg = Config { senas: true, ..Config::default() };
        let r = duplicate_match("heuristico", "aleatorio", 200, 1, cfg, 0).unwrap();
        assert!(r.win_rate() - r.ci95() > 0.75, "win rate {:.3} ± {:.3}", r.win_rate(), r.ci95());
    }

    #[test]
    fn espejo_equilibrado() {
        let cfg = Config { senas: true, ..Config::default() };
        let r = duplicate_match("heuristico", "heuristico", 400, 2, cfg, 0).unwrap();
        assert!((r.win_rate() - 0.5).abs() < r.ci95() + 0.03, "win rate {:.3} ± {:.3}", r.win_rate(), r.ci95());
    }
}
