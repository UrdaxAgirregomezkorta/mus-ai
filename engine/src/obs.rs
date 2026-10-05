//! Observación de un jugador: **solo** lo que ese asiento puede saber legítimamente.
//!
//! Todo se expresa desde su punto de vista, con asientos relativos:
//! `0 = yo, 1 = rival de mi derecha (habla después de mí), 2 = compañero, 3 = otro rival`.
//!
//! Se produce en dos partes:
//! - `flat`: vector de `OBS_DIM` floats con bloques fijos (ver `OBS_LAYOUT`).
//! - `tokens`: historial público de la mano en curso, `MAX_TOKENS × TOKEN_DIM`, para un
//!   transformer pequeño, más su número real de tokens.
//! - `hand_class`: la clase 0..330 de mi mano, para una capa de embedding.
//!
//! Incluye las cartas concretas que **yo** he tirado y cuántas quedan en el mazo y en la pila
//! de descartes (si el mazo se acaba, se roba de los descartes: casi todo cartas malas).
//!
//! Qué NO entra nunca: cartas de los otros tres, orden o contenido del mazo, generador
//! aleatorio, **qué** cartas se descartó cada uno (solo **cuántas**), las señas rivales que
//! no ha pillado (ni siquiera si las hubo) ni si a él le han pillado las suyas. Lo garantiza el test
//! `obs_no_filtra_informacion_oculta`, que cambia toda la información oculta y exige que la
//! observación salga idéntica.

use crate::cards::*;
use crate::hands::*;
use crate::state::*;

pub const MAX_RONDAS_OBS: usize = 5; // rondas de mus distinguidas (la 5ª agrupa el resto)
pub const MAX_TOKENS: usize = 64;
pub const TOKEN_DIM: usize = 35;
/// Señas vistas en la ronda de mus actual: 4 asientos relativos × 11 señas.
pub const SENAS_DIM: usize = 4 * N_SENAS;

/// (nombre, tamaño) de cada bloque del vector plano, en orden.
pub const OBS_LAYOUT: &[(&str, usize)] = &[
    ("mano_conteo_rangos", 8),
    ("mano_rango_por_posicion", 32),
    ("mano_tipo_pares", 4),
    ("mano_juego", 10),
    ("posicion", 10),
    ("marcador", 20),
    ("vacas", 7),
    ("fase", 15),
    ("descartes_publicos", 4 * MAX_RONDAS_OBS),
    ("declaraciones", 10),
    ("resultados_lances", 5 * 9),
    ("apuesta_vigente", 9),
    ("senas", SENAS_DIM),
    // Añadidos el 05/10/2026 al final (los modelos anteriores usan solo los primeros 234).
    ("mis_descartes", 8),
    ("mazo", 3),
];

/// Posición de un bloque dentro del vector plano.
pub fn block_offset(name: &str) -> usize {
    let mut off = 0;
    for &(n, len) in OBS_LAYOUT {
        if n == name {
            return off;
        }
        off += len;
    }
    panic!("bloque desconocido: {name}");
}

/// Tamaño de la observación antes de añadir `mis_descartes` y `mazo`.
pub const OBS_DIM_V1: usize = 234;

pub const OBS_DIM: usize = {
    let mut total = 0;
    let mut i = 0;
    while i < OBS_LAYOUT.len() {
        total += OBS_LAYOUT[i].1;
        i += 1;
    }
    total
};

#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    pub flat: Vec<f32>,
    pub tokens: Vec<f32>, // MAX_TOKENS * TOKEN_DIM, relleno con ceros
    pub n_tokens: usize,
    pub hand_class: u16,
}

struct W {
    v: Vec<f32>,
}

impl W {
    #[inline]
    fn push(&mut self, x: f32) {
        self.v.push(x);
    }
    #[inline]
    fn flag(&mut self, b: bool) {
        self.v.push(b as u8 as f32);
    }
    #[inline]
    fn one_hot(&mut self, idx: Option<usize>, n: usize) {
        for i in 0..n {
            self.v.push((Some(i) == idx) as u8 as f32);
        }
    }
    #[inline]
    fn zeros(&mut self, n: usize) {
        self.v.extend(std::iter::repeat(0.0).take(n));
    }
}

#[inline]
fn rel(seat: u8, x: u8) -> usize {
    ((x + 4 - seat) % 4) as usize
}

/// Categoría pública de una acción (el descarte se reduce a "descarte" + nº de cartas).
fn categoria(a: Action) -> (usize, f32) {
    match a {
        Action::Mus => (0, 0.0),
        Action::NoHayMus => (1, 0.0),
        Action::Descarte(m) => (2, m.count_ones() as f32 / 4.0),
        Action::Paso => (3, 0.0),
        Action::Envido(n) => (4, n as f32 / 40.0),
        Action::Reenvido(n) => (5, n as f32 / 40.0),
        Action::Ordago => (6, 1.0),
        Action::Quiero => (7, 0.0),
        Action::NoQuiero => (8, 0.0),
        Action::SinSena | Action::Sena(_) => (9, 0.0),
    }
}

pub fn encode(s: &MusState, seat: u8) -> Observation {
    let mut w = W { v: Vec::with_capacity(OBS_DIM) };
    let me = seat as usize;
    let my_team = seat % 2;
    let hand = &s.cartas[me];

    // --- mi mano -------------------------------------------------------------------------
    let mut cnt = [0u8; 8];
    for &c in hand {
        cnt[rank_idx(c) as usize] += 1;
    }
    for &n in &cnt {
        w.push(n as f32 / 4.0);
    }
    for &c in hand {
        // necesario para que la red sepa a qué carta se refiere cada bit del descarte
        w.one_hot(Some(rank_idx(c) as usize), 8);
    }
    w.one_hot(Some(tipo_pares(hand) as usize), 4);
    let p = puntos(hand);
    w.flag(p >= 31);
    w.one_hot(ORDEN_JUEGO.iter().position(|&x| x == p), 8);
    w.push(if p < 31 { p as f32 / 30.0 } else { 0.0 });

    // --- posición ------------------------------------------------------------------------
    w.one_hot(Some(rel(seat, s.mano)), 4);
    w.flag(s.corrida);
    w.flag(s.turno == Some(seat));
    w.one_hot(s.turno.map(|t| rel(seat, t)), 4);

    // --- marcador ------------------------------------------------------------------------
    let mine = s.tantos[my_team as usize].min(39);
    let opp = s.tantos[1 - my_team as usize].min(39);
    w.push(mine as f32 / 40.0);
    w.push(opp as f32 / 40.0);
    w.one_hot(Some(mine as usize / 5), 8);
    w.one_hot(Some(opp as usize / 5), 8);
    w.push((TANTOS_VACA - mine) as f32 / 40.0);
    w.push((TANTOS_VACA - opp) as f32 / 40.0);
    w.one_hot(Some(s.vacas[my_team as usize].min(2) as usize), 3);
    w.one_hot(Some(s.vacas[1 - my_team as usize].min(2) as usize), 3);
    w.flag(s.vacas_para_ganar == 3);

    // --- fase ----------------------------------------------------------------------------
    w.one_hot(Some(s.fase as usize), 5);
    w.one_hot(s.lance.map(|l| l as usize), 5);
    w.one_hot(Some((s.ronda_mus as usize).min(MAX_RONDAS_OBS - 1)), MAX_RONDAS_OBS);

    // --- descartes públicos: cuántas cartas pidió cada uno en cada ronda -----------------
    let mut desc = [[0f32; MAX_RONDAS_OBS]; 4];
    for e in &s.hist {
        if let Some(Action::Descarte(m)) = Action::from_id(e.action) {
            let r = (e.ronda_mus as usize).min(MAX_RONDAS_OBS - 1);
            desc[rel(seat, e.seat)][r] = m.count_ones() as f32 / 4.0;
        }
    }
    for row in &desc {
        for &x in row {
            w.push(x);
        }
    }

    // --- declaraciones (obligatorias y públicas) -----------------------------------------
    for decl in [s.decl_pares, s.decl_juego] {
        w.flag(decl.is_some());
        let mut v = [0.0f32; 4];
        if let Some(d) = decl {
            for x in 0..4u8 {
                v[rel(seat, x)] = d[x as usize] as u8 as f32;
            }
        }
        for x in v {
            w.push(x);
        }
    }

    // --- lances ya cerrados en esta mano -------------------------------------------------
    let mut res: [Option<&Resultado>; 5] = [None; 5];
    for r in &s.resultados {
        res[r.lance as usize] = Some(r);
    }
    for r in res {
        match r {
            None => w.zeros(9),
            Some(r) => {
                w.flag(true);
                let t = match r.tipo {
                    TipoRes::EnPaso => 0,
                    TipoRes::Querido => 1,
                    TipoRes::NoQuerido => 2,
                    TipoRes::SinApuesta => 3,
                };
                w.one_hot(Some(t), 4);
                w.push(r.apuesta as f32 / 40.0);
                w.flag(r.tipo == TipoRes::NoQuerido && r.pareja == my_team);
                let parts = r.parts.as_slice();
                w.push(parts.iter().filter(|&&x| x % 2 == my_team).count() as f32 / 2.0);
                w.push(parts.iter().filter(|&&x| x % 2 != my_team).count() as f32 / 2.0);
            }
        }
    }

    // --- apuesta en curso ----------------------------------------------------------------
    match &s.apuesta {
        None => w.zeros(9),
        Some(ap) => {
            w.push(ap.tantos as f32 / 40.0);
            w.push(ap.deje as f32 / 40.0);
            w.flag(ap.apostadora.is_some());
            w.flag(ap.apostadora == Some(my_team));
            w.flag(ap.ordago);
            w.flag(ap.parts.as_slice().contains(&seat));
            w.flag(ap.parts.as_slice().contains(&((seat + 2) % 4)));
            w.push(ap.por_hablar.as_slice().len() as f32 / 4.0);
            w.flag(ap.por_hablar.as_slice().contains(&((seat + 2) % 4)));
        }
    }

    // --- señas que he visto en esta ronda de mus (las de cartas anteriores ya no valen) ---
    let mut senas = [0f32; SENAS_DIM];
    for e in &s.hist {
        if e.vis & (1 << seat) != 0 && e.ronda_mus == s.ronda_mus {
            if let Some(Action::Sena(k)) = Action::from_id(e.action) {
                senas[rel(seat, e.seat) * N_SENAS + k as usize] = 1.0;
            }
        }
    }
    for x in senas {
        w.push(x);
    }

    // --- qué cartas he tirado yo en esta mano (de los demás solo sé cuántas) -------------
    for &n in &s.tiradas[me] {
        w.push((n as f32 / 8.0).min(1.0));
    }

    // --- baraja: cartas que quedan en el mazo, en la pila de descartes y si se rebarajó ---
    let (mazo, pila, rebarajes) = s.deck_info();
    w.push(mazo as f32 / 40.0);
    w.push(pila as f32 / 40.0);
    w.flag(rebarajes > 0);
    debug_assert_eq!(w.v.len(), OBS_DIM);

    // --- historial de la mano como tokens ------------------------------------------------
    let mut tokens = vec![0f32; MAX_TOKENS * TOKEN_DIM];
    // Solo los eventos que este asiento ha visto (todo es público salvo las señas).
    let visibles: Vec<&Evento> = s.hist.iter().filter(|e| e.vis & (1 << seat) != 0).collect();
    let start = visibles.len().saturating_sub(MAX_TOKENS);
    let mut total_lance = 0f32;
    let mut lance_prev = 255u8;
    let mut n_tokens = 0;
    for (i, e) in visibles.iter().enumerate() {
        if e.lance != lance_prev {
            total_lance = 0.0;
            lance_prev = e.lance;
        }
        let a = Action::from_id(e.action).unwrap();
        match a {
            Action::Envido(n) => total_lance = n as f32 / 40.0,
            Action::Reenvido(n) => total_lance += n as f32 / 40.0,
            Action::Ordago => total_lance = 1.0,
            _ => {}
        }
        if i < start {
            continue;
        }
        let t = &mut tokens[n_tokens * TOKEN_DIM..(n_tokens + 1) * TOKEN_DIM];
        let (cat, amount) = categoria(a);
        t[rel(seat, e.seat)] = 1.0; // 0..4
        t[4 + if e.lance == 255 { 5 } else { e.lance as usize }] = 1.0; // 4..10
        t[10 + cat] = 1.0; // 10..20
        if let Action::Sena(k) = a {
            t[20 + k as usize] = 1.0; // 20..31
        }
        t[31] = amount;
        t[32] = total_lance;
        t[33] = (e.ronda_mus as f32 / 4.0).min(1.0);
        t[34] = (e.seat % 2 == my_team) as u8 as f32;
        n_tokens += 1;
    }

    Observation { flat: w.v, tokens, n_tokens, hand_class: hand_class(hand) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn partidas<F: FnMut(&MusState)>(n: u64, mut f: F) {
        let mut rng = Rng::new(99);
        for g in 0..n {
            let cfg = Config { mejor_de: if g % 4 == 0 { 5 } else { 3 }, senas: g % 2 == 0, p_pillar: 0.3 };
            let mut s = MusState::with_config(cfg, g, None, None, None).unwrap();
            while !s.is_terminal() {
                f(&s);
                let a = random_biased_action(&s, &mut rng);
                s.apply(a).unwrap();
            }
        }
    }

    #[test]
    fn dimensiones() {
        let s = MusState::new(3, 1, None, None, None).unwrap();
        let o = encode(&s, 0);
        assert_eq!(o.flat.len(), OBS_DIM);
        assert_eq!(o.tokens.len(), MAX_TOKENS * TOKEN_DIM);
        assert!(o.flat.iter().all(|x| x.is_finite() && *x >= 0.0 && *x <= 1.0));
    }

    /// Cambiar TODO lo que un asiento no puede ver no debe cambiar su observación.
    #[test]
    fn obs_no_filtra_informacion_oculta() {
        let mut rng = Rng::new(123);
        let mut comprobaciones = 0u64;
        partidas(400, |s| {
            for seat in 0..4u8 {
                let a = encode(s, seat);
                for _ in 0..2 {
                    let t = s.scramble_hidden_unchecked(seat, &mut rng);
                    assert_eq!(t.cartas[seat as usize], s.cartas[seat as usize]);
                    let b = encode(&t, seat);
                    assert_eq!(a, b, "fuga de información en el asiento {seat}");
                    comprobaciones += 1;
                }
            }
        });
        assert!(comprobaciones > 50_000, "{comprobaciones}");
    }

    /// Y lo que sí puede ver (su propia mano) sí debe cambiarla: el test anterior no es trivial.
    #[test]
    fn obs_cambia_con_la_mano_propia() {
        let mut rng = Rng::new(321);
        let mut distintas = 0;
        partidas(50, |s| {
            let a = encode(s, 0);
            let t = s.scramble_hidden_unchecked(1, &mut rng); // cambia las cartas del asiento 0
            if hand_class(&t.cartas[0]) != hand_class(&s.cartas[0]) {
                assert_ne!(a, encode(&t, 0));
                distintas += 1;
            }
        });
        assert!(distintas > 100);
    }

    /// El compañero siempre ve mi seña; un rival solo si la pilla.
    #[test]
    fn senas_las_ve_quien_debe() {
        let (mut vistas_rival, mut total) = (0u32, 0u32);
        partidas(200, |s| {
            if !s.senas {
                return;
            }
            for e in &s.hist {
                if let Some(Action::Sena(k)) = Action::from_id(e.action) {
                    if e.ronda_mus != s.ronda_mus {
                        continue;
                    }
                    let socio = (e.seat + 2) % 4;
                    let o = encode(s, socio);
                    let base = block_offset("senas");
                    assert_eq!(o.flat[base + 2 * N_SENAS + k as usize], 1.0, "el compañero no ve la seña");
                    for rival in [(e.seat + 1) % 4, (e.seat + 3) % 4] {
                        total += 1;
                        let vista = encode(s, rival).flat[base + rel(rival, e.seat) * N_SENAS + k as usize] == 1.0;
                        assert_eq!(vista, e.vis & (1 << rival) != 0);
                        vistas_rival += vista as u32;
                    }
                }
            }
        });
        let frac = vistas_rival as f64 / total as f64;
        assert!(total > 1000 && (frac - 0.3).abs() < 0.05, "pilladas {frac:.3} de {total}");
    }

    /// Saber qué he tirado yo y el estado del mazo llega a la observación.
    #[test]
    fn ve_sus_descartes_y_el_mazo() {
        let base = block_offset("mis_descartes");
        let mut vistos = 0;
        partidas(100, |s| {
            for seat in 0..4u8 {
                let o = encode(s, seat);
                let mias: u8 = s.tiradas[seat as usize].iter().sum();
                let suma: f32 = o.flat[base..base + 8].iter().sum();
                assert!((suma * 8.0 - mias as f32).abs() < 1e-3 || mias > 8);
                let (mazo, pila, _) = s.deck_info();
                assert!((o.flat[base + 8] - mazo as f32 / 40.0).abs() < 1e-6);
                assert!((o.flat[base + 9] - pila as f32 / 40.0).abs() < 1e-6);
                vistos += (mias > 0) as u32;
            }
        });
        assert!(vistos > 100);
    }

    /// Los descartes de los demás solo aportan cuántas cartas, nunca cuáles.
    #[test]
    fn tokens_de_descarte_solo_cuentan_cartas() {
        partidas(100, |s| {
            let o = encode(s, 0);
            for k in 0..o.n_tokens {
                let t = &o.tokens[k * TOKEN_DIM..(k + 1) * TOKEN_DIM];
                if t[12] == 1.0 {
                    assert!([0.25, 0.5, 0.75, 1.0].contains(&t[31]));
                }
            }
        });
    }
}
