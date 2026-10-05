//! Reglas del mus (4 jugadores, parejas 0-2 y 1-3), traducción fiel de `musarena/engine.py`
//! y `docs/reglas.md`. El estado es un valor `Clone` barato (sin punteros compartidos), apto
//! para self-play masivo y para búsqueda.
//!
//! ## Codificación de acciones (99 ids, máscara legal en un `u128`)
//! | id        | acción                                               |
//! |-----------|------------------------------------------------------|
//! | 0         | Mus                                                  |
//! | 1         | No hay mus                                           |
//! | 2..=16    | Descarte: id = 1 + máscara (bit i = carta i de la mano ordenada) |
//! | 17        | Paso                                                 |
//! | 18..=56   | Envido N (N = 2..40): id = 16 + N                    |
//! | 57..=95   | Reenvido N (N = 2..40): id = 55 + N                  |
//! | 96        | Órdago                                               |
//! | 97        | Quiero                                               |
//! | 98        | No quiero                                            |
//! | 99        | Sin seña (solo con señas activadas)                  |
//! | 100..=110 | Seña k (k = 0..11, ver `hands::SENAS`): id = 100 + k |
//!
//! La abstracción de apuestas para RL (p. ej. envidos {2,5,10}) se aplica **encima**
//! filtrando esta máscara; el motor siempre admite el reglamento completo.
//!
//! ## Señas (opcionales, `Config::senas`)
//! Tras cada reparto y tras cada ronda de descartes hay una fase de señas: desde la mano,
//! cada jugador hace una seña **verdadera** de su mano o ninguna. El compañero siempre la
//! ve; cada rival la pilla con probabilidad `p_pillar` (azar oculto: quien no la pilla no
//! sabe ni que hubo seña). Con señas desactivadas el motor es idéntico a musarena.

use crate::cards::*;
use crate::hands::*;
use crate::rng::Rng;

pub const TANTOS_VACA: u8 = 40;
pub const APUESTA_MAX: u8 = 40;
pub const NUM_ACTIONS: usize = 111;

pub const A_MUS: u16 = 0;
pub const A_NO_HAY_MUS: u16 = 1;
pub const A_PASO: u16 = 17;
pub const A_ORDAGO: u16 = 96;
pub const A_QUIERO: u16 = 97;
pub const A_NO_QUIERO: u16 = 98;
pub const A_SIN_SENA: u16 = 99;
pub const A_SENA0: u16 = 100;

/// Visibilidad de un evento: bit s = el asiento s lo ha visto.
pub const VIS_TODOS: u8 = 0b1111;

/// Opciones de la partida.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub mejor_de: u8,
    pub senas: bool,
    pub p_pillar: f32,
}

impl Default for Config {
    fn default() -> Self {
        Config { mejor_de: 3, senas: false, p_pillar: 0.2 }
    }
}

const LANCES: [Lance; 4] = [Lance::Grande, Lance::Chica, Lance::Pares, Lance::Juego];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Action {
    Mus,
    NoHayMus,
    Descarte(u8),
    Paso,
    Envido(u8),
    Reenvido(u8),
    Ordago,
    Quiero,
    NoQuiero,
    SinSena,
    Sena(u8),
}

impl Action {
    pub fn id(self) -> u16 {
        match self {
            Action::Mus => A_MUS,
            Action::NoHayMus => A_NO_HAY_MUS,
            Action::Descarte(m) => 1 + m as u16,
            Action::Paso => A_PASO,
            Action::Envido(n) => 16 + n as u16,
            Action::Reenvido(n) => 55 + n as u16,
            Action::Ordago => A_ORDAGO,
            Action::Quiero => A_QUIERO,
            Action::NoQuiero => A_NO_QUIERO,
            Action::SinSena => A_SIN_SENA,
            Action::Sena(k) => A_SENA0 + k as u16,
        }
    }

    pub fn from_id(id: u16) -> Option<Action> {
        Some(match id {
            0 => Action::Mus,
            1 => Action::NoHayMus,
            2..=16 => Action::Descarte((id - 1) as u8),
            17 => Action::Paso,
            18..=56 => Action::Envido((id - 16) as u8),
            57..=95 => Action::Reenvido((id - 55) as u8),
            96 => Action::Ordago,
            97 => Action::Quiero,
            98 => Action::NoQuiero,
            99 => Action::SinSena,
            100..=110 => Action::Sena((id - A_SENA0) as u8),
            _ => return None,
        })
    }

    pub fn name(self) -> String {
        match self {
            Action::Mus => "Mus".into(),
            Action::NoHayMus => "No hay mus".into(),
            Action::Descarte(m) => format!("Descarte {:04b}", m),
            Action::Paso => "Paso".into(),
            Action::Envido(2) => "Envido".into(),
            Action::Envido(n) => format!("Envido {n}"),
            Action::Reenvido(n) => format!("Reenvido {n}"),
            Action::Ordago => "Órdago".into(),
            Action::Quiero => "Quiero".into(),
            Action::NoQuiero => "No quiero".into(),
            Action::SinSena => "Sin seña".into(),
            Action::Sena(k) => format!("Seña: {}", SENAS[k as usize]),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Fase {
    Mus = 0,
    Descarte = 1,
    Lance = 2,
    Fin = 3,
    Senas = 4,
}

impl Fase {
    /// Mismos textos que `musarena.state.Fase.value` (más "señas", que musarena no tiene).
    pub fn name(self) -> &'static str {
        match self {
            Fase::Mus => "mus",
            Fase::Descarte => "descarte",
            Fase::Lance => "lance",
            Fase::Fin => "fin de la partida",
            Fase::Senas => "señas",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TipoRes {
    EnPaso,
    Querido,
    NoQuerido,
    SinApuesta,
}

/// Lista ordenada de hasta 4 asientos, sin reservas de memoria.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seats {
    s: [u8; 4],
    n: u8,
}

impl Seats {
    #[inline]
    pub fn push(&mut self, x: u8) {
        self.s[self.n as usize] = x;
        self.n += 1;
    }
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.s[..self.n as usize]
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
    #[inline]
    pub fn first(&self) -> u8 {
        self.s[0]
    }
    #[inline]
    pub fn pop_front(&mut self) {
        self.s.copy_within(1.., 0);
        self.n -= 1;
    }
    #[inline]
    pub fn filter(&self, f: impl Fn(u8) -> bool) -> Seats {
        let mut out = Seats::default();
        for &x in self.as_slice() {
            if f(x) {
                out.push(x);
            }
        }
        out
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Resultado {
    pub lance: Lance,
    pub tipo: TipoRes,
    pub parts: Seats,
    pub apuesta: u8,
    pub pareja: u8, // pareja ganadora, solo en NoQuerido
}

#[derive(Clone, Copy, Debug)]
pub struct Apuesta {
    pub parts: Seats,
    pub por_hablar: Seats,
    pub tantos: u8,
    pub deje: u8,
    pub apostadora: Option<u8>,
    pub ordago: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cobro {
    pub pareja: u8,
    pub tantos: u8,
    pub lance: Lance,
}

/// Evento de la mano en curso. `lance` = 255 en fase de mus/descarte.
/// Ojo: el id de un descarte revela posiciones en la mano ordenada; el codificador de
/// observaciones solo debe exponer a los rivales **cuántas** cartas se descartaron.
#[derive(Clone, Copy, Debug)]
pub struct Evento {
    pub seat: u8,
    pub action: u16,
    pub lance: u8,
    pub ronda_mus: u8,
    /// Quién ha visto el evento (bit por asiento). Todo es público salvo las señas.
    pub vis: u8,
}

// ------------------------------------------------------------------------------ baraja

#[derive(Clone, Debug)]
pub struct Deck {
    mazo: [Card; N_CARDS],
    n_mazo: u8,
    desc: [Card; N_CARDS],
    n_desc: u8,
    /// Veces que, en esta mano, se acabó el mazo y se barajaron los descartes (público).
    rebarajes: u8,
}

impl Deck {
    fn from_cards(cards: &[Card], rng: &mut Rng) -> Self {
        let mut d = Deck { mazo: [0; N_CARDS], n_mazo: cards.len() as u8, desc: [0; N_CARDS], n_desc: 0, rebarajes: 0 };
        d.mazo[..cards.len()].copy_from_slice(cards);
        rng.shuffle(&mut d.mazo[..cards.len()]);
        d
    }

    fn fresh(rng: &mut Rng) -> Self {
        let all: Vec<Card> = (0..N_CARDS as u8).collect();
        Deck::from_cards(&all, rng)
    }

    /// Roba del final del mazo; si se acaba, se barajan los descartes (nunca las manos).
    fn robar(&mut self, rng: &mut Rng) -> Card {
        if self.n_mazo == 0 {
            assert!(self.n_desc > 0, "no quedan cartas en el mazo ni en los descartes");
            let n = self.n_desc as usize;
            self.mazo[..n].copy_from_slice(&self.desc[..n]);
            self.n_mazo = self.n_desc;
            self.n_desc = 0;
            self.rebarajes = self.rebarajes.saturating_add(1);
            rng.shuffle(&mut self.mazo[..n]);
        }
        self.n_mazo -= 1;
        self.mazo[self.n_mazo as usize]
    }

    fn descartar(&mut self, c: Card) {
        self.desc[self.n_desc as usize] = c;
        self.n_desc += 1;
    }

    /// Retira una carta concreta del mazo (o, si ya se rebarajó, de los descartes).
    /// Se usa con el azar forzado para que la contabilidad de la baraja siga siendo exacta.
    fn take_specific(&mut self, c: Card) -> Result<(), String> {
        let n = self.n_mazo as usize;
        if let Some(i) = self.mazo[..n].iter().position(|&x| x == c) {
            self.mazo.copy_within(i + 1..n, i);
            self.n_mazo -= 1;
            return Ok(());
        }
        let n = self.n_desc as usize;
        if let Some(i) = self.desc[..n].iter().position(|&x| x == c) {
            self.desc.copy_within(i + 1..n, i);
            self.n_desc -= 1;
            return Ok(());
        }
        Err(format!("robo forzado imposible: la carta {c} no está en el mazo ni en los descartes"))
    }

    pub fn len_mazo(&self) -> u8 {
        self.n_mazo
    }

    pub fn len_descartes(&self) -> u8 {
        self.n_desc
    }

    pub fn rebarajes(&self) -> u8 {
        self.rebarajes
    }
}

// ------------------------------------------------------------------------------ estado

#[derive(Clone, Debug)]
pub struct MusState {
    pub vacas_para_ganar: u8,
    pub senas: bool,
    pub p_pillar: f32,
    senas_hechas: u8,
    /// Semilla de la partida: el reparto de la mano k depende solo de (semilla, k), así dos
    /// partidas con la misma semilla reciben las mismas cartas mano a mano (evaluación duplicada).
    seed: u64,
    rng: Rng,
    deck: Deck,
    pub mano: u8,
    pub corrida: bool,
    pub numero_mano: u32,
    pub tantos: [u8; 2],
    pub vacas: [u8; 2],
    pub fase: Fase,
    pub turno: Option<u8>,
    pub cartas: [Hand; 4],
    mus_pedidos: u8,
    descartes_hechos: u8,
    pub ronda_mus: u8,
    next_lance: u8,
    pub lance: Option<Lance>,
    pub apuesta: Option<Apuesta>,
    pub resultados: Vec<Resultado>,
    pub cobros: Vec<Cobro>,
    pub ultima_mano_cobros: Vec<Cobro>,
    pub ultima_mano_cartas: [Hand; 4],
    pub decl_pares: Option<[bool; 4]>,
    pub decl_juego: Option<[bool; 4]>,
    /// Cartas tiradas en los descartes de esta mano, por asiento y rango abstracto.
    /// Cada jugador solo conoce las suyas (de los demás solo se sabe cuántas).
    pub tiradas: [[u8; 8]; 4],
    pub hist: Vec<Evento>,
    pub ganador: Option<u8>,
    pub manos_terminadas: u32,
    forced_deal: Option<[Hand; 4]>,
    forced_draws: Vec<Card>,
}

#[inline]
fn pareja(asiento: u8) -> u8 {
    asiento % 2
}

#[inline]
fn siguiente(asiento: u8) -> u8 {
    (asiento + 1) % 4
}

impl MusState {
    /// Partida nueva con la primera mano ya repartida (semántica de `musarena.nueva_partida`).
    /// `deal` fuerza el primer reparto (tests diferenciales, posiciones preparadas).
    pub fn new(
        mejor_de: u8,
        seed: u64,
        mano: Option<u8>,
        corrida: Option<bool>,
        deal: Option<[Hand; 4]>,
    ) -> Result<Self, String> {
        let cfg = Config { mejor_de, ..Config::default() };
        MusState::with_config(cfg, seed, mano, corrida, deal)
    }

    /// Como `new`, pero con todas las opciones (p. ej. señas).
    pub fn with_config(
        cfg: Config,
        seed: u64,
        mano: Option<u8>,
        corrida: Option<bool>,
        deal: Option<[Hand; 4]>,
    ) -> Result<Self, String> {
        let mejor_de = cfg.mejor_de;
        if mejor_de != 3 && mejor_de != 5 {
            return Err("La partida se juega al mejor de 3 o de 5 vacas".into());
        }
        if !(0.0..=1.0).contains(&cfg.p_pillar) {
            return Err("p_pillar debe estar entre 0 y 1".into());
        }
        let mut rng = Rng::new(seed);
        let corrida = corrida.unwrap_or(mano.is_none());
        let mano = match mano {
            Some(m) if m < 4 => m,
            Some(_) => return Err("mano debe estar en 0..4".into()),
            None => rng.below(4) as u8,
        };
        let deck = Deck::fresh(&mut rng);
        let mut s = MusState {
            vacas_para_ganar: mejor_de / 2 + 1,
            senas: cfg.senas,
            p_pillar: cfg.p_pillar,
            senas_hechas: 0,
            seed,
            rng,
            deck,
            mano,
            corrida,
            numero_mano: 1,
            tantos: [0, 0],
            vacas: [0, 0],
            fase: Fase::Mus,
            turno: None,
            cartas: [[0; 4]; 4],
            mus_pedidos: 0,
            descartes_hechos: 0,
            ronda_mus: 0,
            next_lance: 0,
            lance: None,
            apuesta: None,
            resultados: Vec::with_capacity(4),
            cobros: Vec::with_capacity(8),
            ultima_mano_cobros: Vec::with_capacity(8),
            ultima_mano_cartas: [[0; 4]; 4],
            decl_pares: None,
            decl_juego: None,
            tiradas: [[0; 8]; 4],
            hist: Vec::with_capacity(64),
            ganador: None,
            manos_terminadas: 0,
            forced_deal: None,
            forced_draws: Vec::new(),
        };
        if let Some(d) = deal {
            s.validate_deal(&d)?;
        }
        s.forced_deal = deal;
        s.repartir();
        Ok(s)
    }

    fn validate_deal(&self, d: &[Hand; 4]) -> Result<(), String> {
        let mut seen = [false; N_CARDS];
        for &c in d.iter().flatten() {
            if c as usize >= N_CARDS || seen[c as usize] {
                return Err(format!("reparto inválido: carta {c} repetida o fuera de rango"));
            }
            seen[c as usize] = true;
        }
        Ok(())
    }

    /// Fuerza el próximo reparto (lo consume la siguiente mano que se reparta).
    pub fn force_deal(&mut self, d: [Hand; 4]) -> Result<(), String> {
        self.validate_deal(&d)?;
        self.forced_deal = Some(d);
        Ok(())
    }

    /// Fuerza las próximas cartas robadas en los descartes (en orden).
    pub fn force_draws(&mut self, cards: &[Card]) {
        self.forced_draws.extend_from_slice(cards);
    }

    /// (cartas en el mazo, cartas en la pila de descartes, rebarajes en esta mano): público.
    pub fn deck_info(&self) -> (u8, u8, u8) {
        (self.deck.len_mazo(), self.deck.len_descartes(), self.deck.rebarajes())
    }

    #[inline]
    pub fn is_terminal(&self) -> bool {
        self.fase == Fase::Fin
    }

    /// Copia en la que se ha cambiado al azar **todo lo que `seat` no puede ver**: las manos
    /// de los otros tres, el mazo y los descartes, el generador aleatorio y qué cartas
    /// concretas tiró cada uno (se conserva cuántas). No respeta las declaraciones públicas,
    /// así que el estado resultante no es jugable: sirve para tests de no-fuga.
    #[doc(hidden)]
    pub fn scramble_hidden_unchecked(&self, seat: u8, rng: &mut Rng) -> MusState {
        let mut t = self.clone();
        let mine = self.cartas[seat as usize];
        let mut pool: Vec<Card> = (0..N_CARDS as u8).filter(|c| !mine.contains(c)).collect();
        rng.shuffle(&mut pool);
        let mut k = 0;
        for s in 0..4 {
            if s == seat as usize {
                continue;
            }
            let mut h = [pool[k], pool[k + 1], pool[k + 2], pool[k + 3]];
            k += 4;
            sort_hand(&mut h);
            t.cartas[s] = h;
        }
        let rest = &pool[k..];
        let n_mazo = self.deck.n_mazo as usize;
        t.deck.mazo[..n_mazo].copy_from_slice(&rest[..n_mazo]);
        let n_desc = self.deck.n_desc as usize;
        t.deck.desc[..n_desc].copy_from_slice(&rest[n_mazo..n_mazo + n_desc]);
        t.rng = Rng::new(rng.next_u64());
        t.forced_deal = None;
        t.forced_draws.clear();
        for e in t.hist.iter_mut() {
            if e.seat == seat {
                continue; // lo mío lo sé todo
            }
            match Action::from_id(e.action) {
                Some(Action::Descarte(m)) => {
                    let n = m.count_ones();
                    let masks: Vec<u8> = (1..16u8).filter(|x| x.count_ones() == n).collect();
                    e.action = Action::Descarte(masks[rng.below(masks.len() as u32) as usize]).id();
                }
                Some(Action::SinSena) | Some(Action::Sena(_)) => {
                    if e.vis & (1 << seat) == 0 {
                        // No la vi: pudo ser cualquier seña o ninguna, vista por cualquiera menos yo.
                        let k = rng.below(12) as u16;
                        e.action = if k == 11 { A_SIN_SENA } else { A_SENA0 + k };
                        e.vis = ((rng.below(16) as u8) | (1 << e.seat)) & !(1 << seat);
                    } else {
                        // La vi: su contenido es fijo, pero no sé qué rival más la pilló.
                        for x in 0..4u8 {
                            if x != seat && x != e.seat && x != (e.seat + 2) % 4 {
                                if rng.below(2) == 1 { e.vis |= 1 << x } else { e.vis &= !(1 << x) }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        t
    }

    #[inline]
    fn orden(&self) -> Seats {
        let mut o = Seats::default();
        for i in 0..4 {
            o.push((self.mano + i) % 4);
        }
        o
    }

    // -------------------------------------------------------------- acciones legales

    /// Máscara de acciones legales: bit `id` activo si la acción es legal.
    pub fn legal_mask(&self) -> u128 {
        match self.fase {
            Fase::Fin => 0,
            Fase::Senas => {
                let verdaderas = senas_verdaderas(&self.cartas[self.turno.unwrap() as usize]) as u128;
                (1u128 << A_SIN_SENA) | (verdaderas << A_SENA0)
            }
            Fase::Mus => 0b11,
            Fase::Descarte => ((1u128 << 15) - 1) << 2,
            Fase::Lance => {
                let ap = self.apuesta.as_ref().unwrap();
                if ap.apostadora.is_none() {
                    let envidos = ((1u128 << 39) - 1) << 18; // Envido 2..=40
                    (1u128 << A_PASO) | envidos | (1u128 << A_ORDAGO)
                } else {
                    let mut m = (1u128 << A_QUIERO) | (1u128 << A_NO_QUIERO);
                    if !ap.ordago {
                        let maximo = APUESTA_MAX.saturating_sub(ap.tantos).min(40);
                        for n in 2..=maximo {
                            m |= 1u128 << (55 + n as u16);
                        }
                        m |= 1u128 << A_ORDAGO;
                    }
                    m
                }
            }
        }
    }

    pub fn legal_actions(&self) -> Vec<u16> {
        let mut m = self.legal_mask();
        let mut v = Vec::with_capacity(m.count_ones() as usize);
        while m != 0 {
            let i = m.trailing_zeros();
            v.push(i as u16);
            m &= m - 1;
        }
        v
    }

    // -------------------------------------------------------------- aplicar

    pub fn apply(&mut self, id: u16) -> Result<(), String> {
        if id as usize >= NUM_ACTIONS || self.legal_mask() & (1u128 << id) == 0 {
            return Err(format!(
                "Acción ilegal {id} (fase: {}, turno: {:?})",
                self.fase.name(),
                self.turno
            ));
        }
        let a = Action::from_id(id).unwrap();
        let asiento = self.turno.unwrap();
        match self.fase {
            Fase::Senas => self.aplicar_sena(asiento, a),
            Fase::Mus => self.aplicar_mus(asiento, a),
            Fase::Descarte => self.aplicar_descarte(asiento, a),
            Fase::Lance => self.aplicar_apuesta(asiento, a),
            Fase::Fin => unreachable!(),
        }
        Ok(())
    }

    fn push_hist(&mut self, seat: u8, a: Action) {
        let lance = self.lance.map_or(255, |l| l as u8);
        self.hist.push(Evento { seat, action: a.id(), lance, ronda_mus: self.ronda_mus, vis: VIS_TODOS });
    }

    /// Fase de mus, precedida de la fase de señas si están activadas.
    fn abrir_ronda_mus(&mut self) {
        self.mus_pedidos = 0;
        self.senas_hechas = 0;
        self.fase = if self.senas { Fase::Senas } else { Fase::Mus };
        self.turno = Some(self.mano);
    }

    fn aplicar_sena(&mut self, asiento: u8, a: Action) {
        // Quien la hace y su compañero la ven; cada rival la pilla con probabilidad p_pillar.
        // "Sin seña" solo lo sabe quien la decide (los demás no distinguen nada).
        let mut vis = 1u8 << asiento;
        if let Action::Sena(_) = a {
            vis |= 1 << ((asiento + 2) % 4);
            for rival in [(asiento + 1) % 4, (asiento + 3) % 4] {
                if self.rng.f64() < self.p_pillar as f64 {
                    vis |= 1 << rival;
                }
            }
        }
        self.hist.push(Evento { seat: asiento, action: a.id(), lance: 255, ronda_mus: self.ronda_mus, vis });
        self.senas_hechas += 1;
        if self.senas_hechas == 4 {
            self.fase = Fase::Mus;
            self.turno = Some(self.mano);
        } else {
            self.turno = Some(siguiente(asiento));
        }
    }

    // -------------------------------------------------------------- reparto y mus

    fn repartir(&mut self) {
        if let Some(d) = self.forced_deal.take() {
            let mut used = [false; N_CARDS];
            for (seat, h) in d.iter().enumerate() {
                let mut h = *h;
                sort_hand(&mut h);
                self.cartas[seat] = h;
                for &c in &h {
                    used[c as usize] = true;
                }
            }
            let rest: Vec<Card> = (0..N_CARDS as u8).filter(|&c| !used[c as usize]).collect();
            self.deck = Deck::from_cards(&rest, &mut self.rng);
        } else {
            let mut deal_rng = Rng::new(self.seed ^ (self.numero_mano as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            self.deck = Deck::fresh(&mut deal_rng);
            for seat in self.orden().as_slice().to_owned() {
                let mut h = [0; 4];
                for c in h.iter_mut() {
                    *c = self.deck.robar(&mut self.rng);
                }
                sort_hand(&mut h);
                self.cartas[seat as usize] = h;
            }
        }
        self.fase = Fase::Mus;
        self.turno = Some(self.mano);
        self.mus_pedidos = 0;
        self.descartes_hechos = 0;
        self.ronda_mus = 0;
        self.next_lance = 0;
        self.lance = None;
        self.apuesta = None;
        self.resultados.clear();
        self.cobros.clear();
        self.decl_pares = None;
        self.decl_juego = None;
        self.tiradas = [[0; 8]; 4];
        self.hist.clear();
        self.abrir_ronda_mus();
    }

    fn aplicar_mus(&mut self, asiento: u8, a: Action) {
        self.push_hist(asiento, a);
        if a == Action::NoHayMus {
            if self.corrida {
                self.corrida = false;
                self.mano = asiento;
            }
            self.fase = Fase::Lance;
            self.siguiente_lance();
            return;
        }
        self.mus_pedidos += 1;
        if self.mus_pedidos == 4 {
            if self.corrida {
                self.mano = siguiente(self.mano);
            }
            self.fase = Fase::Descarte;
            self.descartes_hechos = 0;
            self.turno = Some(self.mano);
        } else {
            self.turno = Some(siguiente(asiento));
        }
    }

    fn aplicar_descarte(&mut self, asiento: u8, a: Action) {
        let Action::Descarte(mask) = a else { unreachable!() };
        self.push_hist(asiento, a);
        let hand = self.cartas[asiento as usize];
        let mut nueva = [0u8; 4];
        let mut k = 0;
        let mut n = 0;
        // Primero todas las tiradas van a la pila (pueden rebarajarse en este mismo robo).
        for (i, &c) in hand.iter().enumerate() {
            if mask & (1 << i) != 0 {
                self.deck.descartar(c);
                self.tiradas[asiento as usize][rank_idx(c) as usize] += 1;
                n += 1;
            } else {
                nueva[k] = c;
                k += 1;
            }
        }
        for _ in 0..n {
            nueva[k] = if !self.forced_draws.is_empty() {
                let c = self.forced_draws.remove(0);
                self.deck.take_specific(c).expect("azar forzado inconsistente");
                c
            } else {
                self.deck.robar(&mut self.rng)
            };
            k += 1;
        }
        sort_hand(&mut nueva);
        self.cartas[asiento as usize] = nueva;
        self.descartes_hechos += 1;
        if self.descartes_hechos == 4 {
            self.ronda_mus += 1;
            self.abrir_ronda_mus();
        } else {
            self.turno = Some(siguiente(asiento));
        }
    }

    // -------------------------------------------------------------- lances

    fn declarar(&mut self, lance: Lance) -> Seats {
        let mut decl = [false; 4];
        for s in 0..4 {
            let h = &self.cartas[s];
            decl[s] = if lance == Lance::Pares { tipo_pares(h) > 0 } else { tiene_juego(h) };
        }
        if lance == Lance::Pares {
            self.decl_pares = Some(decl);
        } else {
            self.decl_juego = Some(decl);
        }
        self.orden().filter(|s| decl[s as usize])
    }

    fn siguiente_lance(&mut self) {
        while (self.next_lance as usize) < LANCES.len() {
            let mut lance = LANCES[self.next_lance as usize];
            self.next_lance += 1;
            let orden = self.orden();
            let parts = match lance {
                Lance::Grande | Lance::Chica => orden,
                _ => {
                    let p = self.declarar(lance);
                    if lance == Lance::Juego && p.is_empty() {
                        lance = Lance::Punto;
                        orden
                    } else {
                        p
                    }
                }
            };
            let s = parts.as_slice();
            let ambas = s.iter().any(|&x| x % 2 == 0) && s.iter().any(|&x| x % 2 == 1);
            if ambas {
                self.lance = Some(lance);
                self.apuesta = Some(Apuesta {
                    parts,
                    por_hablar: parts,
                    tantos: 0,
                    deje: 1,
                    apostadora: None,
                    ordago: false,
                });
                self.turno = Some(parts.first());
                return;
            }
            self.resultados.push(Resultado { lance, tipo: TipoRes::SinApuesta, parts, apuesta: 0, pareja: 0 });
        }
        let g = self.recuento();
        self.terminar_mano(g);
    }

    fn aplicar_apuesta(&mut self, asiento: u8, a: Action) {
        let lance = self.lance.unwrap();
        self.push_hist(asiento, a);
        let mut ap = self.apuesta.unwrap();
        ap.por_hablar.pop_front();
        match a {
            Action::Paso => {
                if ap.por_hablar.is_empty() {
                    self.cerrar_lance(Resultado { lance, tipo: TipoRes::EnPaso, parts: ap.parts, apuesta: 0, pareja: 0 });
                    return;
                }
            }
            Action::Envido(_) | Action::Reenvido(_) | Action::Ordago => {
                ap.deje = if ap.apostadora.is_none() { 1 } else { ap.tantos };
                match a {
                    Action::Envido(n) => ap.tantos = n,
                    Action::Reenvido(n) => ap.tantos += n,
                    _ => ap.ordago = true,
                }
                let p = pareja(asiento);
                ap.apostadora = Some(p);
                ap.por_hablar = ap.parts.filter(|s| pareja(s) != p);
            }
            Action::Quiero => {
                self.apuesta = Some(ap);
                if ap.ordago {
                    self.resolver_ordago();
                } else {
                    self.cerrar_lance(Resultado { lance, tipo: TipoRes::Querido, parts: ap.parts, apuesta: ap.tantos, pareja: 0 });
                }
                return;
            }
            Action::NoQuiero => {
                if ap.por_hablar.is_empty() {
                    // Los dos rivales han dicho "no quiero": la pareja apostadora cobra el deje ya.
                    let g = ap.apostadora.unwrap();
                    self.apuesta = Some(ap);
                    if self.cobrar(g, ap.deje, lance) {
                        self.terminar_mano(Some(g));
                        return;
                    }
                    self.cerrar_lance(Resultado { lance, tipo: TipoRes::NoQuerido, parts: ap.parts, apuesta: 0, pareja: g });
                    return;
                }
            }
            _ => unreachable!(),
        }
        self.turno = Some(ap.por_hablar.first());
        self.apuesta = Some(ap);
    }

    fn cerrar_lance(&mut self, r: Resultado) {
        self.resultados.push(r);
        self.apuesta = None;
        self.lance = None;
        self.siguiente_lance();
    }

    fn resolver_ordago(&mut self) {
        let lance = self.lance.unwrap();
        let ap = self.apuesta.unwrap();
        let g = pareja(ganador(lance, ap.parts.as_slice(), &self.cartas));
        self.cobros.push(Cobro { pareja: g, tantos: 0, lance });
        self.terminar_mano(Some(g));
    }

    fn cobrar(&mut self, p: u8, tantos: u8, lance: Lance) -> bool {
        self.tantos[p as usize] += tantos;
        self.cobros.push(Cobro { pareja: p, tantos, lance });
        self.tantos[p as usize] >= TANTOS_VACA
    }

    // -------------------------------------------------------------- recuento

    fn valorar(&self, r: &Resultado) -> Option<(u8, u8)> {
        let parts = r.parts.as_slice();
        if parts.is_empty() {
            return None;
        }
        let ganadora = if r.tipo == TipoRes::NoQuerido {
            if matches!(r.lance, Lance::Grande | Lance::Chica) {
                return None; // ya se cobró el deje en el momento
            }
            r.pareja
        } else {
            pareja(ganador(r.lance, parts, &self.cartas))
        };
        let apuesta = if r.tipo == TipoRes::Querido { r.apuesta } else { 0 };
        let extra: u8 = match r.lance {
            Lance::Grande | Lance::Chica => (r.tipo == TipoRes::EnPaso) as u8,
            Lance::Punto => 1,
            Lance::Pares => parts
                .iter()
                .filter(|&&s| pareja(s) == ganadora)
                .map(|&s| tipo_pares(&self.cartas[s as usize]))
                .sum(),
            Lance::Juego => parts
                .iter()
                .filter(|&&s| pareja(s) == ganadora)
                .map(|&s| bonus_juego(&self.cartas[s as usize]))
                .sum(),
        };
        let t = apuesta + extra;
        (t > 0).then_some((ganadora, t))
    }

    fn recuento(&mut self) -> Option<u8> {
        for i in 0..self.resultados.len() {
            let r = self.resultados[i];
            if let Some((p, t)) = self.valorar(&r) {
                if self.cobrar(p, t, r.lance) {
                    return Some(p);
                }
            }
        }
        None
    }

    fn terminar_mano(&mut self, ganador_vaca: Option<u8>) {
        std::mem::swap(&mut self.ultima_mano_cobros, &mut self.cobros);
        self.cobros.clear();
        self.ultima_mano_cartas = self.cartas;
        self.manos_terminadas += 1;
        self.apuesta = None;
        self.lance = None;
        if let Some(g) = ganador_vaca {
            self.vacas[g as usize] += 1;
            self.tantos = [0, 0];
            if self.vacas[g as usize] >= self.vacas_para_ganar {
                self.ganador = Some(g);
                self.fase = Fase::Fin;
                self.turno = None;
                return;
            }
        }
        self.mano = siguiente(self.mano);
        self.numero_mano += 1;
        self.repartir();
    }
}

// ------------------------------------------------------------------ política aleatoria sesgada

/// Política aleatoria "razonable" para benchmarks y tests: evita que casi toda partida
/// acabe en órdago (lo que pasaría con una uniforme sobre 40 envidos).
pub fn random_biased_action(s: &MusState, rng: &mut Rng) -> u16 {
    let mask = s.legal_mask();
    let pick = |rng: &mut Rng, m: u128| -> u16 {
        let n = m.count_ones();
        let mut k = rng.below(n);
        let mut m = m;
        loop {
            let i = m.trailing_zeros();
            if k == 0 {
                return i as u16;
            }
            k -= 1;
            m &= m - 1;
        }
    };
    match s.fase {
        Fase::Senas => {
            let senas = mask & (((1u128 << N_SENAS) - 1) << A_SENA0);
            if senas == 0 || rng.f64() < 0.5 { A_SIN_SENA } else { pick(rng, senas) }
        }
        Fase::Mus => if rng.f64() < 0.6 { A_MUS } else { A_NO_HAY_MUS },
        Fase::Descarte => 2 + rng.below(15) as u16,
        Fase::Lance => {
            let r = rng.f64();
            if mask & (1u128 << A_PASO) != 0 {
                if r < 0.55 {
                    A_PASO
                } else if r < 0.90 {
                    16 + 2 + rng.below(4) as u16 // envido 2..5
                } else if r < 0.97 {
                    pick(rng, mask & (((1u128 << 39) - 1) << 18))
                } else {
                    A_ORDAGO
                }
            } else {
                let reenv = mask & (((1u128 << 39) - 1) << 57);
                if r < 0.42 {
                    A_QUIERO
                } else if r < 0.84 {
                    A_NO_QUIERO
                } else if r < 0.97 && reenv != 0 {
                    pick(rng, reenv)
                } else if mask & (1u128 << A_ORDAGO) != 0 {
                    A_ORDAGO
                } else {
                    A_QUIERO
                }
            }
        }
        Fase::Fin => panic!("partida terminada"),
    }
}

/// Juega `n_games` partidas completas con la política sesgada. Devuelve (manos, decisiones).
pub fn bench_random(n_games: u32, seed: u64, mejor_de: u8) -> (u64, u64) {
    bench_random_cfg(n_games, seed, Config { mejor_de, ..Config::default() })
}

pub fn bench_random_cfg(n_games: u32, seed: u64, cfg: Config) -> (u64, u64) {
    let mut rng = Rng::new(seed ^ 0xDEAD_BEEF);
    let (mut manos, mut decisiones) = (0u64, 0u64);
    for g in 0..n_games {
        let mut s = MusState::with_config(cfg, seed.wrapping_add(g as u64), None, None, None).unwrap();
        while !s.is_terminal() {
            let a = random_biased_action(&s, &mut rng);
            s.apply(a).unwrap();
            decisiones += 1;
        }
        manos += s.manos_terminadas as u64;
    }
    (manos, decisiones)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codificacion_acciones_ida_y_vuelta() {
        for id in 0..NUM_ACTIONS as u16 {
            assert_eq!(Action::from_id(id).unwrap().id(), id);
        }
    }

    #[test]
    fn partidas_aleatorias_terminan_y_conservan_cartas() {
        let mut rng = Rng::new(7);
        for g in 0..300 {
            let mut s = MusState::new(3, g, None, None, None).unwrap();
            while !s.is_terminal() {
                let mut seen = [false; 40];
                for &c in s.cartas.iter().flatten() {
                    assert!(!seen[c as usize], "carta duplicada entre manos");
                    seen[c as usize] = true;
                }
                let a = random_biased_action(&s, &mut rng);
                s.apply(a).unwrap();
            }
            assert!(s.ganador.is_some());
            assert_eq!(s.vacas[s.ganador.unwrap() as usize], 2);
        }
    }

    #[test]
    fn fase_de_senas() {
        let cfg = Config { senas: true, ..Config::default() };
        let mut rng = Rng::new(3);
        let mut hechas = 0;
        for g in 0..300 {
            let mut s = MusState::with_config(cfg, g, Some(0), Some(false), None).unwrap();
            assert_eq!(s.fase, Fase::Senas);
            while !s.is_terminal() {
                if s.fase == Fase::Senas {
                    // solo señas verdaderas (y siempre se puede no hacer ninguna)
                    let h = s.cartas[s.turno.unwrap() as usize];
                    let v = senas_verdaderas(&h);
                    for id in s.legal_actions() {
                        match Action::from_id(id).unwrap() {
                            Action::Sena(k) => assert!(v & (1 << k) != 0),
                            Action::SinSena => {}
                            a => panic!("acción {a:?} en fase de señas"),
                        }
                    }
                    hechas += 1;
                }
                s.apply(random_biased_action(&s, &mut rng)).unwrap();
            }
        }
        assert!(hechas > 1000);
        // sin señas, nunca aparece la fase
        let s = MusState::new(3, 1, Some(0), Some(false), None).unwrap();
        assert_eq!(s.fase, Fase::Mus);
    }

    #[test]
    fn accion_ilegal_se_rechaza() {
        let mut s = MusState::new(3, 1, Some(0), Some(false), None).unwrap();
        assert!(s.apply(A_QUIERO).is_err());
        assert_eq!(s.fase, Fase::Mus);
    }
}
