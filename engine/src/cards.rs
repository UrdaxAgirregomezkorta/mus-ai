//! Cartas físicas de la baraja española (40) y sus valores a 8 reyes.
//!
//! Id de carta = `palo * 10 + índice_número`, con palos en el orden de musarena
//! (oros, copas, espadas, bastos) y números `1,2,3,4,5,6,7,10,11,12`.

pub type Card = u8;
pub type Hand = [Card; 4];

pub const N_CARDS: usize = 40;
pub const NUMEROS: [u8; 10] = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12];
pub const PALOS: [&str; 4] = ["oros", "copas", "espadas", "bastos"];
const NOMBRES: [&str; 10] = [
    "As", "Dos", "Tres", "Cuatro", "Cinco", "Seis", "Siete", "Sota", "Caballo", "Rey",
];

/// Rangos abstractos 0..8 (los palos no importan en ningún lance).
pub const RANK_NAMES: [&str; 8] = ["A", "4", "5", "6", "7", "S", "C", "R"];
/// Copias de cada rango abstracto en la baraja (2→A, 3→R).
pub const RANK_COPIES: [u8; 8] = [8, 4, 4, 4, 4, 4, 4, 8];

#[inline]
pub fn numero(c: Card) -> u8 {
    NUMEROS[(c % 10) as usize]
}

#[inline]
pub fn palo(c: Card) -> u8 {
    c / 10
}

/// Valor para grande, chica y pares: el 3 es rey (12) y el 2 es as (1).
#[inline]
pub fn rango(c: Card) -> u8 {
    match numero(c) {
        3 => 12,
        2 => 1,
        n => n,
    }
}

/// Valor para juego y punto: figuras y treses 10, doses 1, el resto su número.
#[inline]
pub fn valor_juego(c: Card) -> u8 {
    let n = numero(c);
    if n >= 10 || n == 3 {
        10
    } else if n == 2 {
        1
    } else {
        n
    }
}

/// Rango abstracto 0..8: A,4,5,6,7,S,C,R.
#[inline]
pub fn rank_idx(c: Card) -> u8 {
    match rango(c) {
        1 => 0,
        4 => 1,
        5 => 2,
        6 => 3,
        7 => 4,
        10 => 5,
        11 => 6,
        12 => 7,
        _ => unreachable!(),
    }
}

/// Ordena como musarena: de mayor a menor en grande; con el mismo valor, número mayor
/// primero (12 antes que 3, 2 antes que 1); después por palo.
#[inline]
pub fn sort_hand(h: &mut Hand) {
    h.sort_unstable_by_key(|&c| {
        (
            std::cmp::Reverse(rango(c)),
            std::cmp::Reverse(numero(c)),
            palo(c),
        )
    });
}

pub fn card_name(c: Card) -> String {
    format!("{} de {}", NOMBRES[(c % 10) as usize], PALOS[palo(c) as usize])
}
