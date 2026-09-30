//! Benchmark de throughput: `cargo run --release --bin bench -- [partidas] [hilos]`

use mus_engine::obs::encode;
use mus_engine::rng::Rng;
use mus_engine::state::{bench_random, random_biased_action, MusState};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let games: u32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(20_000);
    let threads: u32 = args
        .get(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(1));

    let t = Instant::now();
    let handles: Vec<_> = (0..threads)
        .map(|i| std::thread::spawn(move || bench_random(games / threads, 1_000_003 * i as u64, 3)))
        .collect();
    let (mut manos, mut decisiones) = (0u64, 0u64);
    for h in handles {
        let (m, d) = h.join().unwrap();
        manos += m;
        decisiones += d;
    }
    let secs = t.elapsed().as_secs_f64();
    println!("hilos: {threads}  partidas: {}  manos: {manos}  decisiones: {decisiones}", games / threads * threads);
    println!("motor:            {:.0} manos/s  {:.0} decisiones/s  ({secs:.2} s)", manos as f64 / secs, decisiones as f64 / secs);

    // Motor + observación del jugador en turno en cada decisión (lo que hará el entrenamiento)
    let t = Instant::now();
    let mut rng = Rng::new(5);
    let (mut n, mut check) = (0u64, 0f32);
    for g in 0..(games / 4) {
        let mut s = MusState::new(3, g as u64, None, None, None).unwrap();
        while !s.is_terminal() {
            let o = encode(&s, s.turno.unwrap());
            check += o.flat[0];
            s.apply(random_biased_action(&s, &mut rng)).unwrap();
            n += 1;
        }
    }
    let secs = t.elapsed().as_secs_f64();
    println!("motor+obs (1 hilo): {:.0} decisiones/s  (check {check:.0})", n as f64 / secs);
}
