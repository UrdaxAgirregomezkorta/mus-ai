# mus-ai

IA de Mus (4 jugadores, 2v2, 8 reyes) basada en self-play con regularización hacia el equilibrio.
El diseño completo está en [`docs/arquitectura.md`](docs/arquitectura.md).

## Estado actual (fase F0 · motor)

| Pieza | Estado |
|---|---|
| `engine/` motor en Rust + bindings Python (`mus_engine`) | ✅ reglamento completo de musarena |
| Test diferencial contra musarena | ✅ 23.000 partidas (mejor de 3 y de 5), 0 discrepancias |
| Test de mutación (el diferencial detecta fallos de reglas) | ✅ 3/3 mutantes detectados |
| `musai/tables/mus_tables.py` 330 clases de mano + equity por asiento | ✅ |
| Codificador de observaciones, abstracción de apuestas | ⏭️ siguiente |
| Baseline heurístico B1, evaluación duplicada | ⏭️ |

Throughput medido (política aleatoria sesgada): **~1.000.000 manos/s (~13 M decisiones/s)** con
el binario Rust en 2 núcleos; ~540.000 manos/s en un solo hilo con `bench_random` desde Python.
(Las llamadas paso a paso desde Python serán más lentas; el trainer usará una API por lotes.)

## Estructura

```
mus-ai/
  engine/                 crate Rust `mus_engine` (rlib + extensión Python vía pyo3/maturin)
    src/cards.rs          40 cartas físicas, rango y valor a 8 reyes, orden de la mano
    src/hands.rs          claves de grande/chica/pares/juego/punto, ganador, 330 clases de mano
    src/state.rs          reglas completas, acciones (99 ids), máscara legal u128, azar forzado
    src/lib.rs            bindings Python
    src/bin/bench.rs      benchmark multihilo
  musai/tables/           tablas combinatorias (mus_tables.py)
  tests/                  test diferencial contra musarena
  docs/arquitectura.md    propuesta técnica completa
```

## Puesta en marcha

```bash
# Requisitos: Rust estable, Python ≥ 3.9
pip install maturin pytest
git clone https://github.com/mus-cunef/mus musarena_ref && pip install -e musarena_ref

cd engine
cargo test --release                       # tests unitarios del motor
cargo run --release --bin bench -- 20000   # throughput
maturin develop --release                  # instala mus_engine en el venv activo
#   (sin venv: maturin build --release && pip install target/wheels/*.whl)
cd ..

pytest tests -q                                           # diferencial rápido (200 partidas)
python tests/test_diff_musarena.py --games 20000          # batería larga
python musai/tables/mus_tables.py --samples 20000         # regenera las tablas
```

## API Python

```python
import mus_engine as me

s = me.MusState(mejor_de=3, seed=42)          # primera mano ya repartida (mano corrida)
while not s.is_terminal:
    a = s.legal_actions()[0]                  # ids 0..98 (ver tabla en engine/src/state.rs)
    s.apply(a)
print(s.ganador, s.vacas, s.ultima_mano_cobros)

s.cartas            # 4 manos, ids de carta = palo*10 + índice de número
s.hand_class(seat)  # 0..329, misma numeración que mus_tables.py
s.legal_mask()      # lista de 99 booleanos para enmascarar logits
s.clone()           # copia barata para búsqueda / rollouts
s.force_deal(hands); s.force_draws(cards)   # inyectar azar (tests, posiciones preparadas)
me.bench_random(10000, seed=0)              # (manos, decisiones, segundos)
```

### Codificación de acciones

| id | acción |
|---|---|
| 0 / 1 | Mus / No hay mus |
| 2..16 | Descarte, id = 1 + máscara de 4 bits sobre la mano ordenada |
| 17 | Paso |
| 18..56 | Envido N (N = 2..40), id = 16 + N |
| 57..95 | Reenvido N (N = 2..40), id = 55 + N |
| 96 / 97 / 98 | Órdago / Quiero / No quiero |

El motor admite siempre el reglamento completo; la abstracción de apuestas para RL
(envidos {2, 5, 10}, subidas {+2, +5, +10}) se aplicará como un filtro sobre esta máscara.

> ⚠️ El id de un descarte revela posiciones de la mano ordenada. El codificador de
> observaciones solo debe mostrar a los demás **cuántas** cartas se descartó cada jugador.
