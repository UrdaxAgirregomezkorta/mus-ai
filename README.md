# mus-ai

IA de Mus (4 jugadores, 2v2, 8 reyes) basada en self-play con regularización hacia el equilibrio.
El diseño completo está en [`docs/arquitectura.md`](docs/arquitectura.md).

## Reglas acordadas

Vaca a 40 · orden de juego 31 > 32 > 40 > 37 > 36 > 35 > 34 > 33 · punto · reglamento de
musarena (`docs/reglas.md` de su repo) · **con señas** (ver tabla más abajo).
Uso previsto: primero la máquina como **rival** (sirve para medir si aprende), después
chivato/entrenador y por último compañero de una persona.

## Estado actual

| Pieza | Estado |
|---|---|
| `engine/` motor en Rust + bindings Python (`mus_engine`) | ✅ reglamento completo de musarena |
| Test diferencial contra musarena | ✅ 23.000 partidas (mejor de 3 y de 5), 0 discrepancias |
| Test de mutación (el diferencial detecta fallos de reglas) | ✅ 3/3 mutantes detectados |
| `musai/tables/mus_tables.py` 330 clases de mano + equity por asiento | ✅ |
| `engine/src/obs.rs` observación por jugador ("los ojos") | ✅ 234 floats + historial en tokens |
| Test de no-fuga de información oculta | ✅ >50.000 comprobaciones; 3/3 fugas provocadas detectadas |
| Señas tradicionales (11) con intercepción rival | ✅ |
| Rival de referencia B1 (`engine/src/bots.rs`) | ✅ gana al aleatorio el 93,7 %; no hace trampas (test) |
| Evaluación duplicada en Rust y en Python | ✅ mismas cartas por silla, equipos cambiados, IC 95 % |
| Espacio de acciones para aprender (`engine/src/rl.rs`, 45 acciones) | ✅ |
| Entorno por lotes para entrenar (`engine/src/vecenv.rs`) | ✅ ~150.000 decisiones/s desde Python |
| Red neuronal (`musai/agent/net.py`, 0,31 M parámetros) | ✅ |
| Entrenador: imitación + PPO con imán (`musai/train/ppo.py`) | ✅ checkpoints, reanudación, `mejor.pt` |
| Partidas repartidas en procesos actores + aprendizaje en GPU (`musai/train/rollout.py`) | ✅ |
| Liga: juega contra versiones antiguas de sí misma (`--pool ...pasado...`) | ✅ una versión cada 100 iteraciones en `historia/` |
| Gráficas automáticas (`musai/train/grafica.py` → `grafica.html`) | ✅ |
| Análisis de estilo frente al heurístico (`musai/train/estilo.py`) | ✅ |
| Ve sus propias cartas tiradas y el estado del mazo | ✅ observación de 245 valores (los modelos de 234 siguen funcionando) |
| Lanzadores de Windows con doble clic (`entrenar_noche.bat`, `ver_grafica.bat`, `analizar_estilo.bat`) | ✅ |
| Primer entrenamiento de prueba (2 núcleos, 75 min) | ✅ **54,9 % ± 1,2 contra el heurístico** (`modelos/prueba2_it90.pt`) |

### Resultados de referencia (evaluación duplicada, con señas, p_pillar = 0,2)

| A | B | A gana | Tantos/mano |
|---|---|---|---|
| heurístico | aleatorio | 93,7 % ± 0,5 | +4,76 |
| heurístico sin señas | aleatorio | 93,2 % ± 0,5 | +4,68 |
| heurístico | heurístico | 50,1 % ± 0,3 | +0,01 |
| heurístico | heurístico sin señas | **53,1 % ± 0,4** | +0,23 |

La última fila mide el valor de las señas para B1. El listón para la red: ganar a
`heuristico` con claridad en duplicado (p. ej. > 55 % con IC que no toque el 50 %).
Primera red entrenada: 54,9 % ± 1,2 (ver `docs/entrenamientos.md`).

Throughput medido (política aleatoria sesgada): **~1.000.000 manos/s (~13 M decisiones/s)** con
el binario Rust en 2 núcleos; ~540.000 manos/s en un solo hilo con `bench_random` desde Python;
**~1,7 M decisiones/s calculando además la observación** del jugador en turno (1 hilo).
(Las llamadas paso a paso desde Python serán más lentas; el trainer usará una API por lotes.)

## Estructura

```
mus-ai/
  engine/                 crate Rust `mus_engine` (rlib + extensión Python vía pyo3/maturin)
    src/cards.rs          40 cartas físicas, rango y valor a 8 reyes, orden de la mano
    src/hands.rs          claves de grande/chica/pares/juego/punto, ganador, 330 clases de mano
    src/state.rs          reglas completas, acciones (99 ids), máscara legal u128, azar forzado
    src/obs.rs            observación por jugador + test de no-fuga
    src/bots.rs           B0 aleatorio y B1 heurístico (tablas por clase, posición y seña del compañero)
    src/eval.rs           evaluación duplicada multihilo
    src/rl.rs             espacio de 45 acciones para el aprendizaje
    src/vecenv.rs         n partidas en paralelo para entrenar (rivales, recompensas, evaluación)
    src/lib.rs            bindings Python
    src/bin/bench.rs      benchmark multihilo
  musai/tables/           tablas combinatorias (mus_tables.py)
  musai/eval/             evaluación duplicada para jugadores en Python (la red)
  musai/agent/            la red neuronal (net.py) y utilidades para decidir (policy.py)
  musai/train/            entrenador (ppo.py), recogida y actores (rollout.py), evaluación (evaluate.py)
  tests/                  diferencial contra musarena, observación, bots, entrenador
  docs/arquitectura.md    propuesta técnica completa
  docs/instalacion_windows.md   instalación en el portátil y en el PC de entrenamiento
  docs/entrenamientos.md  resultados de los entrenamientos
  modelos/                cerebros entrenados (solo pesos)
```

## Puesta en marcha

```bash
# Requisitos: Rust estable, Python ≥ 3.9   (Windows: ver docs/instalacion_windows.md)
pip install -r requirements.txt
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

## Entrenar

```bash
# desde cero: 30 iteraciones imitando al heurístico y después PPO
python -m musai.train.ppo --out runs/a --bc-iters 30 --hours 2
# seguir donde se quedó
python -m musai.train.ppo --out runs/a --resume runs/a/ultimo.pt --hours 8
# gráficas y estilo
python -m musai.train.grafica runs/a          # -> runs/a/grafica.html
python -m musai.train.estilo runs/a/mejor.pt   # -> runs/a/estilo.txt
# medir un checkpoint (duplicado, 1000 parejas = 2000 partidas)
python -m musai.train.evaluate runs/a/ultimo.pt --rival heuristico --parejas 1000
```

Opciones útiles: `--actores` (procesos que juegan en paralelo; por defecto, con GPU, núcleos − 1
hasta 8, y sin GPU todo en el proceso principal), `--envs` (partidas en paralelo por actor),
`--batch` (decisiones por actualización), `--threads` (hilos de CPU),
`--pool "self:0.4,pasado:0.3,heuristico:0.2,aleatorio:0.1"` (rivales; `pasado` = liga),
`--snapshot-every` (cada cuántas iteraciones entra una versión en la liga), `--kl-coef` y `--magnet-every`
(regularización hacia el imán), `--eval-every`/`--eval-pairs`. `log.csv` guarda una fila por
iteración con las evaluaciones.

## API Python

```python
import mus_engine as me

s = me.MusState(mejor_de=3, seed=42)          # primera mano ya repartida (mano corrida), con señas
s = me.MusState(3, seed=42, senas=False)      # sin señas (idéntico a musarena)
s = me.MusState(3, seed=42, p_pillar=0.3)     # prob. de que cada rival pille una seña
while not s.is_terminal:
    a = s.legal_actions()[0]                  # ids 0..110 (ver tabla más abajo)
    s.apply(a)
print(s.ganador, s.vacas, s.ultima_mano_cobros)

s.cartas            # 4 manos, ids de carta = palo*10 + índice de número
s.hand_class(seat)  # 0..329, misma numeración que mus_tables.py
s.legal_mask()      # lista de 99 booleanos para enmascarar logits
s.clone()           # copia barata para búsqueda / rollouts
s.force_deal(hands); s.force_draws(cards)   # inyectar azar (tests, posiciones preparadas)
me.bench_random(10000, seed=0)              # (manos, decisiones, segundos)

o = s.observation(seat)   # lo que ve ese asiento, nada más
o["flat"]        # me.OBS_DIM (245) floats en [0, 1]; bloques en me.OBS_LAYOUT
o["tokens"]      # me.MAX_TOKENS (64) × me.TOKEN_DIM (35): historial que ha visto en la mano
o["n_tokens"]    # tokens reales (el resto es relleno)
o["hand_class"]  # 0..329, para una capa de embedding

me.bot_action(s, "heuristico", seed=0)      # qué haría el bot en este estado (me.BOT_NAMES)
me.duplicate_match("heuristico", "aleatorio", n_parejas=5000, seed=0)
#   -> {'win_rate': 0.937, 'ci95': 0.005, 'partidas': 10000, 'tantos_por_mano': 4.76, ...}

# Para jugadores en Python (p. ej. la red): fábricas seed -> policy(state) -> acción
from musai.eval.duplicate import duplicate_match, rust_bot
duplicate_match(mi_red, rust_bot("heuristico"), n_parejas=2000)
```

### Evaluación duplicada

Cada pareja de partidas usa la misma semilla: el reparto de la mano *k* depende solo de
(semilla, *k*), así que cada silla recibe las mismas cartas aunque se juegue distinto
(test `duplicado_reparte_igual`). Se juega dos veces cambiando a los equipos de sitio, con la
mano fija en el asiento 0 y sin mano corrida. El IC del 95 % se calcula por parejas.

### Observación

Todo va desde el punto de vista del jugador, con asientos relativos
(0 = yo, 1 = rival de mi derecha, 2 = compañero, 3 = otro rival).

| Bloque | Tamaño | Contenido |
|---|---|---|
| mano_conteo_rangos | 8 | cuántas cartas de cada rango (A,4,5,6,7,S,C,R) |
| mano_rango_por_posicion | 32 | rango de la carta en cada posición (para saber qué tira cada descarte) |
| mano_tipo_pares | 4 | nada / par / medias / duples |
| mano_juego | 10 | tiene juego, cuál (31…33), valor del punto |
| posicion | 10 | quién es mano, mano corrida, de quién es el turno |
| marcador | 20 | tantos propios y rivales, tramos de 5, lo que falta |
| vacas | 7 | vacas de cada pareja, mejor de 3 o de 5 |
| fase | 15 | señas/mus/descarte/lance/fin, lance actual, ronda de mus |
| descartes_publicos | 20 | **cuántas** cartas pidió cada jugador en cada ronda |
| declaraciones | 10 | pares y juego sí/no de cada jugador |
| resultados_lances | 45 | cómo se cerró cada lance: en paso, querido, no querido, sin apuesta |
| apuesta_vigente | 9 | tantos, deje, quién apuesta, órdago, quién falta por hablar |
| senas | 44 | señas vistas en la ronda actual: 4 asientos × 11 señas |
| mis_descartes | 8 | qué cartas (por rango) he tirado yo en esta mano |
| mazo | 3 | cartas en el mazo, en la pila de descartes y si ya se rebarajó |

Nunca entra: cartas de los otros tres, el mazo, el generador aleatorio, **qué** cartas
se descartó cada uno, ni las señas rivales que no ha pillado. Lo garantiza
`obs_no_filtra_informacion_oculta`.

### Señas

Tras cada reparto y cada ronda de descartes, desde la mano, cada jugador puede hacer **una
seña verdadera** de su mano o ninguna. El compañero siempre la ve; cada rival la pilla con
probabilidad `p_pillar` (0,2 por defecto). Quien no la pilla no sabe ni que hubo seña.

| k | Seña | Gesto | Cuándo es verdad |
|---|---|---|---|
| 0 | dos reyes | morderse el labio inferior | exactamente 2 reyes |
| 1 | tres reyes | morderse el labio inferior de lado | exactamente 3 reyes |
| 2 | dos ases | punta de la lengua de frente | exactamente 2 ases |
| 3 | tres ases | punta de la lengua de lado | exactamente 3 ases |
| 4 | medias | torcer los labios cerrados | un trío |
| 5 | duples | levantar las cejas | dos parejas o cuatro iguales |
| 6 | 31 | guiñar un ojo | juego de 31 |
| 7 | 30 | alzar ambos hombros | punto de 30 |
| 8 | 29 | alzar un hombro | punto de 29 |
| 9 | ciego | cerrar ambos ojos | sin pares, sin juego y punto ≤ 28 |
| 10 | solomillo | beso sin sonido | tres reyes y un as |

### Codificación de acciones

| id | acción |
|---|---|
| 0 / 1 | Mus / No hay mus |
| 2..16 | Descarte, id = 1 + máscara de 4 bits sobre la mano ordenada |
| 17 | Paso |
| 18..56 | Envido N (N = 2..40), id = 16 + N |
| 57..95 | Reenvido N (N = 2..40), id = 55 + N |
| 96 / 97 / 98 | Órdago / Quiero / No quiero |
| 99 | Sin seña |
| 100..110 | Seña k (ver tabla de señas), id = 100 + k |

El motor admite siempre el reglamento completo.

### Espacio de acciones para aprender (`s.rl_legal_mask()`, `s.apply_rl(a)`)

Cuando la máquina **apuesta**, elige en una rejilla con las cantidades habituales; para
**responder** no hay recorte (quiero, no quiero, subir u órdago ante cualquier apuesta) y la
observación ve la cantidad exacta que le han envidado.

| índice RL | acción |
|---|---|
| 0 / 1 | Mus / No hay mus |
| 2..16 | Descarte (máscara 1..15) |
| 17 | Paso |
| 18..25 | Envido 2, 3, 4, 5, 7, 10, 15, 20 |
| 26..29 | Reenvido +2, +3, +5, +10 |
| 30 | Órdago |
| 31 / 32 | Quiero / No quiero |
| 33 | Sin seña |
| 34..44 | Seña k |

Constantes: `me.RL_NUM_ACTIONS` (45), `me.RL_TO_ENGINE`, `me.RL_ACTION_NAMES`.

> ⚠️ El id de un descarte revela posiciones de la mano ordenada. Por eso la observación
> (`obs.rs`) solo muestra a los demás **cuántas** cartas se descartó cada jugador.
