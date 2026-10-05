# Arquitectura técnica · IA de Mus a nivel maestro

*Mus de 4 jugadores (2v2), 8 reyes / 8 ases, vaca a 40. Versión 0.2 — 30/09/2026.*

## Decisiones confirmadas (30/09/2026)
- Reglas: vaca a 40, orden de juego 31 > 32 > 40 > 37…33, punto, reglamento de musarena.
- **Se juega con señas**: 11 señas tradicionales (dos/tres reyes, dos/tres ases, medias, duples,
  31, 30, 29, ciego, solomillo), solo verdaderas, en una fase tras cada reparto y ronda de
  descartes; el compañero siempre las ve y cada rival las pilla con probabilidad `p_pillar`.
- Uso: primero la máquina como **rival** (métrica objetiva de progreso); después chivato y
  entrenador (mismo cerebro); compañero de una persona al final.

## Resumen de decisiones

| Pieza | Elección | Motivo |
|---|---|---|
| Motor de reglas | Motor propio en Rust con bindings Python (`engine/`) | La simulación es el cuello de botella del RL |
| Referencia de reglas y UI | musarena (github.com/mus-cunef/mus) | Oráculo para tests diferenciales; web y arena para jugar con humanos y bots |
| Teoría de juegos / verificación | OpenSpiel 2.x | CFR, Deep CFR, ESCHER y explotabilidad exacta en variantes reducidas |
| Entrenamiento principal | Trainer propio en PyTorch, actor-learner (Ray core opcional) | Pérdidas a medida (KL al imán, crítico oráculo, cabezas de creencias) |
| Algoritmo | PPO regularizado tipo MMD / R-NaD + crítico oráculo + liga | Políticas mixtas (farol) y convergencia hacia equilibrio |
| Interoperabilidad | Wrapper PettingZoo AEC | Solo como API estándar |

Descartados como núcleo: **RLlib** (pesado, API cambiante, incómodo para pérdidas a medida),
**RLCard** (algoritmos clásicos que OpenSpiel ya cubre mejor), **PettingZoo** como motor (es solo una API).

## 1. Reutilizar frente a escribir

- **Reutilizar:** musarena (reglas, oráculo, web, arena de bots), heurísticas de masmus como
  inspiración del baseline, OpenSpiel para validar en juegos pequeños, patrón actor-learner de DouZero.
- **Escribir:** motor rápido (hecho), codificador de observaciones, abstracción de apuestas,
  trainer, evaluación duplicada, aproximador de mejor respuesta (ABR).

## 2. Representación

### 2.1 Cartas
Los palos no influyen en ningún lance: una mano es un multiconjunto de 8 rangos
(A, 4, 5, 6, 7, S, C, R; doses = ases, treses = reyes) → **330 clases de mano**, abstracción sin pérdida.
P(pares) = 0,566 · P(juego) = 0,268 · P(31) = 0,092.

### 2.2 Observación por jugador
| Bloque | Codificación |
|---|---|
| Mano propia | Embedding de clase (330) + conteos por rango (8) + features por lance y equity por asiento |
| Posición | One-hot del asiento relativo a mano |
| Marcador | Puntos propios y rivales (escalar + buckets), vacas, puntos que faltan |
| Fase | Mus/descarte, lance actual, ronda de mus |
| Descartes públicos | Nº de cartas pedidas por cada jugador en cada ronda |
| Declaraciones | Pares y juego sí/no de cada jugador (públicas) |
| Historial de apuestas | Secuencia de tokens (asiento relativo, lance, acción, cantidad) → transformer pequeño |
| Resumen de lances | Apuesta vigente, cantidades, querido/no querido, puntos diferidos |
| Señas (opcional) | Señas vistas del compañero |

Red: tronco compartido; cabezas de **política** (logits enmascarados), **valor** (P de ganar la vaca),
**creencias** (distribución sobre 330 clases para compañero y rivales, supervisada) y **resultado por lance**.
**Crítico oráculo** con las 4 manos solo en entrenamiento.

### 2.3 Acciones
El motor usa 111 ids con el reglamento completo (incluidas las señas). Para aprender se usa
un espacio de **45 acciones** (`engine/src/rl.rs`, decisión del 01/10/2026: rejilla amplia en
lugar de 4 envites): Mus, Corto, 15 descartes, Paso, Envido {2, 3, 4, 5, 7, 10, 15, 20},
Reenvido {+2, +3, +5, +10}, Órdago, Quiero, No quiero, Sin seña y 11 señas. Declaraciones
automáticas. Solo se recorta al **apostar**: se puede responder a cualquier apuesta y la
observación codifica la cantidad exacta, así que no hace falta traducir apuestas humanas.

### 2.4 Cooperación 2v2
- Objetivo teórico: **TMECor** (acuerdo previo legal entre compañeros, sin comunicación durante la mano).
  CFR pierde sus garantías en juegos de equipo.
- Parámetros compartidos entre los 4 asientos: la red compartida *es* el acuerdo previo;
  las señales implícitas emergen del self-play.
- Riesgo de convenciones privadas → cross-play con población, regularización hacia juego humano,
  métrica de "juego con compañero ajeno".
- **Señas**: canal opcional de cheap talk (vocabulario fijo, intercepción rival con probabilidad *p*), fase F4.

## 3. Algoritmo

| Algoritmo | Veredicto |
|---|---|
| CFR / MCCFR tabular | Solo en variantes reducidas como referencia exacta |
| Deep CFR / ESCHER | Benchmark en Mus a 2 jugadores |
| NFSP | Superado |
| DMC (DouZero) | Políticas casi deterministas: explotables en un juego de farol |
| **PPO regularizado (MMD / R-NaD)** | **Elegido** |
| Búsqueda ReBeL / Student of Games | Fase F5: re-resolución por lance con la cabeza de creencias |

Pérdida: `L = PPO_clip + α·KL(π‖π_imán) + β·entropía + auxiliares`; el imán se renueva periódicamente.
Recompensa: ±1 por vaca (shaping temporal con diferencial de puntos). Currículo de marcadores
aleatorios para aprender los finales y el órdago.

## 4. Pipeline

| Fase | Contenido | Criterio de salida |
|---|---|---|
| F0 · Motor | Rust, reglas parametrizadas, diferencial vs musarena | ✅ 23.000 partidas sin discrepancias; ~10⁶ manos/s |
| F1 · Baselines | B0 aleatorio; B1 heurístico con tablas de equity | B1 aplasta a B0 |
| F2 · Validación | Mus a 2 jugadores reducido en OpenSpiel: CFR vs PPO-MMD | Explotabilidad comparable |
| F3 · Self-play | 2v2 completo, crítico oráculo, currículo de marcador | Gana a B1 en duplicado con significación |
| F4 · Liga | Principal + explotadores (estilo AlphaStar), PFSP, señas | ABR baja entre generaciones |
| F5 · Búsqueda y humanos | Re-resolución con creencias, compañero humano, arena musarena | Resultados vs expertos |

## 5. Evaluación
- **Duplicado**: mismo orden de baraja con equipos intercambiados.
- % de vacas y partidas con IC, puntos por mano, ladder Elo.
- **ABR**: explotador entrenado contra el agente congelado = explotabilidad aproximada.
- Rivales externos: bots de musarena, heurístico B1, humanos.

## 6. Próximos pasos
1. ✅ Codificador de observaciones en Rust (`engine/src/obs.rs`): 213 floats + 64 tokens × 23,
   con test de no-fuga (>50.000 comprobaciones; detecta fugas provocadas).
2. ✅ Señas tradicionales en la mesa (`Config::senas`, acciones 99..110, visibilidad por asiento)
   y en la observación (bloque de 44 + tokens), con test de visibilidad y de no-fuga.
3. ✅ Rival de referencia B1 (tablas Monte Carlo por clase de mano × posición × seña del
   compañero) y evaluación duplicada en Rust y Python. B1 gana al aleatorio el 93,7 % ± 0,5;
   B1 con señas gana a B1 sin señas el 53,1 % ± 0,4. Test anti-trampas del bot (detecta una
   trampa provocada).
4. ✅ Espacio de acciones para aprender (45 acciones, rejilla amplia de envites; test de que
   siempre hay acción legal y de que se puede responder a cualquier apuesta).
5. ✅ Entrenamiento: entorno por lotes en Rust (`vecenv.rs`), red de 0,31 M parámetros
   (`musai/agent/net.py`), entrenador PPO + imán con arranque por imitación (`musai/train/ppo.py`).
   Resultados en `docs/entrenamientos.md`.
6. Variante "mus a 2 reducido" como juego de OpenSpiel para la fase F2 (validación teórica).
7. (Mejora menor) añadir a la observación las cartas que yo mismo he tirado en la mano.

## 7. Dónde entrenar (decisión provisional, 01/10/2026)
- **Principal: el ordenador del usuario.** Gratis y sin límite de horas; el trabajo es sobre todo
  simulación en CPU (el motor Rust) con una red pequeña, así que muchos núcleos importan tanto
  como la GPU.
- **Complemento gratuito:** Kaggle Notebooks (~30 h/semana de GPU, sesiones de hasta 12 h según
  fuentes de 2026) y Google Colab gratis (GPU no garantizada, sesiones de hasta 12 h). Útiles para
  pruebas y entrenamientos cortos; el trainer debe **guardar y reanudar desde checkpoints**.
- Para semanas de entrenamiento continuo, la nube gratuita no basta por sus cortes y cuotas.

## 8. Decisiones de entrenamiento (01/10/2026)
- **Recompensa**: por mano, Δ(diferencia de tantos)/40; en la mano que cierra una vaca,
  ±1 − (diferencia previa)/40. Suma exacta por vaca: ±1 (moldeado que no cambia el óptimo).
- **Crítico oráculo**: el valor ve las clases de mano de los otros tres asientos (solo al entrenar).
- **Arranque por imitación del heurístico** (`--bc-iters`, con 25 % de jugadas propias estilo
  DAgger). Motivo: desde cero, con la red casi aleatoria las partidas se deciden por órdagos al
  azar (≈ 11 decisiones por asiento y partida) y la señal es tan ruidosa que tras 600.000
  decisiones apenas pasaba del 3 % al 5 % contra el heurístico. Con imitación, en 9 minutos la red
  acierta el 95 % de las jugadas del heurístico y juega a su nivel; el PPO mejora desde ahí. El
  imán inicial del PPO es esa red imitadora.
- **PPO**: lr 5e-4, 4 épocas, minilotes de 1024, recorte de gradiente 5 (con 0,5 el crítico se
  comía el paso y la política no se movía: KL por actualización ≈ 0,001), ventajas normalizadas
  sobre todo el lote (por minilote producía NaN con minilotes de 1 elemento), KL al imán 0,05,
  imán renovado cada 25 iteraciones.

## 9. Escalado al PC de entrenamiento (03/10/2026)
- Máquina de entrenamiento: PC del usuario con **Ryzen 5 5600X (6 núcleos / 12 hilos) y RTX 3060**;
  desarrollo en el portátil. Configuración inicial: 5 actores × 64 partidas, lotes de 32.768 decisiones.
- Medido en la prueba 2 (2 núcleos, sin GPU): por iteración, ~1 s jugando y ~13 s aprendiendo.
  Con GPU, aprender se acelera mucho y pasa a frenar el jugar. Por eso:
  - `rollout.py`: **procesos actores** (spawn, válido en Windows) con copia de la red en CPU, que
    reciben los pesos en cada iteración (síncrono, on-policy) y devuelven arrays;
  - actualización PPO **vectorizada**: todo el lote en el dispositivo y minilotes por índices.
- Verificado: la imitación con 2 actores sigue la misma curva (65 % → 91 % de acierto en 8 it.).
- Pendiente de medir en la 3060: decisiones/s y segundos por iteración.

## 10. Antes del entrenamiento largo (05/10/2026)
- **Observación ampliada** (al final del vector, 234 → 245): qué cartas ha tirado el propio
  jugador en la mano y estado público de la baraja (mazo, pila de descartes, rebaraje). Los
  modelos anteriores siguen funcionando con los primeros 234 valores (`NetConfig.obs_dim`).
- **Liga**: rival `pasado` en el VecEnv (los asientos rivales los decide Python con una versión
  antigua; sus decisiones no son experiencia). Versión nueva cada 100 iteraciones en
  `<out>/historia/`; cada iteración se elige una (50 % entre las 3 últimas, 50 % cualquiera).
  Pool por defecto: self 0,4 · pasado 0,3 · heurístico 0,2 · aleatorio 0,1. Motivo: evitar
  especializarse en las manías del heurístico y los ciclos de olvido del self-play.
- **Seguimiento**: `grafica.html` tras cada evaluación; `estilo.py` compara decisiones con el
  heurístico en los mismos estados, por situación y fuerza de mano.
