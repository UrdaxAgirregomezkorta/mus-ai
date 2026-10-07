# Entrenamientos

Todas las cifras son **evaluación duplicada** (mismas cartas por silla, equipos cambiados), con
señas y `p_pillar = 0,2`. "Heurístico" es el rival de referencia B1.

## Prueba 1 · desde cero (01/10/2026) — descartada

PPO puro desde una red sin entrenar, 2 núcleos de CPU, 10 minutos (600.000 decisiones).

- Contra el heurístico: del 3 % al 5 %. Prácticamente no aprende.
- Diagnóstico:
  1. Con la red casi aleatoria, las partidas se deciden por órdagos al azar (≈ 11 decisiones
     por asiento y partida), así que la señal es muy ruidosa.
  2. El recorte de gradiente a 0,5 hacía que el crítico se comiera el paso: la política apenas
     cambiaba (KL por actualización ≈ 0,001).
- Cambios: recorte a 5, lr 5e-4, minilotes de 1024, y **arranque por imitación**.

## Prueba 2 · imitación + PPO (01/10/2026)

Máquina: contenedor en la nube con **2 núcleos de CPU, sin GPU**. Red de 0,31 M parámetros.

| Fase | Duración | Decisiones | Resultado |
|---|---|---|---|
| Imitación del heurístico (30 it.) | 9 min | 0,5 M | acierta el 95 % de sus jugadas |
| PPO (it. 31 → 269) | 66 min | 4,0 M | ver curva |

**Evaluación final**: 2.000 parejas = 4.000 partidas por fila, con cartas que no se usaron al entrenar.

| Checkpoint | Contra el heurístico | Contra el aleatorio |
|---|---|---|
| Tras imitar (it. 30) | 45,0 % ± 1,1 | 93,1 % ± 1,5 |
| **It. 90** (~27 min de PPO) | **54,9 % ± 1,2** | 94,9 % ± 1,4 |
| Final (it. 269) | 53,5 % ± 1,3 | 91,8 % ± 1,6 |

**Curva durante el entrenamiento** (% contra el heurístico, 600 partidas por punto, ±3 %):

| it. | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 | 110 | 120 | 130 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| % | 40,8 | 47,8 | 46,8 | 49,7 | 47,3 | 47,5 | 51,8 | 51,0 | 56,0 | 53,7 | 51,5 | 53,3 | 52,8 |

| it. | 140 | 150 | 160 | 170 | 180 | 190 | 200 | 210 | 220 | 230 | 240 | 250 | 260 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| % | 55,8 | 55,3 | 55,8 | 51,2 | 50,2 | 54,0 | 50,5 | 51,3 | 51,0 | 48,3 | 52,0 | 50,7 | 52,3 |

(It. 1-30 = imitación.)

### Conclusiones
- **El método funciona**: tras imitar, el PPO supera al rival del que aprendió. Pasa del 45 % al
  55 % en unos 30 minutos de CPU.
- **Hay un pico y luego una meseta o ligera bajada.** A la vez, la entropía de la política sube
  de 0,18 a 0,53: se vuelve más aleatoria. Cambios para las siguientes:
  - bonus de entropía 0,01 → **0,003** (nuevo valor por defecto);
  - el entrenador guarda **`mejor.pt`** cada vez que mejora contra el heurístico.
- Se encontró y corrigió un fallo: la normalización de ventajas por minilote daba NaN con un
  minilote de 1 elemento (iteración 93). Ahora se normaliza sobre todo el lote, los minilotes
  son de tamaño casi igual, y nunca se aplica un paso con pérdida no finita.
- El mejor cerebro está en `modelos/prueba2_it90.pt`.

### Siguiente paso (en el PC potente)
Entrenamiento largo con más partidas en paralelo y GPU, con los nuevos valores por defecto. Para
no quedarse en el nivel del heurístico, conviene dar más peso al self-play en el `--pool` a
medida que mejore, y después pasar a la liga (fase F4).

## Prueba 3 · velocidad en el PC del usuario (03/10/2026)

Ryzen 5 5600X + RTX 3060, 5 actores × 64 partidas, lotes de 32.768 decisiones, 10 minutos
(30 it. de imitación + 150 de PPO).

| | Nube (prueba 2) | PC del usuario |
|---|---|---|
| Segundos por iteración | ~16 (16.000 decisiones) | ~3,3 (33.000 decisiones): jugar 1,1 s, aprender 2,4 s |
| Decisiones en 10 min | ~0,6 M | **6,1 M** (unas 10 veces más) |
| Contra el heurístico al final | — | **62,0 % ± 3,7** (it. 180, 600 partidas) |
| Contra el aleatorio | — | 95,8 % ± 1,9 |

Ahora la tarjeta gráfica es el cuello de botella (aprender > jugar). Pendiente: confirmar el
62 % con 2.000 partidas (`evaluate --parejas 1000`).

### Estilo del modelo de la prueba 2 (it. 90) frente al heurístico

`python -m musai.train.estilo modelos/prueba2_it90.pt --parejas 300` (600 partidas, 72.000
decisiones; coincide con el heurístico en el 81,7 % de las jugadas):
- **Mucho más prudente ante envites**: con mano media en grande dice "no quiero" el 70 % de las
  veces (heurístico 53 %); en chica, 79 % (heurístico 57 %).
- **Ante órdago, casi nunca quiere** salvo con mano muy buena; incluso con mano fuerte en grande
  solo quiere el 33 % (heurístico 68 %).
- **Se descarta de 3 cartas** más a menudo (63 % frente a 43 %).
- Al abrir el lance juega casi igual que el heurístico (de quien aprendió por imitación).

## Prueba 4 · primer entrenamiento "largo" en el PC (05/10/2026)

Observación de 245 valores, liga activa, pool self 0,4 · pasado 0,3 · heurístico 0,2 · aleatorio 0,1.
El PC se suspendió a la hora de empezar: entrenó **~1 hora real, 998 iteraciones, 33 M decisiones,
223.000 partidas** (la última línea marca "aprender 70304 s" por la suspensión).

**Evaluación de `mejor.pt`**: **64,8 % ± 1,8 contra el heurístico** (2.000 partidas duplicadas).

**Estilo** (`estilo.py`, 1.000 partidas, 120.000 decisiones; coincide con el heurístico en el 77 %):
- **Farolea mucho más**: al abrir el lance con mano débil o media envida el 36-51 % de las veces
  (heurístico ~20 %); en juego, el 69 % (heurístico 9 %).
- **Respeta mucho los envites del rival**: con mano media no quiere el 79-83 % (heurístico 54-59 %),
  e incluso con mano fuerte no quiere el ~30 % (heurístico 0 %).
- **Casi nunca quiere un órdago**: con mano fuerte solo el ~20 % (heurístico ~70 %).
- Corta el mus algo más (52 % frente a 47 %) y casi nunca se descarta de 1 carta.

**Interpretación**: parte de esto es explotar al heurístico, que casi no farolea (envida solo con
manos buenas y echa órdagos solo con manos enormes): respetar sus apuestas y farolear contra él es
lo correcto contra *ese* rival. Contra jugadores que faroleen más, retirarse tanto sería explotable.
Para corregirlo: más peso a self-play y liga y menos al heurístico, entrenamientos más largos y,
más adelante, la prueba de fuego (un explotador entrenado contra la red).
