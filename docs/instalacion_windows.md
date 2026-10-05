# Instalación en Windows

Dos ordenadores, dos papeles:

| | Portátil (i5-1135G7, 8 GB, Iris Xe) | PC potente (Ryzen 5 5600X, RTX 3060) |
|---|---|---|
| Para qué | Programar, tests, pruebas de minutos | Entrenamientos de horas o días |
| Tarjeta gráfica | No sirve para PyTorch: se usa el procesador | NVIDIA → PyTorch con CUDA |
| Quién juega las partidas | El proceso principal (`--actores 0`, automático sin GPU) | 5 procesos "actores" (6 núcleos − 1 para el proceso que usa la tarjeta) |
| Ajustes | `--envs 32 --threads 4` | ver el comando de la sección 3 |

> El portátil tenía solo ~340 MB de memoria libre. Antes de entrenar en él, cierra el navegador y
> otros programas pesados; si no, Windows tirará del disco y todo irá muy lento.

## 1. Programas (una vez en cada ordenador)

1. **Git**: <https://git-scm.com/download/win> (opciones por defecto).
2. **Python 3.11 o 3.12**: <https://www.python.org/downloads/>. Marca **"Add python.exe to PATH"**.
3. **Rust**: <https://rustup.rs> → `rustup-init.exe`. Si pide las *Visual Studio C++ Build Tools*,
   acepta: son necesarias para compilar el motor.

Abre una terminal nueva (PowerShell) y comprueba: `git --version`, `python --version`, `cargo --version`.

## 2. El proyecto

```powershell
# Una sola vez por ordenador: permitir que PowerShell active entornos de Python
# (responde S cuando pregunte)
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# Descomprime mus-ai.zip. Ojo: Windows suele crear mus-ai\mus-ai. Entra en la carpeta
# que contiene README.md, engine, musai y tests:
cd "$HOME\Downloads\mus-ai\mus-ai"
python -m venv .venv
.venv\Scripts\Activate.ps1      # verás (.venv) al principio de la línea
pip install numpy maturin pytest psutil
```

**PyTorch**
- Portátil (sin NVIDIA): `pip install torch`
- PC con NVIDIA: `pip install torch --index-url https://download.pytorch.org/whl/cu128`
  (si dice que no encuentra versión, entra en <https://pytorch.org/get-started/locally/>, elige
  *Windows · Pip · Python · CUDA* y copia el comando que te da).

**Motor del Mus**
```powershell
cd engine
maturin develop --release       # compila Rust e instala mus_engine en el .venv (1-3 min la 1ª vez)
cd ..
```

**Comprobar que todo funciona**
```powershell
git clone https://github.com/mus-cunef/mus musarena_ref   # árbitro de reglas para los tests
pip install -e musarena_ref
python -m pytest tests -q   # "python -m" evita que el antivirus bloquee pytest.exe
python -c "import torch; print('GPU:', torch.cuda.is_available())"
```

## 3. Entrenar

### Con doble clic (lo normal)

En la carpeta del proyecto hay tres archivos:

| Archivo | Qué hace |
|---|---|
| `entrenar_noche.bat` | Entrena 12 horas en `runs\largo`. Si ya hay un entrenamiento, **lo retoma** donde se quedó. Para pararlo: Ctrl+C una vez (termina la ronda, guarda y sale). |
| `ver_grafica.bat` | Abre las gráficas del entrenamiento (`runs\largo\grafica.html`). Se puede usar mientras entrena; la página se recarga sola cada minuto. |
| `analizar_estilo.bat` | Compara el estilo del mejor cerebro con el del rival de referencia y lo guarda en `runs\largo\estilo.txt`. |

### Con comandos

```powershell
# prueba corta (portátil): 10 iteraciones imitando al heurístico y luego PPO
python -m musai.train.ppo --out runs\prueba --bc-iters 10 --minutes 15 --envs 32 --threads 4

# PC (Ryzen 5 5600X + RTX 3060)
# 1) prueba de 10 minutos para ver la velocidad
python -m musai.train.ppo --out runs\velocidad --bc-iters 30 --minutes 10 --batch 32768 --actores 5

# 2) entrenamiento largo; Ctrl+C termina la iteración, guarda y sale
python -m musai.train.ppo --out runs\largo --bc-iters 30 --hours 12 --batch 32768 --actores 5
python -m musai.train.ppo --out runs\largo --resume runs\largo\ultimo.pt --hours 12 --batch 32768 --actores 5

# medir la red contra el rival de referencia (1000 parejas = 2000 partidas)
python -m musai.train.evaluate runs\largo\ultimo.pt --rival heuristico --parejas 1000
```

Al arrancar verás `dispositivo: cuda` (si pone `cpu`, PyTorch no ve la tarjeta: reinstálalo con
el comando de pytorch.org) y `actores: N`. Cada línea indica cuánto tarda en **jugar** y en
**aprender**:
- si "aprender" es mucho mayor que "jugar", la tarjeta va sobrada de trabajo: no pasa nada;
- si "jugar" es mucho mayor, prueba `--actores 8` (el 5600X tiene 12 hilos) o `--envs 128`, y
  quédate con lo que dé más decisiones por segundo (`dec/s`).

Cada entrenamiento deja en su carpeta:
- `log.csv`: una fila por iteración (se abre con Excel); las columnas `eval_heur` y
  `eval_alea` son el % de partidas ganadas contra el heurístico y el aleatorio.
- `ultimo.pt`: el cerebro guardado (para reanudar).
- `mejor.pt`: el cerebro con la mejor evaluación contra el heurístico.
- `grafica.html`: las gráficas, regeneradas tras cada evaluación.
- `historia\`: versiones antiguas del cerebro (una cada 100 iteraciones) contra las que juega (la liga).
- `salida.txt` si lo lanzas redirigiendo la salida.

**Importante en el PC potente:** en *Configuración → Sistema → Inicio/apagado y suspensión*, pon
"Suspender: Nunca" mientras entrena. Si se suspende, basta con reanudar con `--resume`.

## 4. Actualizar a una versión nueva del proyecto

Cuando recibas un `mus-ai.zip` nuevo (guárdalo en Descargas), en PowerShell:

```powershell
Expand-Archive -Force "$HOME\Downloads\mus-ai.zip" "$HOME\Downloads\mus-ai"
cd "$HOME\Downloads\mus-ai\mus-ai"
.\.venv\Scripts\Activate.ps1
cd engine
maturin develop --release        # solo hace falta si cambió el motor; no pasa nada por repetirlo
cd ..
python -m pytest tests -q
```

Si el archivo se descargó con otro nombre (por ejemplo `mus-ai (1).zip`), cámbialo en la primera
línea. Tus entrenamientos (`runs\`) no se tocan.

## 5. Trabajar desde el portátil con el PC potente

Lo más sencillo:
1. Sube el proyecto a un **repositorio privado de GitHub**. Programas en el portátil, haces
   `git push`, y en el PC `git pull` + `maturin develop --release` si cambió el motor.
2. Para lanzar y vigilar entrenamientos sin moverte, instala **Escritorio remoto de Chrome**
   (gratis) en el PC y conéctate desde el portátil.
