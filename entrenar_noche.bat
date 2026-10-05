@echo off
rem Entrenamiento largo del Mus. Doble clic para empezar; si ya hay uno, lo retoma.
rem Para pararlo: Ctrl+C una vez (termina la ronda en curso y guarda).
cd /d "%~dp0"
set CARPETA=runs\largo
set HORAS=12
if not exist ".venv\Scripts\python.exe" (
  echo No encuentro el entorno .venv en esta carpeta.
  echo Sigue antes la guia docs\instalacion_windows.md
  pause
  exit /b 1
)
if exist "%CARPETA%\ultimo.pt" (
  echo Retomando el entrenamiento de %CARPETA% durante %HORAS% horas...
  ".venv\Scripts\python.exe" -m musai.train.ppo --out %CARPETA% --resume %CARPETA%\ultimo.pt --hours %HORAS% --batch 32768 --actores 5
) else (
  echo Empezando un entrenamiento nuevo en %CARPETA% durante %HORAS% horas...
  ".venv\Scripts\python.exe" -m musai.train.ppo --out %CARPETA% --bc-iters 30 --hours %HORAS% --batch 32768 --actores 5
)
echo.
echo Terminado. Para ver como ha ido, abre %CARPETA%\grafica.html
pause
