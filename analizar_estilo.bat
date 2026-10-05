@echo off
rem Compara el estilo del mejor cerebro con el del rival de referencia (tarda 1-2 minutos).
cd /d "%~dp0"
".venv\Scripts\python.exe" -m musai.train.estilo runs\largo\mejor.pt --parejas 500
echo.
echo El informe queda guardado en runs\largo\estilo.txt
pause
