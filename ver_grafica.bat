@echo off
rem Genera y abre las graficas del entrenamiento largo (se puede usar mientras entrena).
cd /d "%~dp0"
".venv\Scripts\python.exe" -m musai.train.grafica runs\largo
start "" "runs\largo\grafica.html"
