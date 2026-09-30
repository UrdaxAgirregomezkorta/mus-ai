import os
import sys

# Permite `pytest tests` desde la raíz del repo sin instalar el paquete musai.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
