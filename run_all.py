"""Reproduz todo o estudo: teste de gradiente, experimentos E1-E4 e análise.

Uso:  python run_all.py
"""
import os
import subprocess
import sys

env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
for cmd in (["tests/test_gradients.py"], ["-m", "src.experiments"], ["-m", "src.analysis"]):
    subprocess.run([sys.executable, *cmd], check=True, env=env)
