# -*- coding: utf-8 -*-
"""
DATAGEN

@author: betti
"""
from __future__ import annotations
import os, importlib, numpy as np, torch, glob
import matplotlib.pyplot as plt

# at the very top of datagen_two_radar.py
import sys
sys.path.insert(0, r"C:\Users\betti\Desktop\Unsupervised_BettiNet\two_radar\two_radar_predict")
import parameters as params
from parameters import mean_ini, P_ini, Q, R, F
importlib.reload(params)
import MC_sim as new_sim

torch.set_default_dtype(torch.float32)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

root_dir = os.getcwd()
def _fmt(x: float) -> str:
    try:
        return ("{:.6g}".format(float(x))).rstrip("0").rstrip(".")
    except Exception:
        return str(x)

run_dir  = os.path.join(root_dir, f"KNetFiles_{params.n_steps}")
subdirectory_path = os.path.join(
    run_dir, f"q{_fmt(params.sigma_u)}_r{_fmt(params.sigma_r)}_T{params.n_steps}"
)
os.makedirs(subdirectory_path, exist_ok=True)
print("Run folder:", subdirectory_path)

# ---------------- data --------------------
data_path = os.path.join(subdirectory_path, f"MCSim_test_data_{params.n_steps}.pt")
mcs = new_sim.MonteCarloSimulation(
    params.n_steps,
    subdirectory_path,
    f"MCSim_test_data_{params.n_steps}",
    seed=311,
    y_min=0.0,     # enforce trajectories with y >= 0
)

mcs.DataGen(data_path)

