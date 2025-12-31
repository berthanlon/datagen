# -*- coding: utf-8 -*-
"""
Created on Mon Nov 24 19:35:10 2025

@author: betti
"""
from __future__ import annotations
import sys
sys.path.insert(0, r"C:\Users\betti\Desktop\Unsupervised_BettiNet\two_radar\two_radar_predict")

import os
from datetime import datetime
from typing import Optional, Dict

import numpy as np
import torch

import parameters as P
from parameters import to_batched_time_major,h_torch, H_jac_torch, h,  make_R_full
from system_model import SystemModel

# -----------------------------------------------------------------------------
# Geometry / numerics
# -----------------------------------------------------------------------------
_EPS: float = 1e-12

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def to_batched_time_major(z) -> np.ndarray:
    """Ensure measurement arrays are (B,T,nz) from (B,nz,T) or (T,nz)."""
    if isinstance(z, torch.Tensor):
        z = z.detach().cpu().numpy()
    z = np.asarray(z)
    if z.ndim == 3:
        return np.transpose(z, (0, 2, 1)).astype(np.float32, copy=False)
    if z.ndim == 2:
        return z[None, ...].astype(np.float32, copy=False)
    raise ValueError(f"Unexpected measurement shape {z.shape}")

# ---- Torch measurement & Jacobian ----
def h_torch(x: torch.Tensor) -> torch.Tensor:
    # x: (B,nx) with [x, xdot, y, ydot]
    x_pos = x[:, 0]; y_pos = x[:, 2]
    r1 = torch.sqrt(x_pos**2 + y_pos**2 + _EPS)
    r2 = torch.sqrt((x_pos - P.RADAR_BASELINE)**2 + y_pos**2 + _EPS)
    return torch.stack([r1, r2], dim=-1)

def H_jac_torch(x: torch.Tensor) -> torch.Tensor:
    B_, nx_ = x.shape[0], x.shape[1]
    x_pos = x[:, 0]; y_pos = x[:, 2]
    r1 = torch.sqrt(x_pos**2 + y_pos**2 + _EPS)
    r2 = torch.sqrt((x_pos - P.RADAR_BASELINE)**2 + y_pos**2 + _EPS)
    H = torch.zeros(B_, 2, nx_, device=x.device, dtype=x.dtype)
    H[:, 0, 0] = x_pos / r1;                H[:, 0, 2] = y_pos / r1
    H[:, 1, 0] = (x_pos - P.RADAR_BASELINE) / r2; H[:, 1, 2] = y_pos / r2
    return H

# ---- NumPy measurement for simulator ----
def h(x: np.ndarray) -> np.ndarray:
    x_pos = x[0]; y_pos = x[2]
    r1 = np.sqrt(x_pos**2 + y_pos**2)
    r2 = np.sqrt((x_pos - P.RADAR_BASELINE)**2 + y_pos**2)
    return np.array([r1, r2], dtype=np.float32)

def make_R_full(R_in, nz: int) -> np.ndarray:
    R_np = np.array(R_in, dtype=np.float32)
    if R_np.ndim == 0:
        R_full = np.diag(np.full(nz, R_np, dtype=np.float32))
    elif R_np.ndim == 1:
        R_full = np.diag(R_np.astype(np.float32))
    else:
        R_full = R_np
    return R_full + 1e-8 * np.eye(nz, dtype=np.float32)


# -----------------------------------------------------------------------------
# Monte Carlo simulator
# -----------------------------------------------------------------------------
class MonteCarloSimulation:
    def __init__(
        self,
        nSteps: int,
        baseDir: str,
        fileName: str,
        seed: int = 0,
        y_min: float | None = None,   # new: enforce y >= y_min if not None
    ) -> None:
        self.nSteps = nSteps
        self.folderName = baseDir
        self.seed = seed if seed > 0 else 0
        self.mean_ini = P.mean_ini
        self.y_min = y_min

        self.dataFilename = os.path.join(self.folderName, fileName)
        self.MLETrajFilename = os.path.join(self.folderName, fileName + "_MLETraj.npy")
        self.KNetTrajFilename = os.path.join(self.folderName, fileName + "_KNetTraj.npy")

        self.X_true = np.array([])
        self.measurements = np.array([])

        self.strTime = datetime.today().strftime("%m.%d.%y") + "_" + datetime.now().strftime("%H:%M:%S")
        print("Current Time =", self.strTime)
        print(f"Initialised MC object, nSteps = {nSteps}, fileName = {fileName}, seed = {seed}")

    def generateTrajectory(self, meanIni: Optional[np.ndarray] = None) -> None:
            if self.seed > 0:
                np.random.seed(self.seed)
                print("Using random seed", self.seed, "reset seed to 0")
                self.seed = 0
    
            # retry until trajectory respects y_min (if requested)
            while True:
                # state: [x, xdot, y, ydot]
                self.X_true = np.zeros((4, self.nSteps), dtype=np.float32)
                self.measurements = np.zeros((2, self.nSteps), dtype=np.float32)
    
                if meanIni is None:
                    meanIni = self.mean_ini
                x0 = meanIni + P.chol_ini @ np.random.randn(4)
                self.X_true[:, 0] = x0
    
                self.measurements[:, 0] = h(self.X_true[:, 0]) + P.chol_R @ np.random.randn(2)
                for k in range(1, self.nSteps):
                    self.X_true[:, k] = P.F @ self.X_true[:, k - 1] + P.chol_Q @ np.random.randn(4)
                    self.measurements[:, k] = h(self.X_true[:, k]) + P.chol_R @ np.random.randn(2)
    
                # if no constraint, accept immediately
                if self.y_min is None:
                    break
    
                # enforce: all y >= y_min
                y_traj = self.X_true[2, :]
                if np.all(y_traj >= self.y_min):
                    break  # valid trajectory
                else:
                    # try again with new noise draw
                    # (np.random has already advanced; no need to reseed)
                    continue

    def generateSequenceTorch(self) -> None:
        self.generateTrajectory()

    def getTrajectoryArrays(self) -> dict:
        return {"X_true": self.X_true, "measurements": self.measurements}

    def getTrajectoryArraysTorch(self) -> dict:
        return {"X_true": torch.tensor(self.X_true), "measurements": torch.tensor(self.measurements)}

    def DataGen(self, fileName: str, randomInit: bool = False):
        sys_model = SystemModel(
            torch.tensor(P.F), torch.tensor(P.Q), h, torch.tensor(P.R),
            P.n_steps, P.n_steps,
        )
        sys_model.InitSequence(P.mean_ini, P.P_ini)
        sys_model.SetTrajectoryGenerator(self)

        T_int = int(P.n_steps)
        sys_model.GenerateBatch(P.N_E,  T_int, randomInit=randomInit); training_gt  = sys_model.gt; training_measurements = sys_model.meas
        sys_model.GenerateBatch(P.N_CV, T_int, randomInit=randomInit); cv_gt       = sys_model.gt; cv_measurements      = sys_model.meas
        sys_model.GenerateBatch(P.N_T,  T_int, randomInit=randomInit); test_gt     = sys_model.gt; test_measurements    = sys_model.meas

        _dir = os.path.dirname(fileName)
        if _dir: os.makedirs(_dir, exist_ok=True)
        if not os.path.splitext(fileName)[1]: fileName = fileName + ".pt"

        torch.save([training_measurements, training_gt, cv_measurements, cv_gt, test_measurements, test_gt], fileName)
        print(f"training data saved, loc={fileName}")

    def DataLoader(self, fileName: str):
        return torch.load(fileName)
