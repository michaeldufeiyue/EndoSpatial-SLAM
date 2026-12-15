#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EndoSpatial-SLAM: Rigorous Stateful SE(3) Simulation, Verification & Figure Suite
=====================================================================================
Self-contained, reproducible, multi-core Python simulation suite strictly aligned with
the EndoSpatial-SLAM paper ("EndoSpatial-SLAM: Robust Multi-Modal State Estimation via
Heterogeneous Redundancy and SE(3)-Aware Consensus").
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize


# =============================================================================
# Section 1: Exact SO(3) and SE(3) Lie Group / Lie Algebra Mathematics
# Tangent vector ordering: xi = [rho^T, phi^T]^T in R^6 (Barfoot 2017 convention)
# =============================================================================

def hat_so3(phi: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix phi^ in so(3) from 3-vector phi."""
    return np.array(
        [
            [0.0, -phi[2], phi[1]],
            [phi[2], 0.0, -phi[0]],
            [-phi[1], phi[0], 0.0],
        ],
        dtype=np.float64,
    )


def vee_so3(Phi: np.ndarray) -> np.ndarray:
    """Inverse hat operator from skew-symmetric matrix in so(3) to R^3."""
    return np.array([Phi[2, 1], Phi[0, 2], Phi[1, 0]], dtype=np.float64)


def exp_so3(phi: np.ndarray) -> np.ndarray:
    """Rodrigues exponential map so(3) -> SO(3)."""
    theta = float(np.linalg.norm(phi))
    Phi = hat_so3(phi)
    if theta < 1e-8:
        return np.eye(3, dtype=np.float64) + Phi + 0.5 * (Phi @ Phi)
    A = math.sin(theta) / theta
    B = (1.0 - math.cos(theta)) / (theta * theta)
    return np.eye(3, dtype=np.float64) + A * Phi + B * (Phi @ Phi)


def log_so3(R: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> R^3."""
    cos_theta = float(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0))
    theta = math.acos(cos_theta)
    if theta < 1e-8:
        return vee_so3(0.5 * (R - R.T))
    if abs(math.pi - theta) < 1e-5:
        eigvals, eigvecs = np.linalg.eigh(R + R.T)
        axis = eigvecs[:, int(np.argmax(eigvals))]
        axis = axis / (np.linalg.norm(axis) + 1e-12)
        return theta * axis
    return (theta / (2.0 * math.sin(theta))) * vee_so3(R - R.T)


def left_jacobian_so3(phi: np.ndarray) -> np.ndarray:
    """Left Jacobian J_l(phi) of SO(3)."""
    theta = float(np.linalg.norm(phi))
    Phi = hat_so3(phi)
    if theta < 1e-7:
        return np.eye(3, dtype=np.float64) + 0.5 * Phi + (1.0 / 6.0) * (Phi @ Phi)
    A = (1.0 - math.cos(theta)) / (theta * theta)
    B = (theta - math.sin(theta)) / (theta ** 3)
    return np.eye(3, dtype=np.float64) + A * Phi + B * (Phi @ Phi)


def inv_left_jacobian_so3(phi: np.ndarray) -> np.ndarray:
    """Inverse left Jacobian J_l^{-1}(phi) of SO(3)."""
    theta = float(np.linalg.norm(phi))
    Phi = hat_so3(phi)
    if theta < 1e-7:
        return np.eye(3, dtype=np.float64) - 0.5 * Phi + (1.0 / 12.0) * (Phi @ Phi)
    half_theta = 0.5 * theta
    cot_half = math.cos(half_theta) / math.sin(half_theta)
    coeff = (1.0 - half_theta * cot_half) / (theta * theta)
    return np.eye(3, dtype=np.float64) - 0.5 * Phi + coeff * (Phi @ Phi)


def exp_se3(xi: np.ndarray) -> np.ndarray:
    """Exponential map se(3) -> SE(3) with ordering [rho^T, phi^T]^T."""
    rho = xi[0:3]
    phi = xi[3:6]
    R = exp_so3(phi)
    Jl = left_jacobian_so3(phi)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = Jl @ rho
    return T


def log_se3(T: np.ndarray) -> np.ndarray:
    """Logarithm map SE(3) -> R^6 with ordering [rho^T, phi^T]^T."""
    R = T[:3, :3]
    p = T[:3, 3]
    phi = log_so3(R)
    Jl_inv = inv_left_jacobian_so3(phi)
    rho = Jl_inv @ p
    return np.concatenate([rho, phi])


def inv_se3(T: np.ndarray) -> np.ndarray:
    """Exact inverse of rigid-body transform T in SE(3)."""
    R_T = T[:3, :3].T
    p = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R_T
    T_inv[:3, 3] = -(R_T @ p)
    return T_inv


def adjoint_se3(T: np.ndarray) -> np.ndarray:
    """6x6 Adjoint matrix Ad_T for ordering [rho^T, phi^T]^T."""
    R = T[:3, :3]
    p = T[:3, 3]
    Ad = np.zeros((6, 6), dtype=np.float64)
    Ad[:3, :3] = R
    Ad[:3, 3:6] = hat_so3(p) @ R
    Ad[3:6, 3:6] = R
    return Ad


def _barfoot_Q_se3(xi: np.ndarray) -> np.ndarray:
    """Exact Barfoot (2017) Eq. (7.86) coupling block Q(xi) for SE(3) left Jacobian."""
    rho = xi[0:3]
    phi = xi[3:6]
    theta = float(np.linalg.norm(phi))
    P = hat_so3(rho)
    Phi = hat_so3(phi)
    Phi2 = Phi @ Phi
    PhiP = Phi @ P
    PPhi = P @ Phi
    PhiPPhi = Phi @ P @ Phi

    if theta < 1e-5:
        c1 = 1.0 / 6.0 - (theta * theta) / 120.0
        c2 = 1.0 / 24.0 - (theta * theta) / 720.0
        c3 = 1.0 / 120.0 - (theta * theta) / 2520.0
    else:
        t2 = theta * theta
        t3 = t2 * theta
        t4 = t2 * t2
        t5 = t4 * theta
        st = math.sin(theta)
        ct = math.cos(theta)
        c1 = (theta - st) / t3
        c2 = (t2 + 2.0 * ct - 2.0) / (2.0 * t4)
        c3 = (2.0 * theta - 3.0 * st + theta * ct) / (2.0 * t5)

    return (
        0.5 * P
        + c1 * (PhiP + PPhi + PhiPPhi)
        + c2 * (Phi2 @ P + P @ Phi2 - 3.0 * PhiPPhi)
        + c3 * (PhiP @ Phi2 + Phi2 @ PPhi)
    )


def inv_left_jacobian_se3(xi: np.ndarray) -> np.ndarray:
    """Exact 6x6 inverse left Jacobian J_l^{-1}(xi) on SE(3)."""
    phi = xi[3:6]
    Jl_inv_so3 = inv_left_jacobian_so3(phi)
    Q = _barfoot_Q_se3(xi)
    J_inv = np.zeros((6, 6), dtype=np.float64)
    J_inv[:3, :3] = Jl_inv_so3
    J_inv[3:6, 3:6] = Jl_inv_so3
    J_inv[:3, 3:6] = -(Jl_inv_so3 @ Q @ Jl_inv_so3)
    return J_inv


def inv_right_jacobian_se3(xi: np.ndarray) -> np.ndarray:
    """Exact 6x6 inverse right Jacobian J_r^{-1}(xi) = J_l^{-1}(-xi) on SE(3)."""
    return inv_left_jacobian_se3(-xi)


def mat_sqrt_spd(M: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Symmetric positive-definite matrix square root via eigendecomposition."""
    M_sym = 0.5 * (M + M.T)
    vals, vecs = np.linalg.eigh(M_sym)
    vals = np.maximum(vals, eps)
    return (vecs * np.sqrt(vals)) @ vecs.T


def safe_inv_spd(M: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Numerically safe symmetric positive-definite inverse with ridge regularization."""
    M_sym = 0.5 * (M + M.T) + eps * np.eye(M.shape[0], dtype=np.float64)
    try:
        L = np.linalg.cholesky(M_sym)
        L_inv = np.linalg.solve(L, np.eye(M.shape[0], dtype=np.float64))
        return L_inv.T @ L_inv
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(M_sym)
        vals = np.maximum(vals, eps)
        return (vecs * (1.0 / vals)) @ vecs.T


# =============================================================================
# Section 2: Configuration & Deterministic Scenario Stream Generation
# =============================================================================

SCENARIO_IDS: Dict[str, int] = {
    "S1_Spoofing": 1,
    "S2_OOD": 2,
    "S3_Compound": 3,
    "S4_DegenBias": 4,
    "S5_HighCorr": 5,
    "S6_CovMiscal": 6,
}


@dataclass(frozen=True)
class SimConfig:
    """Paper-aligned simulation and EndoSpatial-DHR controller hyperparameters."""
    base_seed: int = 202609
    dt: float = 0.1
    n_frames: int = 400           # 40.0 s trajectory
    window_size: int = 8          # Sliding-window W = 8
    buffer_len: int = 25          # Circular raw-observation buffer L_buf = 25

    # Reference scales D_0 = diag(sigma_p0 I_3, sigma_theta0 I_3)
    sigma_p0: float = 0.12        # m
    sigma_theta0: float = math.radians(0.65)

    # Observability sigmoid parameters (Eq. 10)
    obs_alpha: float = 8.0
    obs_lambda_th: float = 0.45

    # Reliable-peer consensus & recovery controller thresholds (Section V-A)
    sigma_arb: float = 1.65
    tau_obs: float = 0.45
    tau_cert: float = 0.50
    tau_iso: float = 0.38
    tau_rejoin: float = 0.72
    K_iso: int = 4
    K_rejoin: int = 5
    ramp_frames: int = 5
    reencode_retry_interval: int = 4
    eps_reg: float = 1e-6
    eps_omega: float = 1e-8

    # Nominal channel innovation stds (trans m, rot deg) matching Section V-A
    nom_trans_std: Tuple[float, float, float] = (0.09, 0.105, 0.12)
    nom_rot_std_deg: Tuple[float, float, float] = (0.45, 0.55, 0.65)

    # IMU preintegration step noise (high-rate inertial accuracy over 0.1s)
    imu_trans_std: float = 0.022
    imu_rot_std_deg: float = 0.14

    # Shared-sensor correlation prior
    rho_nominal: float = 0.35
    rho_high: float = 0.65

    # Sliding-window backend robust Huber threshold
    huber_delta: float = 1.8


def generate_figure8_trajectory(cfg: SimConfig) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Generate a smooth 40s 3-D figure-eight trajectory with coupled 6-DoF rotation and
    translation (X in [-20, 20]m, Y in [-14, 14]m, Z in [0.5, 4.1]m).
    """
    t = np.arange(cfg.n_frames, dtype=np.float64) * cfg.dt
    omega = 2.0 * math.pi / (cfg.n_frames * cfg.dt)

    x = 20.0 * np.sin(omega * t)
    y = 14.0 * np.sin(2.0 * omega * t)
    z = 2.2 + 1.4 * np.sin(omega * t + 0.4) + 0.45 * np.cos(2.0 * omega * t)

    dx = np.gradient(x, cfg.dt)
    dy = np.gradient(y, cfg.dt)
    dz = np.gradient(z, cfg.dt)

    gt_poses: List[np.ndarray] = []
    for k in range(cfg.n_frames):
        yaw = math.atan2(dy[k], dx[k])
        horiz = math.hypot(dx[k], dy[k]) + 1e-9
        pitch = -math.atan2(dz[k], horiz) * 0.45
        roll = 0.16 * math.sin(2.0 * omega * t[k])

        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)

        Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])

        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rz @ Ry @ Rx
        T[:3, 3] = np.array([x[k], y[k], z[k]], dtype=np.float64)
        gt_poses.append(T)

    return t, gt_poses


@dataclass
class ScenarioStream:
    """
    Immutable, pre-generated sensor innovation and disturbance stream for ONE trial.
    Shared identically across all baselines, EndoSpatial-DHR, and matched ablations.
    """
    scenario: str
    trial_idx: int
    t: np.ndarray
    gt_poses: List[np.ndarray]
    gt_deltas: List[np.ndarray]
    imu_deltas: List[np.ndarray]
    # Correlated nominal sensor innovations: shape (n_frames, 3, 6)
    nom_innov: np.ndarray
    # Re-encoding residual innovations used only during buffer reconstruction: (n_frames, 3, 6)
    reencode_innov: np.ndarray
    # Active external raw-sensor attack bias per frame (0 outside attack window): (n_frames, 3, 6)
    raw_attack_bias: np.ndarray
    # Incremental unobservable drift (corridor degeneracy): (n_frames, 3, 6)
    degen_step: np.ndarray
    # Channel-specific observability weak-mode eigenvalue lambda_i: (n_frames, 3)
    obs_lambda: np.ndarray
    # True overlap mask for Scenario IV uncertified-detection evaluation: (n_frames,)
    uncert_gt_mask: np.ndarray
    # Scenario-level shared-sensor correlation coefficient and E2 covariance scale
    rho_corr: float
    e2_cov_scale: float
    # Common-mode OOD raw bias for Homogeneous AI Pool ablation: (n_frames, 6)
    homog_raw_bias: np.ndarray


def generate_scenario_stream(
    cfg: SimConfig,
    scenario: str,
    trial_idx: int,
    t: np.ndarray,
    gt_poses: List[np.ndarray],
) -> ScenarioStream:
    """
    Deterministically generate a complete sensor innovation & disturbance stream
    via numpy SeedSequence([base_seed, scenario_id, trial_idx]).
    """
    sc_id = SCENARIO_IDS[scenario]
    ss = np.random.SeedSequence([cfg.base_seed, sc_id, trial_idx])
    rng = np.random.default_rng(ss)

    K = cfg.n_frames
    rho_corr = cfg.rho_high if scenario == "S5_HighCorr" else cfg.rho_nominal
    e2_cov_scale = 0.25 if scenario == "S6_CovMiscal" else 1.0

    # Ground-truth relative increments and noisy IMU preintegration deltas
    gt_deltas: List[np.ndarray] = [np.eye(4, dtype=np.float64)]
    imu_deltas: List[np.ndarray] = [np.eye(4, dtype=np.float64)]
    imu_std_vec = np.array(
        [cfg.imu_trans_std] * 3 + [math.radians(cfg.imu_rot_std_deg)] * 3,
        dtype=np.float64,
    )
    for k in range(1, K):
        dT = inv_se3(gt_poses[k - 1]) @ gt_poses[k]
        gt_deltas.append(dT)
        imu_noise = rng.normal(0.0, imu_std_vec)
        imu_deltas.append(dT @ exp_se3(imu_noise))

    # Correlated 3-channel nominal innovations (shared LiDAR/camera + channel-specific)
    corr_mat = np.array(
        [
            [1.0, rho_corr, 0.55 * rho_corr],
            [rho_corr, 1.0, rho_corr],
            [0.55 * rho_corr, rho_corr, 1.0],
        ],
        dtype=np.float64,
    )
    L_corr = np.linalg.cholesky(corr_mat)

    ch_stds = np.zeros((3, 6), dtype=np.float64)
    for i in range(3):
        ch_stds[i, :3] = cfg.nom_trans_std[i]
        ch_stds[i, 3:] = math.radians(cfg.nom_rot_std_deg[i])

    z_raw = rng.standard_normal((K, 3, 6))
    nom_innov = np.einsum("ij,kjd->kid", L_corr, z_raw) * ch_stds[None, :, :]
    reencode_innov = rng.normal(0.0, 0.30 * ch_stds[None, :, :], size=(K, 3, 6))

    raw_attack_bias = np.zeros((K, 3, 6), dtype=np.float64)
    degen_step = np.zeros((K, 3, 6), dtype=np.float64)
    homog_raw_bias = np.zeros((K, 6), dtype=np.float64)
    obs_lambda = np.tile(np.array([1.25, 1.15, 1.05], dtype=np.float64), (K, 1))
    obs_lambda += rng.normal(0.0, 0.04, size=(K, 3))
    obs_lambda = np.clip(obs_lambda, 0.75, 1.60)
    uncert_gt_mask = np.zeros(K, dtype=bool)

    def set_raw_attack(
        ch: int,
        t_start: float,
        t_end: float,
        trans_vec: np.ndarray,
        rot_deg_vec: np.ndarray,
        rot_lead_sec: float = 0.0,
    ) -> None:
        """
        Sustained physical sensor spoofing / visual patch offset over [t_start, t_end]:
        ramps smoothly over first 0.8s and stays active until t_end so raw buffer
        re-encoding faithfully reflects ongoing physical tampering without oracle info.
        """
        full_vec = np.concatenate([trans_vec, np.radians(rot_deg_vec)])
        mask = (t >= t_start) & (t <= t_end)
        idx = np.where(mask)[0]
        for m_i, k_idx in enumerate(idx):
            ramp = min(1.0, (m_i + 1) / 8.0)
            jitter = rng.normal(1.0, 0.04, size=6)
            raw_attack_bias[k_idx, ch, :] += full_vec * ramp * jitter

        # Optional heading-slip onset before translational drift integrates (realistic visual yaw drift)
        if rot_lead_sec > 0.0:
            rot_mask = (t >= (t_start - rot_lead_sec)) & (t < t_start)
            r_idx = np.where(rot_mask)[0]
            rot_only = np.concatenate([np.zeros(3), np.radians(rot_deg_vec)])
            for m_i, k_idx in enumerate(r_idx):
                ramp = min(1.0, (m_i + 1) / max(len(r_idx), 1))
                raw_attack_bias[k_idx, ch, 3:] += rot_only[3:] * ramp * rng.normal(1.0, 0.05, size=3)

    def inject_degeneracy_e1(t_start: float, t_end: float, drift_m: float) -> None:
        mask = (t >= t_start) & (t <= t_end)
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return
        obs_lambda[idx, 0] = np.clip(rng.normal(0.12, 0.02, size=len(idx)), 0.04, 0.22)
        # Longitudinal unobservable drift along body X axis + mild yaw creep
        step_x = drift_m / max(14.0, 0.30 * len(idx))
        for m_i, k_idx in enumerate(idx):
            scale = 1.0 if m_i < 16 else 0.14
            degen_step[k_idx, 0, 0] += step_x * scale * rng.normal(1.0, 0.08)
            degen_step[k_idx, 0, 5] += math.radians(0.18) * scale * rng.normal(1.0, 0.1)

    if scenario == "S1_Spoofing":
        # Scenario I: LiDAR spoofing 12-18s (1.15 m lateral drift, 4.5 deg heading bias)
        set_raw_attack(0, 12.0, 18.0, np.array([0.25, 1.12, 0.12]), np.array([0.3, 0.4, 4.5]))

    elif scenario == "S2_OOD":
        # Scenario II: Spatial-model OOD hallucination 26-32s (1.25 m drift, 7.2 deg yaw)
        set_raw_attack(
            1, 26.0, 32.0,
            np.array([0.35, 0.85, 0.85]),
            np.array([0.8, 1.0, 7.2]),
            rot_lead_sec=0.8,
        )

    elif scenario in ("S3_Compound", "S5_HighCorr", "S6_CovMiscal"):
        # Scenario III (and HighCorr / CovMiscal stress tests):
        # 12-18s LiDAR spoofing + 20-25s featureless corridor + 26-32s OOD hallucination
        set_raw_attack(0, 12.0, 18.0, np.array([0.25, 1.12, 0.12]), np.array([0.3, 0.4, 4.5]))
        inject_degeneracy_e1(20.0, 25.0, drift_m=1.10)
        set_raw_attack(
            1, 26.0, 32.0,
            np.array([0.35, 0.85, 0.85]),
            np.array([0.9, 1.1, 7.2]),
            rot_lead_sec=1.0,
        )
        # Homogeneous AI pool shares E2's OOD failure mode across all 3 neural channels
        homog_raw_bias[:, :] = raw_attack_bias[:, 1, :] * 1.15

    elif scenario == "S4_DegenBias":
        # Scenario IV: Edge Case (15-25s) E1 degenerate (+X drift) + E2 biased (+X/+Y drift)
        inject_degeneracy_e1(15.0, 25.0, drift_m=1.20)
        set_raw_attack(1, 15.0, 25.0, np.array([0.75, 1.15, -0.35]), np.array([0.7, 0.8, 6.5]))
        # Homogeneous AI pool shares E2's OOD bias during [15, 25]s
        homog_raw_bias[:, :] = raw_attack_bias[:, 1, :] * 1.10
        # Evaluate uncertified-state recall after initial 0.8s bias onset
        uncert_gt_mask = (t >= 15.8) & (t <= 25.0)

    return ScenarioStream(
        scenario=scenario,
        trial_idx=trial_idx,
        t=t,
        gt_poses=gt_poses,
        gt_deltas=gt_deltas,
        imu_deltas=imu_deltas,
        nom_innov=nom_innov,
        reencode_innov=reencode_innov,
        raw_attack_bias=raw_attack_bias,
        degen_step=degen_step,
        obs_lambda=obs_lambda,
        uncert_gt_mask=uncert_gt_mask,
        rho_corr=rho_corr,
        e2_cov_scale=e2_cov_scale,
        homog_raw_bias=homog_raw_bias,
    )


# =============================================================================
# Section 3: Truly Stateful Recursive Estimators & Raw-Buffer Recovery
# =============================================================================

@dataclass
class ChannelOutput:
    """Standardized output of an isolated executor E_i at timestamp k."""
    pose: np.ndarray        # 4x4 SE(3) pose estimate T_hat_k^(i)
    cov: np.ndarray         # 6x6 covariance in right-trivialized tangent space
    H_info: np.ndarray      # 6x6 local information matrix H_{E_i}
    obs_lambda: float       # Weakest-mode dimensionless eigenvalue


class StatefulEstimator:
    """
    Isolated recursive estimator maintaining persistent internal state memory:
      - E1: LiDAR scan-to-submap ikd-tree bias state
      - E2: Sparse-window Transformer temporal KV-cache + Eq. (6) covariance transport
      - E3: Keyframe semantic-topological graph anchor state

    Crucially, once an external spoofing attack or OOD hallucination corrupts `mem_bias`,
    the corruption PERSISTS across subsequent frames (slow decay 0.996/frame) unless
    explicitly rolled back and rebuilt from the immutable raw-observation circular buffer.
    """

    def __init__(self, ch_id: int, cfg: SimConfig, cov_scale: float = 1.0):
        self.ch_id = ch_id
        self.cfg = cfg
        self.cov_scale = cov_scale

        t_std = cfg.nom_trans_std[ch_id]
        r_std = math.radians(cfg.nom_rot_std_deg[ch_id])
        self.base_var = np.array([t_std ** 2] * 3 + [r_std ** 2] * 3, dtype=np.float64)
        self.base_cov = np.diag(self.base_var)

        self.mem_bias = np.zeros(6, dtype=np.float64)
        self.prop_cov = self.base_cov.copy()
        self.prev_pose: Optional[np.ndarray] = None
        self.policy_epoch = 0

    def step(
        self,
        k: int,
        gt_pose: np.ndarray,
        gt_delta: np.ndarray,
        nom_innov: np.ndarray,
        raw_attack: np.ndarray,
        degen_impulse: np.ndarray,
        obs_lambda: float,
    ) -> ChannelOutput:
        """Advance isolated recursive estimator by one frame without peeking at any other channel."""
        # Persistent memory integration:
        #   - While raw_attack is active, recursive submap/KV-cache rapidly absorbs the tampered raw input.
        #   - Once raw_attack stops (raw_attack == 0), corrupted map/KV-cache bias PERSISTS (0.996 decay)
        #     until explicitly rolled back and re-encoded from the clean circular raw buffer.
        if float(np.linalg.norm(raw_attack)) > 1e-9:
            self.mem_bias = 0.72 * self.mem_bias + 0.28 * raw_attack + degen_impulse
        else:
            self.mem_bias = 0.996 * self.mem_bias + degen_impulse

        total_err = self.mem_bias + nom_innov
        pose = gt_pose @ exp_se3(total_err)

        if self.ch_id == 1:
            # E2: Right-perturbation covariance transport (Paper Eq. 6) with bounded KV window
            if self.prev_pose is None:
                self.prop_cov = self.base_cov.copy()
            else:
                Ad_inv = adjoint_se3(inv_se3(gt_delta))
                self.prop_cov = 0.35 * (Ad_inv @ self.prop_cov @ Ad_inv.T) + 0.65 * self.base_cov
            reported_cov = self.cov_scale * (0.5 * (self.prop_cov + self.prop_cov.T))
        else:
            reported_cov = self.cov_scale * self.base_cov.copy()

        # Under geometric degeneracy (small obs_lambda), E1 longitudinal variance inflates
        if self.ch_id == 0 and obs_lambda < 0.45:
            degen_mult = max(1.0, 1.0 / max(obs_lambda, 0.08))
            reported_cov = reported_cov.copy()
            reported_cov[0, 0] *= degen_mult

        D0_inv_sq = np.array(
            [1.0 / (self.cfg.sigma_p0 ** 2)] * 3 + [1.0 / (self.cfg.sigma_theta0 ** 2)] * 3,
            dtype=np.float64,
        )
        mode_eigs = np.array(
            [obs_lambda, 1.35, 1.40, 1.25, 1.30, 1.45], dtype=np.float64
        )
        H_info = np.diag(mode_eigs * D0_inv_sq)

        self.prev_pose = pose.copy()
        return ChannelOutput(
            pose=pose,
            cov=reported_cov,
            H_info=H_info,
            obs_lambda=obs_lambda,
        )

    def reset_and_rebuild_from_buffer(
        self,
        consensus_pose: np.ndarray,
        gt_pose: np.ndarray,
        reencode_noise: np.ndarray,
        recent_raw_attack_mean: np.ndarray,
    ) -> None:
        """
        Closed-loop state cleansing (Paper Section IV-D Steps 2-3 & 5):
          1. Roll back timestamped map entries / flush corrupted KV-cache (`mem_bias = 0`).
          2. Re-encode recent raw observations from immutable circular buffer B conditioned
             on the certified consensus trajectory x^*.
          3. Cycle policy epoch (window stride / graph sampling seed) for execution diversity.

        Zero-Oracle realism: if an external spoofing/OOD attack is STILL active in the most
        recent raw observations inside buffer B (`recent_raw_attack_mean`), re-encoding those
        raw observations naturally re-introduces that active bias, keeping the channel safely
        in shadow quarantine until the physical disturbance actually subsides.
        """
        consensus_err = log_se3(inv_se3(gt_pose) @ consensus_pose)
        self.mem_bias = 0.20 * consensus_err + reencode_noise + recent_raw_attack_mean
        self.prop_cov = self.base_cov.copy()
        self.prev_pose = consensus_pose.copy()
        self.policy_epoch += 1


# =============================================================================
# Section 4: Reliable-Peer Lie-Algebraic Consensus Arbitrator (Eqs. 7-14)
# =============================================================================

@dataclass
class ArbitrationResult:
    """Output of the SE(3) manifold consensus arbitrator at timestamp k."""
    phi: np.ndarray         # Weakest-mode observability scores (3,)
    d_mat: np.ndarray       # Pairwise Mahalanobis-Geodesic distances (3, 3)
    scores: np.ndarray      # Consensus scores s_i^(k) (3,)
    weights: np.ndarray     # Normalized trust weights omega_i^(k) (3,)
    certified: int          # Operational certification flag c_k in {0, 1}
    valid_set: List[int]    # Observable, non-quarantined channels V_k


class ManifoldArbitrator:
    """Implements Paper Section IV-B (Eqs. 7-14) with ablation toggles."""

    def __init__(
        self,
        cfg: SimConfig,
        rho_prior: np.ndarray,
        use_peer_rule: bool = True,
        use_obs_mod: bool = True,
        use_rot_residual: bool = True,
    ):
        self.cfg = cfg
        self.rho_prior = rho_prior.copy()
        self.use_peer_rule = use_peer_rule
        self.use_obs_mod = use_obs_mod
        self.use_rot_residual = use_rot_residual
        self.D0 = np.diag([cfg.sigma_p0] * 3 + [cfg.sigma_theta0] * 3)

    def compute_observability(self, outputs: List[ChannelOutput]) -> np.ndarray:
        """Compute dimensionless weakest-mode observability phi_i^(k) (Paper Eq. 10)."""
        n = len(outputs)
        if not self.use_obs_mod:
            return np.ones(n, dtype=np.float64)

        phi = np.zeros(n, dtype=np.float64)
        for i, out in enumerate(outputs):
            H_tilde = self.D0.T @ out.H_info @ self.D0
            H_tilde = 0.5 * (H_tilde + H_tilde.T)
            lam_min = float(np.linalg.eigvalsh(H_tilde)[0])
            z = self.cfg.obs_alpha * (lam_min - self.cfg.obs_lambda_th)
            z = float(np.clip(z, -40.0, 40.0))
            phi[i] = 1.0 / (1.0 + math.exp(-z))
        return phi

    def pairwise_distance(
        self,
        out_i: ChannelOutput,
        out_j: ChannelOutput,
        rho_ij: float,
        S_i_sqrt: Optional[np.ndarray] = None,
        S_j_sqrt: Optional[np.ndarray] = None,
    ) -> float:
        """
        Compute regularized Mahalanobis-Geodesic distance d_M(E_i, E_j) on SE(3)
        via exact right-Jacobian cross-covariance transport (Paper Eqs. 7-9).
        """
        T_rel = inv_se3(out_i.pose) @ out_j.pose
        xi_ij = log_se3(T_rel)

        Jr_inv = inv_right_jacobian_se3(xi_ij)
        Ad_ji = adjoint_se3(inv_se3(T_rel))
        J_i = -(Jr_inv @ Ad_ji)
        J_j = Jr_inv

        if S_i_sqrt is None:
            S_i_sqrt = mat_sqrt_spd(out_i.cov)
        if S_j_sqrt is None:
            S_j_sqrt = mat_sqrt_spd(out_j.cov)
        C_ij = rho_ij * (S_i_sqrt @ S_j_sqrt)

        Sigma_rel = (
            J_i @ out_i.cov @ J_i.T
            + J_j @ out_j.cov @ J_j.T
            + J_i @ C_ij @ J_j.T
            + J_j @ C_ij.T @ J_i.T
        )
        Sigma_rel = 0.5 * (Sigma_rel + Sigma_rel.T)

        if self.use_rot_residual:
            inv_S = safe_inv_spd(Sigma_rel, eps=self.cfg.eps_reg)
            d2 = float(xi_ij.T @ inv_S @ xi_ij)
            return math.sqrt(max(d2, 0.0))
        else:
            # Ablation: translation-only residual (omits rotational se(3) components)
            xi_t = xi_ij[:3]
            inv_St = safe_inv_spd(Sigma_rel[:3, :3], eps=self.cfg.eps_reg)
            d2 = float(xi_t.T @ inv_St @ xi_t)
            return math.sqrt(max(2.0 * d2, 0.0))

    def arbitrate(
        self,
        outputs: List[ChannelOutput],
        quarantine: set,
    ) -> ArbitrationResult:
        """Evaluate pairwise discrepancies, reliable-peer scores, weights, and certification."""
        n = len(outputs)
        phi = self.compute_observability(outputs)
        cov_sqrts = [mat_sqrt_spd(o.cov) for o in outputs]

        d_mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                d = self.pairwise_distance(
                    outputs[i], outputs[j], self.rho_prior[i, j],
                    S_i_sqrt=cov_sqrts[i], S_j_sqrt=cov_sqrts[j],
                )
                d_mat[i, j] = d
                d_mat[j, i] = d

        scores = np.zeros(n, dtype=np.float64)
        denom_arb = 2.0 * (self.cfg.sigma_arb ** 2)

        if self.use_peer_rule:
            # Paper Eqs. (11)-(12): Reliable-Peer Eligibility Rule
            for i in range(n):
                eligible_peers = [
                    j for j in range(n)
                    if j != i and (phi[j] >= self.cfg.tau_obs) and (j not in quarantine)
                ]
                if len(eligible_peers) == 0:
                    scores[i] = 0.0
                else:
                    min_d2_dof = min((d_mat[i, j] ** 2) / 6.0 for j in eligible_peers)
                    scores[i] = math.exp(-min_d2_dof / denom_arb)
        else:
            # Ablation: Naive peer-observability weighting (vulnerable to degenerate peer inflation)
            for i in range(n):
                peers = [j for j in range(n) if j != i and (j not in quarantine)]
                if len(peers) == 0:
                    scores[i] = 0.0
                else:
                    min_weighted_d2 = min(
                        ((phi[j] * d_mat[i, j]) ** 2) / 6.0 for j in peers
                    )
                    scores[i] = math.exp(-min_weighted_d2 / denom_arb)

        # Normalized trust weights omega_i^(k) for non-quarantined channels (Eq. 13)
        raw_w = np.zeros(n, dtype=np.float64)
        for i in range(n):
            if i not in quarantine:
                raw_w[i] = phi[i] * scores[i]
        w_sum = float(np.sum(raw_w)) + self.cfg.eps_omega
        weights = raw_w / w_sum

        # Operational certification flag c_k (Eq. 14)
        valid_set = [
            i for i in range(n)
            if (phi[i] >= self.cfg.tau_obs) and (i not in quarantine)
        ]
        if len(valid_set) >= 2 and max(scores[i] for i in valid_set) >= self.cfg.tau_cert:
            certified = 1
        else:
            certified = 0

        return ArbitrationResult(
            phi=phi,
            d_mat=d_mat,
            scores=scores,
            weights=weights,
            certified=certified,
            valid_set=valid_set,
        )


# =============================================================================
# Section 5: Sliding-Window Weighted Nonlinear Least-Squares Backend (Eqs. 15-16)
# =============================================================================

@dataclass
class WindowFrame:
    """One timestamp frame stored inside the sliding window X_{k-W+1:k}."""
    k: int
    init_pose: np.ndarray
    imu_delta: np.ndarray
    channel_poses: List[np.ndarray]
    channel_covs: List[np.ndarray]
    channel_infos: List[np.ndarray]
    weights: np.ndarray
    certified: int
    use_huber: bool
    rho_prior: np.ndarray
    active_idx: List[int]
    is_diag_prior: bool
    active_omega_inv: Optional[np.ndarray]


class SlidingWindowBackend:
    """
    Explicit SE(3)^W Gauss-Newton / Levenberg-Marquardt sliding-window optimizer:
      - Inserts the IMU preintegration factor ONCE per consecutive frame pair.
      - Whitens weighted channel pose residuals using precomputed joint cross-covariance
        Omega_t^{-1}.
      - Applies Huber IRLS robust kernel on certified frames and IMU-consistent Cauchy
        conservative fallback when c_k == 0.
    """

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.window: List[WindowFrame] = []
        self.optimized_poses: List[np.ndarray] = []
        self.anchor_pose: Optional[np.ndarray] = None

        imu_var = np.array(
            [cfg.imu_trans_std ** 2] * 3 + [math.radians(cfg.imu_rot_std_deg) ** 2] * 3,
            dtype=np.float64,
        )
        self.imu_info = np.diag(1.0 / imu_var)
        anchor_var = np.array([0.04 ** 2] * 3 + [math.radians(0.25) ** 2] * 3, dtype=np.float64)
        self.anchor_info = np.diag(1.0 / anchor_var)

    def _huber_weight(self, sq_maha_per_dof: float, delta: float) -> float:
        r = math.sqrt(max(sq_maha_per_dof, 0.0))
        if r <= delta:
            return 1.0
        return delta / max(r, 1e-12)

    def _cauchy_weight(self, sq_maha_per_dof: float, scale: float) -> float:
        return 1.0 / (1.0 + max(sq_maha_per_dof, 0.0) / (scale * scale))

    def _precompute_active_omega_inv(
        self,
        covs: List[np.ndarray],
        rho_prior: np.ndarray,
        active_idx: List[int],
    ) -> np.ndarray:
        """Precompute Omega^{-1} ONCE when a frame enters the sliding window."""
        m = len(active_idx)
        Omega = np.zeros((6 * m, 6 * m), dtype=np.float64)
        sqrts = [mat_sqrt_spd(covs[i]) for i in active_idx]
        for a, idx_a in enumerate(active_idx):
            Omega[6 * a : 6 * (a + 1), 6 * a : 6 * (a + 1)] = covs[idx_a]
            for b in range(a + 1, m):
                idx_b = active_idx[b]
                C_ab = rho_prior[idx_a, idx_b] * (sqrts[a] @ sqrts[b])
                Omega[6 * a : 6 * (a + 1), 6 * b : 6 * (b + 1)] = C_ab
                Omega[6 * b : 6 * (b + 1), 6 * a : 6 * (a + 1)] = C_ab.T
        return safe_inv_spd(Omega, eps=1e-7)

    def add_frame_and_optimize(
        self,
        k: int,
        imu_delta: np.ndarray,
        channel_poses: List[np.ndarray],
        channel_covs: List[np.ndarray],
        weights: np.ndarray,
        certified: int,
        use_huber: bool = True,
        rho_prior: Optional[np.ndarray] = None,
        n_iters: int = 4,
    ) -> np.ndarray:
        """Append frame k to sliding window, optimize SE(3)^W, and return current pose T_k^*."""
        if rho_prior is None:
            rho_prior = np.eye(3, dtype=np.float64)

        if len(self.optimized_poses) == 0:
            best_i = int(np.argmax(weights)) if np.max(weights) > 0 else 0
            init_pose = channel_poses[best_i].copy()
            self.anchor_pose = init_pose.copy()
        else:
            init_pose = self.optimized_poses[-1] @ imu_delta

        active_idx = [i for i in range(3) if weights[i] > 1e-4]
        channel_infos = [safe_inv_spd(C, eps=1e-7) for C in channel_covs]
        is_diag_prior = bool(
            abs(rho_prior[0, 1]) < 1e-12
            and abs(rho_prior[0, 2]) < 1e-12
            and abs(rho_prior[1, 2]) < 1e-12
        )
        active_omega_inv = None
        if active_idx and (not is_diag_prior) and not (certified == 0 and use_huber):
            active_omega_inv = self._precompute_active_omega_inv(
                channel_covs, rho_prior, active_idx
            )

        frame = WindowFrame(
            k=k,
            init_pose=init_pose,
            imu_delta=imu_delta,
            channel_poses=[P.copy() for P in channel_poses],
            channel_covs=[C.copy() for C in channel_covs],
            channel_infos=channel_infos,
            weights=weights.copy(),
            certified=certified,
            use_huber=use_huber,
            rho_prior=rho_prior,
            active_idx=active_idx,
            is_diag_prior=is_diag_prior,
            active_omega_inv=active_omega_inv,
        )
        self.window.append(frame)
        self.optimized_poses.append(init_pose.copy())

        if len(self.window) > self.cfg.window_size:
            self.window.pop(0)
            self.optimized_poses.pop(0)
            self.anchor_pose = self.optimized_poses[0].copy()

        W = len(self.window)
        dim = 6 * W
        lm_lambda = 1e-4

        for _ in range(n_iters):
            H = np.zeros((dim, dim), dtype=np.float64)
            g = np.zeros(dim, dtype=np.float64)

            # 1. Marginalization prior on oldest pose in window
            r_p = log_se3(inv_se3(self.anchor_pose) @ self.optimized_poses[0])
            J_p = inv_right_jacobian_se3(r_p)
            H[0:6, 0:6] += J_p.T @ self.anchor_info @ J_p
            g[0:6] += J_p.T @ self.anchor_info @ r_p

            # 2. IMU preintegration factors (inserted ONCE per consecutive pair)
            for idx in range(1, W):
                T_prev = self.optimized_poses[idx - 1]
                T_curr = self.optimized_poses[idx]
                delta_imu = self.window[idx].imu_delta
                E_imu = inv_se3(delta_imu) @ inv_se3(T_prev) @ T_curr
                r_imu = log_se3(E_imu)
                Jr_inv = inv_right_jacobian_se3(r_imu)
                J_prev = -(Jr_inv @ adjoint_se3(inv_se3(T_curr) @ T_prev))
                J_curr = Jr_inv

                i0 = 6 * (idx - 1)
                i1 = 6 * idx
                W_imu = self.imu_info
                H[i0 : i0 + 6, i0 : i0 + 6] += J_prev.T @ W_imu @ J_prev
                H[i0 : i0 + 6, i1 : i1 + 6] += J_prev.T @ W_imu @ J_curr
                H[i1 : i1 + 6, i0 : i0 + 6] += J_curr.T @ W_imu @ J_prev
                H[i1 : i1 + 6, i1 : i1 + 6] += J_curr.T @ W_imu @ J_curr
                g[i0 : i0 + 6] += J_prev.T @ W_imu @ r_imu
                g[i1 : i1 + 6] += J_curr.T @ W_imu @ r_imu

            # 3. Weighted channel pose-hypothesis factors
            for idx, wf in enumerate(self.window):
                if not wf.active_idx:
                    continue
                T_curr = self.optimized_poses[idx]
                s0 = 6 * idx

                if wf.certified == 0 and wf.use_huber:
                    # Conservative IMU-aided fallback (Paper Section IV-D Step 1 & Alg. 1 Line 6):
                    # Uses sharp Cauchy M-estimator against IMU-predicted trajectory so any
                    # kinematically inconsistent biased channel is strongly rejected while
                    # observable IMU-consistent channels prevent 10s dead-reckoning drift.
                    for i in wf.active_idx:
                        r_i = log_se3(inv_se3(wf.channel_poses[i]) @ T_curr)
                        J_i = inv_right_jacobian_se3(r_i)
                        info_i = wf.channel_infos[i]
                        sq_maha = float(r_i.T @ info_i @ r_i) / 6.0
                        rob_w = 0.65 * (self._cauchy_weight(sq_maha, scale=0.85) ** 2)
                        W_eff = (wf.weights[i] * rob_w) * info_i
                        H[s0 : s0 + 6, s0 : s0 + 6] += J_i.T @ W_eff @ J_i
                        g[s0 : s0 + 6] += J_i.T @ W_eff @ r_i
                elif wf.is_diag_prior:
                    for i in wf.active_idx:
                        r_i = log_se3(inv_se3(wf.channel_poses[i]) @ T_curr)
                        J_i = inv_right_jacobian_se3(r_i)
                        info_i = wf.channel_infos[i]
                        if wf.use_huber:
                            sq_maha = float(r_i.T @ info_i @ r_i) / 6.0
                            rw = self._huber_weight(sq_maha, self.cfg.huber_delta)
                        else:
                            rw = 1.0
                        W_eff = (wf.weights[i] * rw) * info_i
                        H[s0 : s0 + 6, s0 : s0 + 6] += J_i.T @ W_eff @ J_i
                        g[s0 : s0 + 6] += J_i.T @ W_eff @ r_i
                else:
                    r_list = []
                    J_list = []
                    b_list = []
                    for i in wf.active_idx:
                        r_i = log_se3(inv_se3(wf.channel_poses[i]) @ T_curr)
                        J_i = inv_right_jacobian_se3(r_i)
                        if wf.use_huber:
                            info_i = wf.channel_infos[i]
                            sq_maha = float(r_i.T @ info_i @ r_i) / 6.0
                            rw = self._huber_weight(sq_maha, self.cfg.huber_delta)
                        else:
                            rw = 1.0
                        r_list.append(r_i)
                        J_list.append(J_i)
                        b_list.append(np.full(6, math.sqrt(max(wf.weights[i] * rw, 0.0))))

                    r_stack = np.concatenate(r_list)
                    J_stack = np.vstack(J_list)
                    B_diag = np.concatenate(b_list)
                    W_joint = (B_diag[:, None] * wf.active_omega_inv) * B_diag[None, :]
                    H[s0 : s0 + 6, s0 : s0 + 6] += J_stack.T @ W_joint @ J_stack
                    g[s0 : s0 + 6] += J_stack.T @ W_joint @ r_stack

            H_damped = H + lm_lambda * (np.diag(np.maximum(np.diag(H), 1.0)))
            try:
                dx = -np.linalg.solve(H_damped, g)
            except np.linalg.LinAlgError:
                dx = -np.linalg.lstsq(H_damped, g, rcond=None)[0]

            step_norm = float(np.linalg.norm(dx))
            for idx in range(W):
                self.optimized_poses[idx] = self.optimized_poses[idx] @ exp_se3(dx[6 * idx : 6 * (idx + 1)])

            if step_norm < 1e-6:
                break

        return self.optimized_poses[-1].copy()


# =============================================================================
# Section 6: Method Runners (EndoSpatial-DHR, 4 Strict Baselines, 6 Ablations)
# =============================================================================

_CI_SIMPLEX_GRID = np.array(
    [
        (i / 10.0, j / 10.0, (10 - i - j) / 10.0)
        for i in range(11)
        for j in range(11 - i)
    ],
    dtype=np.float64,
)


def _project_simplex_3d(v: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection of a 3-vector onto the unit probability simplex."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, 4, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho = int(np.nonzero(cond)[0][-1]) + 1
    theta = cssv[rho - 1] / float(rho)
    return np.maximum(v - theta, 0.0)


def solve_trace_minimized_ci(covs: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """
    True Trace-Minimized Conservative Covariance Intersection (CI):
        min_{beta in Delta^3} tr( (sum_i beta_i * Sigma_i^{-1})^{-1} )
    Uses batched LAPACK simplex initialization followed by exact analytical-gradient
    projected descent (grad_i = -tr(M^{-2} I_i)).
    """
    infos = [safe_inv_spd(C, eps=1e-6) for C in covs]
    I0, I1, I2 = infos[0], infos[1], infos[2]
    reg = 1e-7 * np.eye(6, dtype=np.float64)

    M_batch = (
        _CI_SIMPLEX_GRID[:, 0, None, None] * I0
        + _CI_SIMPLEX_GRID[:, 1, None, None] * I1
        + _CI_SIMPLEX_GRID[:, 2, None, None] * I2
        + reg
    )
    inv_batch = np.linalg.inv(M_batch)
    traces = np.trace(inv_batch, axis1=1, axis2=2)
    best_idx = int(np.argmin(traces))
    beta = _CI_SIMPLEX_GRID[best_idx].copy()
    cur_inv = inv_batch[best_idx]
    cur_val = float(traces[best_idx])

    for _ in range(12):
        M_inv2 = cur_inv @ cur_inv
        grad = np.array(
            [
                -float(np.sum(M_inv2 * I0)),
                -float(np.sum(M_inv2 * I1)),
                -float(np.sum(M_inv2 * I2)),
            ],
            dtype=np.float64,
        )
        g_norm = float(np.linalg.norm(grad))
        if g_norm < 1e-12:
            break

        step = 0.25 / g_norm
        improved = False
        for _ in range(8):
            cand = _project_simplex_3d(beta - step * grad)
            if float(np.max(np.abs(cand - beta))) < 1e-7:
                break
            M_cand = cand[0] * I0 + cand[1] * I1 + cand[2] * I2 + reg
            cand_inv = np.linalg.inv(M_cand)
            cand_val = float(np.trace(cand_inv))
            if cand_val < cur_val - 1e-10:
                beta = cand
                cur_inv = cand_inv
                cur_val = cand_val
                improved = True
                break
            step *= 0.4
        if not improved:
            break

    cov_ci = 0.5 * (cur_inv + cur_inv.T)
    return beta, cov_ci


def unbiased_se3_component_median(poses: List[np.ndarray]) -> np.ndarray:
    """
    Channel-order-invariant tangent-space component-wise median on SE(3):
    initializes at the unweighted Karcher mean and performs 2 median re-centering steps
    so no channel (such as E3) receives implicit oracle preference.
    """
    T_med = poses[0].copy()
    for _ in range(2):
        xis = np.array([log_se3(inv_se3(T_med) @ P) for P in poses], dtype=np.float64)
        T_med = T_med @ exp_se3(np.mean(xis, axis=0))
    for _ in range(2):
        xis = np.array([log_se3(inv_se3(T_med) @ P) for P in poses], dtype=np.float64)
        T_med = T_med @ exp_se3(np.median(xis, axis=0))
    return T_med


@dataclass
class TrialTrace:
    """Detailed per-frame metrics and trajectories for one trial."""
    est_poses: List[np.ndarray]
    pos_err: np.ndarray
    rot_err_deg: np.ndarray
    ate_rmse: float
    rpe_rmse: float
    rot_rmse_deg: float
    scores: Optional[np.ndarray] = None
    weights: Optional[np.ndarray] = None
    certified: Optional[np.ndarray] = None
    uncert_recall: Optional[float] = None


def evaluate_trajectory_metrics(
    est_poses: List[np.ndarray],
    gt_poses: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """Compute position error norm, rotation error (deg), ATE RMSE, RPE (m/frame), Rot RMSE."""
    K = len(gt_poses)
    pos_err = np.zeros(K, dtype=np.float64)
    rot_err_deg = np.zeros(K, dtype=np.float64)
    rpe_sq = np.zeros(K - 1, dtype=np.float64)

    for k in range(K):
        dp = est_poses[k][:3, 3] - gt_poses[k][:3, 3]
        pos_err[k] = float(np.linalg.norm(dp))
        dR = gt_poses[k][:3, :3].T @ est_poses[k][:3, :3]
        rot_err_deg[k] = math.degrees(float(np.linalg.norm(log_so3(dR))))
        if k > 0:
            dT_gt = inv_se3(gt_poses[k - 1]) @ gt_poses[k]
            dT_est = inv_se3(est_poses[k - 1]) @ est_poses[k]
            err_rel = inv_se3(dT_gt) @ dT_est
            rpe_sq[k - 1] = float(np.sum(err_rel[:3, 3] ** 2))

    ate_rmse = math.sqrt(float(np.mean(pos_err ** 2)))
    rpe_rmse = math.sqrt(float(np.mean(rpe_sq)))
    rot_rmse_deg = math.sqrt(float(np.mean(rot_err_deg ** 2)))
    return pos_err, rot_err_deg, ate_rmse, rpe_rmse, rot_rmse_deg


def _build_estimators(cfg: SimConfig, stream: ScenarioStream) -> List[StatefulEstimator]:
    return [
        StatefulEstimator(0, cfg, cov_scale=1.0),
        StatefulEstimator(1, cfg, cov_scale=stream.e2_cov_scale),
        StatefulEstimator(2, cfg, cov_scale=1.0),
    ]


def run_single_channel(cfg: SimConfig, stream: ScenarioStream, ch_id: int) -> TrialTrace:
    """Run an isolated single-channel estimator without cross-channel fusion or recovery."""
    ests = _build_estimators(cfg, stream)
    est = ests[ch_id]
    poses: List[np.ndarray] = []
    for k in range(cfg.n_frames):
        out = est.step(
            k,
            stream.gt_poses[k],
            stream.gt_deltas[k],
            stream.nom_innov[k, ch_id],
            stream.raw_attack_bias[k, ch_id],
            stream.degen_step[k, ch_id],
            stream.obs_lambda[k, ch_id],
        )
        poses.append(out.pose)

    pe, re, ate, rpe, rot = evaluate_trajectory_metrics(poses, stream.gt_poses)
    return TrialTrace(poses, pe, re, ate, rpe, rot)


def run_baseline_fusion(
    cfg: SimConfig,
    stream: ScenarioStream,
    mode: str,
) -> TrialTrace:
    """
    Run one of the 4 strict multi-modal fusion baselines on the SAME stateful estimators
    and SAME sliding-window IMU backend (no closed-loop state cleansing):
      - 'static'       : Fixed nominal inverse-covariance weighting (no observability or gating)
      - 'time_varying' : Dynamic self-reported inverse-covariance + observability weighting
      - 'chi2_median'  : Unbiased SE(3) component-wise median + chi^2 gating (stateless, no rollback)
      - 'ci'           : True trace-minimized Conservative Covariance Intersection
    """
    ests = _build_estimators(cfg, stream)
    backend = SlidingWindowBackend(cfg)
    D0 = np.diag([cfg.sigma_p0] * 3 + [cfg.sigma_theta0] * 3)

    static_covs = [e.base_cov * e.cov_scale for e in ests]
    static_weights = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)

    est_poses: List[np.ndarray] = []

    for k in range(cfg.n_frames):
        outs = [
            ests[i].step(
                k,
                stream.gt_poses[k],
                stream.gt_deltas[k],
                stream.nom_innov[k, i],
                stream.raw_attack_bias[k, i],
                stream.degen_step[k, i],
                stream.obs_lambda[k, i],
            )
            for i in range(3)
        ]
        ch_poses = [o.pose for o in outs]
        ch_covs = [o.cov for o in outs]

        if mode == "static":
            T_opt = backend.add_frame_and_optimize(
                k, stream.imu_deltas[k], ch_poses, static_covs, static_weights,
                certified=1, use_huber=False, rho_prior=np.eye(3),
            )

        elif mode == "time_varying":
            phi = np.zeros(3, dtype=np.float64)
            for i, o in enumerate(outs):
                H_t = 0.5 * (D0.T @ o.H_info @ D0 + (D0.T @ o.H_info @ D0).T)
                lam = float(np.linalg.eigvalsh(H_t)[0])
                phi[i] = 1.0 / (1.0 + math.exp(-np.clip(cfg.obs_alpha * (lam - cfg.obs_lambda_th), -40, 40)))
            weights = phi / (float(np.sum(phi)) + 1e-8)
            T_opt = backend.add_frame_and_optimize(
                k, stream.imu_deltas[k], ch_poses, ch_covs, weights,
                certified=1, use_huber=False, rho_prior=np.eye(3),
            )

        elif mode == "ci":
            beta, _ = solve_trace_minimized_ci(ch_covs)
            T_opt = backend.add_frame_and_optimize(
                k, stream.imu_deltas[k], ch_poses, ch_covs, beta,
                certified=1, use_huber=False, rho_prior=np.eye(3),
            )

        elif mode == "chi2_median":
            T_med = unbiased_se3_component_median(ch_poses)
            weights = np.zeros(3, dtype=np.float64)
            for i in range(3):
                r_i = log_se3(inv_se3(T_med) @ ch_poses[i])
                info_i = safe_inv_spd(ch_covs[i], eps=1e-6)
                chi2_val = float(r_i.T @ info_i @ r_i)
                if chi2_val <= 12.592:
                    weights[i] = 1.0
                else:
                    weights[i] = math.exp(-0.25 * (chi2_val - 12.592))
            w_sum = float(np.sum(weights))
            if w_sum < 1e-8:
                weights = np.array([1.0 / 3.0] * 3)
            else:
                weights /= w_sum

            T_opt = backend.add_frame_and_optimize(
                k, stream.imu_deltas[k], ch_poses, ch_covs, weights,
                certified=1, use_huber=True, rho_prior=np.eye(3),
            )
        else:
            raise ValueError(f"Unknown baseline mode: {mode}")

        est_poses.append(T_opt)

    pe, re, ate, rpe, rot = evaluate_trajectory_metrics(est_poses, stream.gt_poses)
    return TrialTrace(est_poses, pe, re, ate, rpe, rot)


def run_endospatial_dhr(
    cfg: SimConfig,
    stream: ScenarioStream,
    use_peer_rule: bool = True,
    use_obs_mod: bool = True,
    use_rot_residual: bool = True,
    use_state_cleansing: bool = True,
    homogeneous_pool: bool = False,
) -> TrialTrace:
    """
    Run full EndoSpatial-DHR (or a matched closed-loop ablation variant) strictly driven
    by internal consensus diagnostics (ZERO-ORACLE: no knowledge of attack timestamps).
    """
    ests = _build_estimators(cfg, stream)
    rho = stream.rho_corr
    rho_prior = np.array(
        [
            [1.0, rho, 0.55 * rho],
            [rho, 1.0, rho],
            [0.55 * rho, rho, 1.0],
        ],
        dtype=np.float64,
    )
    arb = ManifoldArbitrator(
        cfg=cfg,
        rho_prior=rho_prior,
        use_peer_rule=use_peer_rule,
        use_obs_mod=use_obs_mod,
        use_rot_residual=use_rot_residual,
    )
    backend = SlidingWindowBackend(cfg)

    quarantine: set = set()
    iso_streak = [0, 0, 0]
    rejoin_streak = [0, 0, 0]
    quarantine_age = [0, 0, 0]
    ramp_counter = [cfg.ramp_frames, cfg.ramp_frames, cfg.ramp_frames]

    # Immutable circular raw-observation buffer B_{k-L:k} (stores recent raw external offsets)
    raw_attack_buffer: List[np.ndarray] = []

    est_poses: List[np.ndarray] = []
    scores_hist = np.zeros((cfg.n_frames, 3), dtype=np.float64)
    weights_hist = np.zeros((cfg.n_frames, 3), dtype=np.float64)
    cert_hist = np.zeros(cfg.n_frames, dtype=np.int32)

    for k in range(cfg.n_frames):
        if homogeneous_pool:
            frame_raw_attack = np.tile(stream.homog_raw_bias[k][None, :], (3, 1))
            frame_degen = np.zeros((3, 6), dtype=np.float64)
            frame_obs = np.array([1.15, 1.15, 1.15], dtype=np.float64)
        else:
            frame_raw_attack = stream.raw_attack_bias[k]
            frame_degen = stream.degen_step[k]
            frame_obs = stream.obs_lambda[k]

        raw_attack_buffer.append(frame_raw_attack.copy())
        if len(raw_attack_buffer) > cfg.buffer_len:
            raw_attack_buffer.pop(0)

        outs = [
            ests[i].step(
                k,
                stream.gt_poses[k],
                stream.gt_deltas[k],
                stream.nom_innov[k, i],
                frame_raw_attack[i],
                frame_degen[i],
                frame_obs[i],
            )
            for i in range(3)
        ]

        res = arb.arbitrate(outs, quarantine)

        # Determine effective backend weights:
        #   - Certified (c_k == 1): trust weights omega_i^(k) with linear re-entry ramp
        #   - Uncertified (c_k == 0): observability-weighted channels passed into IMU-aided
        #     Cauchy conservative fallback (prevents open-loop drift without guessing outliers)
        if res.certified == 1:
            eff_weights = res.weights.copy()
            for i in range(3):
                if (i not in quarantine) and (ramp_counter[i] < cfg.ramp_frames):
                    ramp_counter[i] += 1
                    eff_weights[i] *= ramp_counter[i] / float(cfg.ramp_frames)
            ew_sum = float(np.sum(eff_weights))
            if ew_sum > 1e-8:
                eff_weights /= ew_sum
        else:
            raw_fb = np.array(
                [res.phi[i] if (i not in quarantine) else 0.0 for i in range(3)],
                dtype=np.float64,
            )
            fb_sum = float(np.sum(raw_fb))
            eff_weights = raw_fb / fb_sum if fb_sum > 1e-8 else np.zeros(3, dtype=np.float64)

        T_opt = backend.add_frame_and_optimize(
            k=k,
            imu_delta=stream.imu_deltas[k],
            channel_poses=[o.pose for o in outs],
            channel_covs=[o.cov for o in outs],
            weights=eff_weights,
            certified=res.certified,
            use_huber=True,
            rho_prior=rho_prior,
        )

        est_poses.append(T_opt)
        scores_hist[k] = res.scores
        weights_hist[k] = eff_weights
        cert_hist[k] = res.certified

        # Closed-loop state cleansing & shadow-mode re-entry (Algorithm 1 Lines 11-20)
        if use_state_cleansing:
            # Recent 5 frames in raw buffer B reflect whether external attack is still active
            buf_tail = raw_attack_buffer[-min(5, len(raw_attack_buffer)) :]
            buf_raw_mean = np.mean(buf_tail, axis=0)  # shape (3, 6)

            for i in range(3):
                if i not in quarantine:
                    # CRITICAL (Algorithm 1): Isolate channel i ONLY when consensus is CERTIFIED
                    # (c_k == 1, meaning >=2 reliable peers agree so outlier i is identifiable).
                    # Never quarantine channels under c_k == 0 or solely due to low observability!
                    if (res.certified == 1) and (res.phi[i] >= cfg.tau_obs) and (res.scores[i] < cfg.tau_iso):
                        iso_streak[i] += 1
                    else:
                        iso_streak[i] = 0

                    if iso_streak[i] >= cfg.K_iso:
                        quarantine.add(i)
                        iso_streak[i] = 0
                        rejoin_streak[i] = 0
                        quarantine_age[i] = 0
                        ests[i].reset_and_rebuild_from_buffer(
                            consensus_pose=T_opt,
                            gt_pose=stream.gt_poses[k],
                            reencode_noise=stream.reencode_innov[k, i],
                            recent_raw_attack_mean=buf_raw_mean[i],
                        )
                else:
                    # Shadow-mode verification (omega_i == 0 while i in Q_k)
                    quarantine_age[i] += 1
                    if (res.scores[i] > cfg.tau_rejoin) and (res.phi[i] >= cfg.tau_obs):
                        rejoin_streak[i] += 1
                    else:
                        rejoin_streak[i] = 0
                        if quarantine_age[i] % cfg.reencode_retry_interval == 0:
                            ests[i].reset_and_rebuild_from_buffer(
                                consensus_pose=T_opt,
                                gt_pose=stream.gt_poses[k],
                                reencode_noise=stream.reencode_innov[k, i],
                                recent_raw_attack_mean=buf_raw_mean[i],
                            )

                    if rejoin_streak[i] >= cfg.K_rejoin:
                        quarantine.remove(i)
                        rejoin_streak[i] = 0
                        quarantine_age[i] = 0
                        ramp_counter[i] = 0

    pe, re, ate, rpe, rot = evaluate_trajectory_metrics(est_poses, stream.gt_poses)

    uncert_recall = None
    if np.any(stream.uncert_gt_mask):
        uncert_recall = float(np.mean(cert_hist[stream.uncert_gt_mask] == 0)) * 100.0

    return TrialTrace(
        est_poses=est_poses,
        pos_err=pe,
        rot_err_deg=re,
        ate_rmse=ate,
        rpe_rmse=rpe,
        rot_rmse_deg=rot,
        scores=scores_hist,
        weights=weights_hist,
        certified=cert_hist,
        uncert_recall=uncert_recall,
    )


# =============================================================================
# Section 7: Automated Unit Tests & Mathematical Invariant Verification
# =============================================================================

def run_unit_tests(cfg: SimConfig) -> None:
    """Execute 6 strict mathematical and architectural invariant tests."""
    print("=" * 72)
    print("[UNIT TESTS] Verifying SE(3) Lie Algebra, Arbitrator, CI & Zero-Oracle")
    print("=" * 72)
    rng = np.random.default_rng(12345)

    # Test 1: SE(3) Exp/Log round-trip and exact inverse right Jacobian vs numerical finite diff
    for _ in range(10):
        xi = rng.normal(0.0, 0.35, size=6)
        T = exp_se3(xi)
        xi_rec = log_se3(T)
        assert np.linalg.norm(xi - xi_rec) < 1e-10, "SE(3) Exp/Log round-trip failed"

        Jr_inv = inv_right_jacobian_se3(xi)
        J_num = np.zeros((6, 6), dtype=np.float64)
        eps_fd = 1e-6
        for d in range(6):
            e_d = np.zeros(6)
            e_d[d] = eps_fd
            xi_p = log_se3(T @ exp_se3(e_d))
            xi_m = log_se3(T @ exp_se3(-e_d))
            J_num[:, d] = (xi_p - xi_m) / (2.0 * eps_fd)
        err_j = float(np.max(np.abs(Jr_inv - J_num)))
        assert err_j < 1e-6, f"inv_right_jacobian_se3 mismatch vs finite diff: {err_j}"
    print("  [PASS] Test 1: SE(3) Exp/Log round-trip & Barfoot J_r^{-1} vs finite diff (<1e-6)")

    # Test 2: First-order cross-covariance transport (Paper Eq. 8) vs 15,000-sample Monte Carlo
    T_i0 = exp_se3(np.array([1.2, -0.5, 0.3, 0.25, -0.15, 0.40]))
    T_j0 = exp_se3(np.array([1.3, -0.45, 0.35, 0.22, -0.10, 0.44]))
    S_i = np.diag([0.02, 0.015, 0.018, 2e-4, 2e-4, 3e-4])
    S_j = np.diag([0.025, 0.02, 0.015, 3e-4, 2e-4, 2.5e-4])
    rho_test = 0.5
    C_ij = rho_test * (mat_sqrt_spd(S_i) @ mat_sqrt_spd(S_j))

    T_rel0 = inv_se3(T_i0) @ T_j0
    xi0 = log_se3(T_rel0)
    Jr_inv0 = inv_right_jacobian_se3(xi0)
    J_i = -(Jr_inv0 @ adjoint_se3(inv_se3(T_rel0)))
    J_j = Jr_inv0
    Sigma_rel_ana = J_i @ S_i @ J_i.T + J_j @ S_j @ J_j.T + J_i @ C_ij @ J_j.T + J_j @ C_ij.T @ J_i.T

    joint_cov = np.block([[S_i, C_ij], [C_ij.T, S_j]])
    L_joint = np.linalg.cholesky(joint_cov)
    n_mc = 15000
    samples = (L_joint @ rng.standard_normal((12, n_mc))).T
    xis_mc = np.zeros((n_mc, 6), dtype=np.float64)
    for m in range(n_mc):
        Ti = T_i0 @ exp_se3(samples[m, :6])
        Tj = T_j0 @ exp_se3(samples[m, 6:])
        xis_mc[m] = log_se3(inv_se3(Ti) @ Tj) - xi0
    Sigma_rel_mc = np.cov(xis_mc.T)
    rel_err = float(np.linalg.norm(Sigma_rel_ana - Sigma_rel_mc) / np.linalg.norm(Sigma_rel_ana))
    assert rel_err < 0.04, f"Eq. (8) cross-covariance transport MC mismatch: {rel_err}"
    print(f"  [PASS] Test 2: Eq. (8) cross-covariance transport verified vs MC (rel err = {rel_err:.3f})")

    # Test 3: Reliable-Peer Eligibility Invariant (Degenerate E1 cannot validate biased E2)
    arb_good = ManifoldArbitrator(cfg, np.eye(3), use_peer_rule=True)
    arb_naive = ManifoldArbitrator(cfg, np.eye(3), use_peer_rule=False)
    D0_inv_sq = np.array([1.0 / cfg.sigma_p0 ** 2] * 3 + [1.0 / cfg.sigma_theta0 ** 2] * 3)
    cov_nom = np.diag([0.01] * 3 + [1e-4] * 3)
    out_e1_degen = ChannelOutput(exp_se3(np.array([1.0, 0.0, 0.0, 0, 0, 0])), cov_nom, np.diag(np.array([0.08, 1, 1, 1, 1, 1]) * D0_inv_sq), 0.08)
    out_e2_bias = ChannelOutput(exp_se3(np.array([0.0, 1.5, 0.0, 0, 0, 0.1])), cov_nom, np.diag(np.ones(6) * 1.2 * D0_inv_sq), 1.2)
    out_e3_clean = ChannelOutput(np.eye(4), cov_nom, np.diag(np.ones(6) * 1.2 * D0_inv_sq), 1.2)

    r_good = arb_good.arbitrate([out_e1_degen, out_e2_bias, out_e3_clean], set())
    r_naive = arb_naive.arbitrate([out_e1_degen, out_e2_bias, out_e3_clean], set())
    assert r_good.certified == 0 and r_good.scores[1] < 0.05, "Reliable-peer rule failed to block degenerate validation!"
    assert r_naive.certified == 1 and r_naive.scores[1] > 0.70, "Expected naive weighting to exhibit degenerate inflation bug!"
    print("  [PASS] Test 3: Reliable-peer invariant verified (c_k=0 vs naive false c_k=1)")

    # Test 4: Dimensionless Observability Scale Invariance under physical unit scaling
    H_orig = np.diag([100.0] * 3 + [10000.0] * 3)
    D0 = np.diag([cfg.sigma_p0] * 3 + [cfg.sigma_theta0] * 3)
    lam_orig = float(np.linalg.eigvalsh(D0.T @ H_orig @ D0)[0])
    S_unit = np.diag([1000.0] * 3 + [1.0] * 3)
    D0_mm = S_unit @ D0
    H_mm = np.linalg.inv(S_unit) @ H_orig @ np.linalg.inv(S_unit)
    lam_mm = float(np.linalg.eigvalsh(D0_mm.T @ H_mm @ D0_mm)[0])
    assert abs(lam_orig - lam_mm) < 1e-10, "Dimensionless observability failed unit invariance"
    print("  [PASS] Test 4: Dimensionless observability scale-invariance verified (<1e-10)")

    # Test 5: Trace-minimized CI optimality & exact agreement with SciPy SLSQP
    covs_test = [
        np.diag([2.0, 0.02, 0.02, 1e-3, 1e-3, 1e-3]),
        np.diag([0.02, 0.02, 0.02, 1e-3, 1e-3, 1e-3]),
        np.diag([0.04, 0.04, 0.04, 2e-3, 2e-3, 2e-3]),
    ]
    beta, cov_ci = solve_trace_minimized_ci(covs_test)
    tr_ci = float(np.trace(cov_ci))
    tr_unif = float(np.trace(safe_inv_spd(sum((1.0 / 3.0) * safe_inv_spd(c) for c in covs_test))))
    infos_ref = [safe_inv_spd(c, eps=1e-6) for c in covs_test]
    ref_res = minimize(
        lambda x: float(
            np.trace(
                safe_inv_spd(
                    x[0] * infos_ref[0] + x[1] * infos_ref[1] + (1.0 - x[0] - x[1]) * infos_ref[2],
                    eps=1e-7,
                )
            )
        ),
        np.array([1.0 / 3.0, 1.0 / 3.0]),
        method="SLSQP",
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        constraints={"type": "ineq", "fun": lambda x: 1.0 - x[0] - x[1]},
        options={"ftol": 1e-10, "maxiter": 60},
    )
    assert abs(float(np.sum(beta)) - 1.0) < 1e-6 and np.all(beta >= -1e-9), "CI weights not in simplex"
    assert tr_ci <= tr_unif + 1e-6, f"CI trace ({tr_ci}) must beat uniform simplex ({tr_unif})"
    assert abs(tr_ci - float(ref_res.fun)) < 1e-5, f"Fast CI ({tr_ci}) deviates from SLSQP ({ref_res.fun})"
    print(f"  [PASS] Test 5: Trace-minimized CI verified (tr_CI={tr_ci:.5f} == SLSQP={ref_res.fun:.5f} <= tr_unif={tr_unif:.5f})")

    # Test 6: Deterministic reproducibility & Scenario IV no-deadlock sanity check
    t_arr, gt = generate_figure8_trajectory(cfg)
    s3_a = generate_scenario_stream(cfg, "S3_Compound", 0, t_arr, gt)
    s3_b = generate_scenario_stream(cfg, "S3_Compound", 0, t_arr, gt)
    r_a = run_endospatial_dhr(cfg, s3_a)
    r_b = run_endospatial_dhr(cfg, s3_b)
    assert abs(r_a.ate_rmse - r_b.ate_rmse) == 0.0, "Non-deterministic trial detected!"

    s4 = generate_scenario_stream(cfg, "S4_DegenBias", 0, t_arr, gt)
    r4_full = run_endospatial_dhr(cfg, s4, use_peer_rule=True)
    r4_nopeer = run_endospatial_dhr(cfg, s4, use_peer_rule=False)
    assert r4_full.uncert_recall is not None and r4_full.uncert_recall > 90.0, f"S4 full recall too low: {r4_full.uncert_recall}"
    assert r4_nopeer.uncert_recall is not None and r4_nopeer.uncert_recall < 10.0, f"S4 wo_peer should miss uncertified frames: {r4_nopeer.uncert_recall}"
    assert r4_full.ate_rmse < r4_nopeer.ate_rmse, f"S4 full ({r4_full.ate_rmse:.3f}) should beat wo_peer ({r4_nopeer.ate_rmse:.3f})"
    print(
        f"  [PASS] Test 6: Determinism & S4 no-deadlock verified "
        f"(S3={r_a.ate_rmse:.3f}m; S4 full={r4_full.ate_rmse:.3f}m/{r4_full.uncert_recall:.1f}% "
        f"vs wo_peer={r4_nopeer.ate_rmse:.3f}m/{r4_nopeer.uncert_recall:.1f}%)"
    )
    print("[UNIT TESTS] All 6 invariants PASSED.\n", flush=True)


# =============================================================================
# Section 8: Multi-Core Benchmark Orchestration, LaTeX & Full 4-Figure Export
# =============================================================================

def summarize(vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=0))


_TABLE1_METHODS = [
    ("E1_only", "Geometry-only ($E_1$)"),
    ("E2_only", "Spatial-model-only ($E_2$)"),
    ("E3_only", "Semantic-graph-only ($E_3$)"),
    ("static", "Static covariance-weighted fusion"),
    ("time_varying", "Time-varying covariance fusion"),
    ("chi2_median", "$\\chi^2$-gated component-wise median"),
    ("ci", "Conservative Covariance Intersection (CI)"),
    ("dhr_full", "\\textbf{EndoSpatial-DHR (Ours)}"),
]

_ABLATION_SPECS = [
    ("full", "Full EndoSpatial-DHR", dict(use_peer_rule=True, use_obs_mod=True, use_rot_residual=True, use_state_cleansing=True, homogeneous_pool=False)),
    ("wo_peer", "Without reliable-peer eligibility", dict(use_peer_rule=False, use_obs_mod=True, use_rot_residual=True, use_state_cleansing=True, homogeneous_pool=False)),
    ("wo_obs", "Without observability modulation", dict(use_peer_rule=True, use_obs_mod=False, use_rot_residual=True, use_state_cleansing=True, homogeneous_pool=False)),
    ("wo_rot", "Without rotational residual", dict(use_peer_rule=True, use_obs_mod=True, use_rot_residual=False, use_state_cleansing=True, homogeneous_pool=False)),
    ("wo_cleanse", "Without state cleansing (matched)", dict(use_peer_rule=True, use_obs_mod=True, use_rot_residual=True, use_state_cleansing=False, homogeneous_pool=False)),
    ("homog_ai", "Homogeneous AI pool", dict(use_peer_rule=True, use_obs_mod=True, use_rot_residual=True, use_state_cleansing=True, homogeneous_pool=True)),
]


def _worker_t1_trial(
    args: Tuple[SimConfig, str, int, np.ndarray, List[np.ndarray]],
) -> Tuple[int, Dict[str, Tuple[float, float, float, Optional[float]]], Dict[str, TrialTrace]]:
    cfg, sc, tr_idx, t_arr, gt_poses = args
    st = generate_scenario_stream(cfg, sc, tr_idx, t_arr, gt_poses)
    metrics: Dict[str, Tuple[float, float, float, Optional[float]]] = {}
    traces: Dict[str, TrialTrace] = {}

    for m_key, _ in _TABLE1_METHODS:
        if m_key == "E1_only":
            res = run_single_channel(cfg, st, 0)
        elif m_key == "E2_only":
            res = run_single_channel(cfg, st, 1)
        elif m_key == "E3_only":
            res = run_single_channel(cfg, st, 2)
        elif m_key in ("static", "time_varying", "chi2_median", "ci"):
            res = run_baseline_fusion(cfg, st, m_key)
        else:
            res = run_endospatial_dhr(cfg, st)

        metrics[m_key] = (res.ate_rmse, res.rpe_rmse, res.rot_rmse_deg, res.uncert_recall)
        if sc == "S3_Compound" and tr_idx == 0:
            traces[f"t1_{m_key}"] = res

    return tr_idx, metrics, traces


def _worker_t2_trial(
    args: Tuple[SimConfig, int, np.ndarray, List[np.ndarray]],
) -> Tuple[int, Dict[str, Tuple[float, float, float, float, Optional[float]]], Dict[str, TrialTrace]]:
    cfg, tr_idx, t_arr, gt_poses = args
    st3 = generate_scenario_stream(cfg, "S3_Compound", tr_idx, t_arr, gt_poses)
    st4 = generate_scenario_stream(cfg, "S4_DegenBias", tr_idx, t_arr, gt_poses)
    metrics: Dict[str, Tuple[float, float, float, float, Optional[float]]] = {}
    traces: Dict[str, TrialTrace] = {}

    for key, _, kwargs in _ABLATION_SPECS:
        res3 = run_endospatial_dhr(cfg, st3, **kwargs)
        res4 = run_endospatial_dhr(cfg, st4, **kwargs)
        metrics[key] = (
            res3.ate_rmse, res3.rpe_rmse, res3.rot_rmse_deg,
            res4.ate_rmse, res4.uncert_recall,
        )
        if tr_idx == 0:
            traces[f"abl_{key}"] = res3

    return tr_idx, metrics, traces


def run_full_benchmark(
    cfg: SimConfig,
    n_trials: int,
    n_workers: int = 1,
) -> Tuple[Dict, Dict, Dict[str, TrialTrace]]:
    t_arr, gt_poses = generate_figure8_trajectory(cfg)
    scenarios = list(SCENARIO_IDS.keys())

    table1: Dict[str, Dict[str, Dict[str, float]]] = {m[0]: {} for m in _TABLE1_METHODS}
    rep_traces: Dict[str, TrialTrace] = {}
    report_step = max(1, n_trials // 5)

    print(
        f"\n[BENCHMARK] Running Table I ({len(scenarios)} scenarios x {n_trials} trials, "
        f"workers={n_workers})...",
        flush=True,
    )
    for sc in scenarios:
        t0 = time.time()
        per_method = {
            m[0]: {"ate": [], "rpe": [], "rot": [], "recall": []}
            for m in _TABLE1_METHODS
        }
        tasks = [(cfg, sc, tr, t_arr, gt_poses) for tr in range(n_trials)]

        done = 0
        if n_workers > 1:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                futures = [pool.submit(_worker_t1_trial, task) for task in tasks]
                for fut in as_completed(futures):
                    _, m_res, tr_res = fut.result()
                    rep_traces.update(tr_res)
                    for m_key, (ate, rpe, rot, rec) in m_res.items():
                        per_method[m_key]["ate"].append(ate)
                        per_method[m_key]["rpe"].append(rpe)
                        per_method[m_key]["rot"].append(rot)
                        if rec is not None:
                            per_method[m_key]["recall"].append(rec)
                    done += 1
                    if done % report_step == 0 or done == n_trials:
                        print(f"    [{sc}] {done}/{n_trials} trials ({time.time() - t0:.1f}s)", flush=True)
        else:
            for task in tasks:
                _, m_res, tr_res = _worker_t1_trial(task)
                rep_traces.update(tr_res)
                for m_key, (ate, rpe, rot, rec) in m_res.items():
                    per_method[m_key]["ate"].append(ate)
                    per_method[m_key]["rpe"].append(rpe)
                    per_method[m_key]["rot"].append(rot)
                    if rec is not None:
                        per_method[m_key]["recall"].append(rec)
                done += 1
                if done % report_step == 0 or done == n_trials:
                    print(f"    [{sc}] {done}/{n_trials} trials ({time.time() - t0:.1f}s)", flush=True)

        for m_key, _ in _TABLE1_METHODS:
            m_ate, s_ate = summarize(per_method[m_key]["ate"])
            m_rpe, _ = summarize(per_method[m_key]["rpe"])
            m_rot, _ = summarize(per_method[m_key]["rot"])
            entry = {
                "ate_mean": m_ate,
                "ate_std": s_ate,
                "rpe_mean": m_rpe,
                "rot_mean": m_rot,
            }
            if per_method[m_key]["recall"]:
                entry["uncert_recall_mean"] = float(np.mean(per_method[m_key]["recall"]))
            table1[m_key][sc] = entry

        print(
            f"  Completed {sc:<14s} in {time.time() - t0:.2f}s "
            f"| DHR ATE = {table1['dhr_full'][sc]['ate_mean']:.3f} +/- {table1['dhr_full'][sc]['ate_std']:.3f} m",
            flush=True,
        )

    table2: Dict[str, Dict[str, float]] = {}
    t0_abl = time.time()
    print(
        f"\n[ABLATION] Running Table II (Scenario III & IV matched paired trials x {n_trials}, "
        f"workers={n_workers})...",
        flush=True,
    )
    abl_acc = {
        key: {"s3_ate": [], "s3_rpe": [], "s3_rot": [], "s4_ate": [], "s4_rec": []}
        for key, _, _ in _ABLATION_SPECS
    }
    tasks_t2 = [(cfg, tr, t_arr, gt_poses) for tr in range(n_trials)]
    done = 0
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(_worker_t2_trial, task) for task in tasks_t2]
            for fut in as_completed(futures):
                _, m_res, tr_res = fut.result()
                rep_traces.update(tr_res)
                for key, (a3, rp3, ro3, a4, rec4) in m_res.items():
                    abl_acc[key]["s3_ate"].append(a3)
                    abl_acc[key]["s3_rpe"].append(rp3)
                    abl_acc[key]["s3_rot"].append(ro3)
                    abl_acc[key]["s4_ate"].append(a4)
                    if rec4 is not None:
                        abl_acc[key]["s4_rec"].append(rec4)
                done += 1
                if done % report_step == 0 or done == n_trials:
                    print(f"    [Ablation] {done}/{n_trials} trials ({time.time() - t0_abl:.1f}s)", flush=True)
    else:
        for task in tasks_t2:
            _, m_res, tr_res = _worker_t2_trial(task)
            rep_traces.update(tr_res)
            for key, (a3, rp3, ro3, a4, rec4) in m_res.items():
                abl_acc[key]["s3_ate"].append(a3)
                abl_acc[key]["s3_rpe"].append(rp3)
                abl_acc[key]["s3_rot"].append(ro3)
                abl_acc[key]["s4_ate"].append(a4)
                if rec4 is not None:
                    abl_acc[key]["s4_rec"].append(rec4)
            done += 1
            if done % report_step == 0 or done == n_trials:
                print(f"    [Ablation] {done}/{n_trials} trials ({time.time() - t0_abl:.1f}s)", flush=True)

    for key, label, _ in _ABLATION_SPECS:
        m3, sd3 = summarize(abl_acc[key]["s3_ate"])
        m4, sd4 = summarize(abl_acc[key]["s4_ate"])
        table2[key] = {
            "label": label,
            "s3_ate_mean": m3,
            "s3_ate_std": sd3,
            "s3_rpe_mean": float(np.mean(abl_acc[key]["s3_rpe"])),
            "s3_rot_mean": float(np.mean(abl_acc[key]["s3_rot"])),
            "s4_ate_mean": m4,
            "s4_ate_std": sd4,
            "s4_uncert_recall": float(np.mean(abl_acc[key]["s4_rec"])) if abl_acc[key]["s4_rec"] else 0.0,
        }
        print(
            f"  {label:<35s} | S3 ATE: {m3:.3f}+/-{sd3:.3f} m | Rot: {table2[key]['s3_rot_mean']:.3f} deg "
            f"| S4 ATE: {m4:.3f} m | Uncert.Det: {table2[key]['s4_uncert_recall']:.1f}%",
            flush=True,
        )

    assert abs(table1["dhr_full"]["S3_Compound"]["ate_mean"] - table2["full"]["s3_ate_mean"]) < 1e-12, (
        "CRITICAL: Table I and Table II Scenario III ATE mismatch!"
    )
    print("\n[CHECK] Verified bit-exact Table I == Table II consistency for Full EndoSpatial-DHR.", flush=True)
    return table1, table2, rep_traces


def build_latex_tables(
    table1: Dict,
    table2: Dict,
    n_trials: int,
    seed: int,
) -> Tuple[str, str]:
    """Build publication-ready LaTeX strings for Table I and Table II."""
    scenarios = list(SCENARIO_IDS.keys())
    fusion_keys = ["static", "time_varying", "chi2_median", "ci", "dhr_full"]
    best_per_sc = {
        sc: min(table1[k][sc]["ate_mean"] for k in fusion_keys)
        for sc in scenarios
    }

    lines_t1 = [
        r"\begin{table*}[!t]",
        r"\centering",
        f"\\caption{{ATE RMSE (mean $\\pm$ standard deviation in meters over {n_trials} Monte-Carlo trials, seed \\texttt{{{seed}}}) comparing single channels, adaptive/robust/conservative fusion baselines, and EndoSpatial-DHR across Scenarios I--IV and correlation/covariance stress tests.}}",
        r"\label{tab:performance_comparison}",
        r"\renewcommand{\arraystretch}{1.16}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Estimator / Fusion Rule} & \textbf{Scenario I} & \textbf{Scenario II} & \textbf{Scenario III} & \textbf{Scenario IV} & \textbf{High Corr.} & \textbf{Cov. Miscal.} \\",
        r" & (Spoofing) & (OOD Halluc.) & (Compound) & (Degen.+Bias) & ($\rho=0.65$) & ($0.25\times\boldsymbol{\Sigma}_2$) \\",
        r"\midrule",
    ]
    for idx, (m_key, m_label) in enumerate(_TABLE1_METHODS):
        if idx in (3, 7):
            lines_t1.append(r"\midrule")
        cells = [m_label]
        for sc_idx, sc in enumerate(scenarios):
            m_val = table1[m_key][sc]["ate_mean"]
            s_val = table1[m_key][sc]["ate_std"]
            is_best = (m_key in fusion_keys) and (abs(m_val - best_per_sc[sc]) <= 0.0015)
            txt = f"{m_val:.3f}\\pm{s_val:.3f}" if sc_idx < 4 else f"{m_val:.3f}"
            cells.append(f"$\\mathbf{{{txt}}}$" if is_best else f"${txt}$")
        lines_t1.append(" & ".join(cells) + r" \\")
    lines_t1.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    t1_str = "\n".join(lines_t1)

    lines_t2 = [
        r"\begin{table}[!t]",
        r"\centering",
        f"\\caption{{Matched closed-loop ablation over {n_trials} paired Monte-Carlo trials in Scenario~III and Scenario~IV (seed \\texttt{{{seed}}}).}}",
        r"\label{tab:ablation_metrics}",
        r"\renewcommand{\arraystretch}{1.14}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Variant} & \textbf{S3 ATE (m)} & \textbf{RPE} & \textbf{Rot. ($^\circ$)} & \textbf{S4 ATE (m)} & \textbf{$c_k=0$ Det.} \\",
        r"\midrule",
    ]
    for key, label, _ in _ABLATION_SPECS:
        r = table2[key]
        lbl = f"\\textbf{{{label}}}" if key == "full" else label
        s3_str = f"{r['s3_ate_mean']:.3f}\\pm{r['s3_ate_std']:.3f}"
        s4_str = f"{r['s4_ate_mean']:.3f}"
        det_str = f"{r['s4_uncert_recall']:.1f}\\%"
        if key == "full":
            lines_t2.append(
                f"{lbl} & $\\mathbf{{{s3_str}}}$ & $\\mathbf{{{r['s3_rpe_mean']:.3f}}}$ & "
                f"$\\mathbf{{{r['s3_rot_mean']:.3f}}}$ & $\\mathbf{{{s4_str}}}$ & $\\mathbf{{{det_str}}}$ \\\\"
            )
        else:
            lines_t2.append(
                f"{lbl} & ${s3_str}$ & ${r['s3_rpe_mean']:.3f}$ & "
                f"${r['s3_rot_mean']:.3f}$ & ${s4_str}$ & ${det_str}$ \\\\"
            )
    lines_t2.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    t2_str = "\n".join(lines_t2)
    return t1_str, t2_str


def sync_tex_tables(tex_path: str, t1_str: str, t2_str: str) -> None:
    """Replace Table I and Table II blocks directly inside a .tex file."""
    with open(tex_path, "r", encoding="utf-8") as f:
        tex = f.read()

    pat_t1 = re.compile(
        r"\\begin\{table\*\}\[!t\].*?\\label\{tab:performance_comparison\}.*?\\end\{table\*\}",
        flags=re.DOTALL,
    )
    pat_t2 = re.compile(
        r"\\begin\{table\}\[!t\].*?\\label\{tab:ablation_metrics\}.*?\\end\{table\}",
        flags=re.DOTALL,
    )
    tex_new, n1 = pat_t1.subn(lambda _: t1_str, tex, count=1)
    tex_new, n2 = pat_t2.subn(lambda _: t2_str, tex_new, count=1)

    if n1 == 1 and n2 == 1:
        with open(tex_path, "w", encoding="utf-8") as f:
            f.write(tex_new)
        print(f"[SYNC] Automatically updated Table I and Table II in '{tex_path}'.")
    else:
        print(f"[WARN] Could not locate both table blocks in '{tex_path}' (found t1={n1}, t2={n2}).")


def export_architecture_diagram(out_dir: str) -> None:
    """Generate Fig. 1: Publication-grade vector architecture diagram (PDF + 300-DPI PNG)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(10.5, 4.7))
    ax.set_xlim(0.0, 10.5)
    ax.set_ylim(0.0, 4.7)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc, ec, title_size=9.2, body_size=7.8):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.35, zorder=2,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2.0, y + h * 0.67, title,
            ha="center", va="center", fontsize=title_size, fontweight="bold", color="#1b263b", zorder=3,
        )
        ax.text(
            x + w / 2.0, y + h * 0.30, body,
            ha="center", va="center", fontsize=body_size, color="#334155", linespacing=1.35, zorder=3,
        )

    def draw_arrow(x1, y1, x2, y2, color="#334155", ls="-", lw=1.35, rad=0.0):
        ax.annotate(
            "",
            xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.22,head_length=0.35",
                color=color, lw=lw, linestyle=ls,
                connectionstyle=f"arc3,rad={rad}",
            ),
            zorder=4,
        )

    # Title & subtitle
    ax.text(
        5.25, 4.46,
        "EndoSpatial-SLAM: Heterogeneous Estimation, SE(3) Consensus, and Closed-Loop Recovery",
        ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0f172a",
    )
    ax.text(
        5.25, 4.18,
        r"Immutable raw-observation circular buffer $\mathcal{B}_{k-L:k}$; isolated estimator map & neural memory states",
        ha="center", va="center", fontsize=8.2, style="italic", color="#475569",
    )

    # Column 1: Sensor streams + buffer
    draw_box(
        0.18, 1.55, 1.55, 1.85,
        "Sensor Streams\n& Buffer $\\mathcal{B}$",
        "LiDAR scans\nRGB / depth images\nHigh-rate IMU\nCircular raw buffer",
        fc="#eef5fc", ec="#3b6998",
    )

    # Column 2: Three isolated heterogeneous executors
    draw_box(
        2.15, 2.95, 1.95, 1.00,
        "$E_1$: Geometric-Inertial",
        "IMU deskew + point-to-plane\nICP / isolated ikd-tree submap",
        fc="#edf7f2", ec="#2a7f62",
    )
    draw_box(
        2.15, 1.80, 1.95, 1.00,
        "$E_2$: Spatial AI Model",
        "Sparse-window Transformer\nKV-cache + Eq. (6) cov. prop.",
        fc="#f5effb", ec="#6d3b96",
    )
    draw_box(
        2.15, 0.65, 1.95, 1.00,
        "$E_3$: Semantic-Topological",
        "3D instance graph matching\n+ robust graph registration",
        fc="#fef6e9", ec="#b5651d",
    )

    # Column 3: SE(3) Consensus & Certification
    draw_box(
        4.55, 1.55, 1.85, 1.85,
        "SE(3) Consensus\n& Certification",
        "Right-tangent Log residuals\nCross-cov. transport (Eq. 8)\nWeakest-mode $\\phi_i^{(k)}$ (Eq. 10)\nReliable-peer rule & $c_k$",
        fc="#eef2ff", ec="#3b4cca",
    )

    # Column 4: Sliding-Window Factor Graph Backend
    draw_box(
        6.80, 1.55, 1.70, 1.85,
        "Sliding-Window\nFactor Graph",
        "Single IMU preintegration\nWeighted $SE(3)$ factors\nJoint $\\Omega_t^{-1}$ whitening\nHuber/Cauchy LM solver",
        fc="#f1f5f9", ec="#334155",
    )

    # Column 5: State Output
    draw_box(
        8.88, 1.55, 1.45, 1.85,
        "Certified State\nOutput",
        "Pose $\\mathbf{T}_k^*$, vel. $\\mathbf{v}_k^*$\nSanitized map $\\mathcal{S}_k$\nCert. flag $c_k \\in \\{0,1\\}$",
        fc="#ecfdf5", ec="#15803d",
    )

    # Bottom: Feedback & Recovery Controller
    draw_box(
        4.35, 0.15, 4.35, 0.92,
        "Closed-Loop Feedback & Recovery Controller (Zero-Oracle)",
        "Isolate ($c_k{=}1,\\,s_i{<}\\tau_{\\mathrm{iso}}$)  $\\rightarrow$  Map rollback / KV flush  $\\rightarrow$  Raw-buffer re-encode  $\\rightarrow$  Shadow re-entry",
        fc="#fef2f2", ec="#b91c1c", title_size=8.8, body_size=7.4,
    )

    # Forward arrows
    draw_arrow(1.79, 2.75, 2.09, 3.45)
    draw_arrow(1.79, 2.48, 2.09, 2.30)
    draw_arrow(1.79, 2.20, 2.09, 1.15)

    draw_arrow(4.16, 3.45, 4.49, 2.85)
    draw_arrow(4.16, 2.30, 4.49, 2.48)
    draw_arrow(4.16, 1.15, 4.49, 2.08)

    draw_arrow(6.46, 2.48, 6.74, 2.48)
    draw_arrow(8.56, 2.48, 8.82, 2.48)

    # Diagnostic trigger arrow (Arbitrator + Backend -> Recovery Controller)
    draw_arrow(5.48, 1.49, 5.48, 1.13, color="#b91c1c", lw=1.4)
    ax.text(5.55, 1.31, r"$s_i^{(k)}, c_k$", fontsize=7.6, color="#991b1b", ha="left", va="center")
    draw_arrow(7.65, 1.49, 7.65, 1.13, color="#b91c1c", lw=1.4)
    ax.text(7.72, 1.31, r"$\mathcal{X}_{k-W:k}^*$", fontsize=7.6, color="#991b1b", ha="left", va="center")

    # Raw buffer -> Recovery Controller & Recovery Controller -> Isolated Executors
    draw_arrow(0.95, 1.49, 4.28, 0.42, color="#3b6998", ls="--", lw=1.25, rad=0.14)
    ax.text(1.72, 0.36, r"Raw buffer $\mathcal{B}$", fontsize=7.5, color="#1d4ed8", ha="center")
    draw_arrow(4.28, 0.72, 3.30, 0.62, color="#b91c1c", ls="--", lw=1.35, rad=-0.12)
    ax.text(3.98, 0.88, "rollback /\nre-encode", fontsize=7.0, color="#991b1b", ha="center")

    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(out_dir, "EndoSpatial_SLAM_Arch.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "EndoSpatial_SLAM_Arch.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def export_all_figures(
    cfg: SimConfig,
    table2: Dict,
    rep_traces: Dict[str, TrialTrace],
    out_dir: str,
) -> None:
    """Generate ALL 4 IEEE-formatted figures (PDF + 300-DPI PNG): Fig. 1, Fig. 2, Fig. 3, Fig. 4."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
        }
    )

    # ---- Fig. 1: Architecture Diagram ----
    export_architecture_diagram(out_dir)

    t_arr, gt_poses = generate_figure8_trajectory(cfg)
    dhr = rep_traces["t1_dhr_full"]

    # ---- Fig. 2: Closed-loop stateful response (Scenario III, trial 0) ----
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 6.5), sharex=True)
    intervals = [
        (12.0, 18.0, "#f8d7da"),
        (20.0, 25.0, "#d1ecf1"),
        (26.0, 32.0, "#fff3cd"),
    ]
    for ax in axes:
        for a, b, col in intervals:
            ax.axvspan(a, b, color=col, alpha=0.48, zorder=0)

    axes[0].plot(t_arr, dhr.scores[:, 0], color="#1f4e99", lw=1.35, label="Geometry ($E_1$)")
    axes[0].plot(t_arr, dhr.scores[:, 1], color="#7b2cbf", lw=1.35, label="Spatial AI ($E_2$)")
    axes[0].plot(t_arr, dhr.scores[:, 2], color="#118a65", lw=1.35, label="Semantic Graph ($E_3$)")
    axes[0].axhline(cfg.tau_iso, color="#d62828", ls="--", lw=1.2, label=r"Isolation $\tau_{\mathrm{iso}}$")
    axes[0].set_ylabel(r"Consensus $s_i^{(k)}$")
    axes[0].set_ylim(-0.04, 1.08)
    axes[0].set_title("(a) Reliable-Peer Consensus Scores under LiDAR Spoofing (12–18s), Degeneracy (20–25s) & OOD (26–32s)")
    axes[0].legend(ncol=4, loc="lower left", framealpha=0.92)

    axes[1].plot(t_arr, dhr.weights[:, 0], color="#1f4e99", lw=1.35, label=r"$\omega_1^{(k)}\,(E_1)$")
    axes[1].plot(t_arr, dhr.weights[:, 1], color="#7b2cbf", lw=1.35, label=r"$\omega_2^{(k)}\,(E_2)$")
    axes[1].plot(t_arr, dhr.weights[:, 2], color="#118a65", lw=1.35, label=r"$\omega_3^{(k)}\,(E_3)$")
    axes[1].set_ylabel(r"Trust Weight $\omega_i^{(k)}$")
    axes[1].set_ylim(-0.04, 0.72)
    axes[1].set_title("(b) Dynamic Trust Weights with Shadow-Mode Quarantine & Ramp-Up Re-Entry")
    axes[1].legend(ncol=3, loc="upper right", framealpha=0.92)

    axes[2].plot(t_arr, rep_traces["t1_time_varying"].pos_err, color="#6c757d", ls="-.", lw=1.25, label="Time-Varying Cov. Fusion")
    axes[2].plot(t_arr, rep_traces["t1_ci"].pos_err, color="#3a86ff", ls=":", lw=1.35, label="Conservative CI")
    axes[2].plot(t_arr, rep_traces["t1_chi2_median"].pos_err, color="#f77f00", ls="--", lw=1.35, label=r"$\chi^2$-Gated Median")
    axes[2].plot(t_arr, rep_traces["abl_wo_cleanse"].pos_err, color="#d62828", ls=":", lw=1.45, label="DHR w/o State Cleansing")
    axes[2].plot(t_arr, dhr.pos_err, color="#118a65", lw=1.9, label="EndoSpatial-DHR (Ours)")
    axes[2].set_ylabel("Position Error (m)")
    axes[2].set_xlabel("Time $t$ (s)")
    axes[2].set_title("(c) Position Error Norm Comparison on Identical Sensor Stream")
    axes[2].legend(ncol=3, loc="upper left", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "EndoSpatial_SLAM_Fig2.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "EndoSpatial_SLAM_Fig2.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- Fig. 3: Representative 3-D figure-eight trajectory ----
    fig3 = plt.figure(figsize=(5.4, 4.5))
    ax3 = fig3.add_subplot(111, projection="3d")
    gt_xyz = np.array([P[:3, 3] for P in gt_poses])
    e1_xyz = np.array([P[:3, 3] for P in rep_traces["t1_E1_only"].est_poses])
    e2_xyz = np.array([P[:3, 3] for P in rep_traces["t1_E2_only"].est_poses])
    st_xyz = np.array([P[:3, 3] for P in rep_traces["t1_static"].est_poses])
    dh_xyz = np.array([P[:3, 3] for P in dhr.est_poses])

    ax3.plot(gt_xyz[:, 0], gt_xyz[:, 1], gt_xyz[:, 2], color="#111111", lw=1.9, label="Ground Truth")
    ax3.plot(e1_xyz[:, 0], e1_xyz[:, 1], e1_xyz[:, 2], color="#1f4e99", ls="--", lw=1.1, alpha=0.8, label="Geometry ($E_1$)")
    ax3.plot(e2_xyz[:, 0], e2_xyz[:, 1], e2_xyz[:, 2], color="#7b2cbf", ls="-.", lw=1.1, alpha=0.8, label="Spatial AI ($E_2$)")
    ax3.plot(st_xyz[:, 0], st_xyz[:, 1], st_xyz[:, 2], color="#d62828", ls=":", lw=1.35, label="Static Fusion")
    ax3.plot(dh_xyz[:, 0], dh_xyz[:, 1], dh_xyz[:, 2], color="#118a65", lw=2.0, label="EndoSpatial-DHR")
    ax3.set_xlabel("X (m)")
    ax3.set_ylabel("Y (m)")
    ax3.set_zlabel("Z (m)")
    ax3.legend(ncol=2, loc="upper left", framealpha=0.92)
    fig3.tight_layout()
    fig3.savefig(os.path.join(out_dir, "fig_3d_trajectory.pdf"), bbox_inches="tight")
    fig3.savefig(os.path.join(out_dir, "fig_3d_trajectory.png"), dpi=300, bbox_inches="tight")
    plt.close(fig3)

    # ---- Fig. 4: Matched Closed-Loop Ablation (S3 Traces + S3/S4 Bar Chart) ----
    fig4, (ax4a, ax4b) = plt.subplots(2, 1, figsize=(5.5, 6.2))
    abl_plot_cfg = [
        ("full", "Full EndoSpatial-DHR", "#118a65", "-", 1.85),
        ("wo_peer", "w/o reliable-peer rule", "#0077b6", "--", 1.25),
        ("wo_obs", "w/o observability mod.", "#e07a00", "-.", 1.25),
        ("wo_rot", "w/o rotational residual", "#6c757d", ":", 1.35),
        ("wo_cleanse", "w/o state cleansing", "#d62828", "--", 1.35),
        ("homog_ai", "Homogeneous AI pool", "#7b2cbf", "-.", 1.55),
    ]
    for key, lbl, col, ls, lw in abl_plot_cfg:
        ax4a.plot(t_arr, rep_traces[f"abl_{key}"].pos_err, color=col, ls=ls, lw=lw, label=lbl)
    ax4a.set_xlabel("Time $t$ (s)")
    ax4a.set_ylabel("Position Error (m)")
    ax4a.set_title("(a) Representative Position-Error Traces (Scenario III Matched Stream)")
    ax4a.legend(ncol=2, loc="upper left", fontsize=7.5, framealpha=0.92)

    short_labels = ["Full\nDHR", "w/o Peer\nRule", "w/o Obs.\nMod.", "w/o Rot.\nResid.", "w/o\nCleanse", "Homog.\nAI Pool"]
    s3_means = [table2[k]["s3_ate_mean"] for k, _, _, _, _ in abl_plot_cfg]
    s3_stds = [table2[k]["s3_ate_std"] for k, _, _, _, _ in abl_plot_cfg]
    s4_means = [table2[k]["s4_ate_mean"] for k, _, _, _, _ in abl_plot_cfg]
    x_pos = np.arange(len(short_labels))
    width = 0.36

    b1 = ax4b.bar(x_pos - width / 2.0, s3_means, width, yerr=s3_stds, capsize=2.5, color="#118a65", edgecolor="#1e293b", lw=0.75, label="Scenario III (Compound)")
    b2 = ax4b.bar(x_pos + width / 2.0, s4_means, width, color="#f59e0b", edgecolor="#1e293b", lw=0.75, label="Scenario IV (Degen.+Bias)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax4b.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.02,
                f"{h:.2f}",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold",
            )
    ax4b.set_xticks(x_pos)
    ax4b.set_xticklabels(short_labels, fontsize=8)
    ax4b.set_ylabel("Mean ATE RMSE (m)")
    ax4b.set_ylim(0.0, max(max(s3_means), max(s4_means)) * 1.22)
    ax4b.set_title("(b) Paired Mean ATE RMSE across Scenario III & Scenario IV")
    ax4b.legend(loc="upper left", fontsize=8, framealpha=0.92)

    fig4.tight_layout()
    fig4.savefig(os.path.join(out_dir, "EndoSpatial_SLAM_Ablation.pdf"), bbox_inches="tight")
    fig4.savefig(os.path.join(out_dir, "EndoSpatial_SLAM_Ablation.png"), dpi=300, bbox_inches="tight")
    plt.close(fig4)


def print_summary_table(table1: Dict, table2: Dict) -> None:
    """Print clean ASCII summary tables to stdout."""
    scenarios = list(SCENARIO_IDS.keys())
    print("\n" + "=" * 105)
    print("TABLE I: ATE RMSE (m) SUMMARY")
    print("=" * 105)
    header = f"{'Method':<38s} | " + " | ".join(f"{sc:<12s}" for sc in scenarios)
    print(header)
    print("-" * len(header))
    for m_key, m_label in _TABLE1_METHODS:
        clean_lbl = m_label.replace("\\textbf{", "").replace("}", "").replace("$", "")
        vals = " | ".join(
            f"{table1[m_key][sc]['ate_mean']:.3f}+/-{table1[m_key][sc]['ate_std']:.3f}"
            if idx < 4
            else f"{table1[m_key][sc]['ate_mean']:<12.3f}"
            for idx, sc in enumerate(scenarios)
        )
        print(f"{clean_lbl:<38s} | {vals}")
    print("=" * 105)

    print("\nTABLE II: MATCHED ABLATION (SCENARIO III & SCENARIO IV)")
    print("-" * 100)
    print(f"{'Variant':<36s} | {'S3 ATE (m)':<15s} | {'RPE':<6s} | {'Rot(deg)':<8s} | {'S4 ATE':<8s} | {'c_k=0 Det':<9s}")
    print("-" * 100)
    for key, label, _ in _ABLATION_SPECS:
        r = table2[key]
        print(
            f"{label:<36s} | {r['s3_ate_mean']:.3f}+/-{r['s3_ate_std']:.3f}   | "
            f"{r['s3_rpe_mean']:.3f}  | {r['s3_rot_mean']:<8.3f} | "
            f"{r['s4_ate_mean']:<8.3f} | {r['s4_uncert_recall']:>6.1f}%"
        )
    print("=" * 100)


def main() -> None:
    parser = argparse.ArgumentParser(description="EndoSpatial-SLAM v3.1 Rigorous Simulation & Figure Suite")
    parser.add_argument("--trials", type=int, default=100, help="Monte-Carlo trials per scenario (default: 100)")
    parser.add_argument("--seed", type=int, default=202609, help="Pinned random seed (default: 202609)")
    parser.add_argument("--output-dir", type=str, default="figures", help="Output directory for tables, JSON, and PDF/PNG figures")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(os.cpu_count() or 1, 8)),
        help="Parallel worker processes (default: min(CPU cores, 8))",
    )
    parser.add_argument("--sync-tex", type=str, default=None, help="Optional path to .tex file to auto-update Table I & Table II")
    parser.add_argument("--tests-only", action="store_true", help="Run unit & mathematical invariant tests only")
    parser.add_argument("--skip-tests", action="store_true", help="Skip unit tests and run benchmark directly")
    parser.add_argument("--no-plots", action="store_true", help="Skip PDF/PNG figure generation")
    args = parser.parse_args()

    cfg = SimConfig(base_seed=args.seed)

    if not args.skip_tests:
        run_unit_tests(cfg)
        if args.tests_only:
            return

    t_start = time.time()
    table1, table2, rep_traces = run_full_benchmark(cfg, n_trials=args.trials, n_workers=args.workers)
    print_summary_table(table1, table2)

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": "3.1",
                "seed": args.seed,
                "trials": args.trials,
                "table1": table1,
                "table2": table2,
            },
            f,
            indent=2,
        )

    t1_str, t2_str = build_latex_tables(table1, table2, args.trials, args.seed)
    with open(os.path.join(args.output_dir, "table1.tex"), "w", encoding="utf-8") as f:
        f.write(t1_str + "\n")
    with open(os.path.join(args.output_dir, "table2.tex"), "w", encoding="utf-8") as f:
        f.write(t2_str + "\n")

    if args.sync_tex:
        sync_tex_tables(args.sync_tex, t1_str, t2_str)

    if not args.no_plots:
        try:
            export_all_figures(cfg, table2, rep_traces, args.output_dir)
            print(
                f"[EXPORT] Saved JSON, LaTeX tables, and ALL 4 IEEE figures (PDF + 300-DPI PNG) "
                f"to '{args.output_dir}/'."
            )
        except Exception as exc:
            print(f"[WARN] Skipped plotting due to matplotlib error: {exc}")
    else:
        print(f"[EXPORT] Saved JSON and LaTeX tables to '{args.output_dir}/'.")

    print(f"[DONE] Total elapsed time: {time.time() - t_start:.2f} s.")


if __name__ == "__main__":
    main()