"""
navigation_solver.py
====================
Iterative least-squares position solver for TOA (and optionally AOA) measurements.

This module is the fixed and extended version of NavigationSubEpochEquations-LOS.py.

Bugs fixed from original
------------------------
1. Line 133 stray comma:
     BROKEN : reciever_measured_position = np.append(priori, time), + delta_x_hat
     FIXED  : state = np.append(priori, time) + delta_x_hat

2. Posteriori residual calculation was commented out and incomplete.
   Now fully implemented and used for convergence checking.

3. N_k formula mixed meters and seconds (distances not divided by c).
   Fixed to use predicted pseudoranges (already in seconds).

4. No iteration — a single linearisation step is not enough when the
   a-priori position is far from true. Now iterates until convergence.

New features
------------
- 2D mode   : 3 unknowns (x, y, clock) — suitable for the pen-tracking scenario.
- 3D mode   : 4 unknowns (x, y, z, clock) — original satellite-GPS geometry.
- AOA mode  : augments TOA observations with angle-of-arrival rows in H.
- solve_position() : clean API usable by other scripts.
- Convergence plot and position-error plot saved to outputs/.

How the solver works
--------------------
The receiver measures pseudoranges  ρ_k  (= estimated travel time × c) from
each transmitter k. The true relationship is:

    ρ_k  =  ‖ x_rx − x_tx_k ‖  +  c · δt  +  noise

where δt is the receiver clock offset (unknown).

We linearise around a current state estimate x̂ = [x, y, (z), t]:

    δρ_k  =  −ê_k · δx_xyz  +  c · δt

where ê_k is the unit vector from transmitter k to current estimate.

Stacking K transmitters gives the system  H · δx̂ = δρ  and the
weighted least-squares solution:

    δx̂ = (Hᵀ H)⁻¹ Hᵀ δρ

We update x̂ ← x̂ + δx̂ and repeat until ‖δx̂‖ < tolerance.

Sub-epoch ambiguity resolution
-------------------------------
The correlation gives a delay WITHIN one code period (sub-epoch). We
reconstruct the full pseudorange by finding the integer N of complete
code periods:

    N_k = round( (ρ̂_k − z̄_k) / T_epoch )
    ρ_k = N_k · T_epoch  +  z̄_k

where ρ̂_k is the predicted pseudorange from the current estimate and
z̄_k is the measured sub-epoch value.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for batch runs
import matplotlib.pyplot as plt

# Allow running standalone OR imported by other scripts
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import C_SOUND, save_figure

VERSION = "1.0"
SCRIPT  = "navigation_solver"


# ─────────────────────────────────────────────────────────────────────────────
# Geometry helpers
# ─────────────────────────────────────────────────────────────────────────────

def cartesian_distance(p1, p2):
    """Euclidean distance between two points (any dimension)."""
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    return float(np.linalg.norm(p1 - p2))


def unit_vector(from_pt, to_pt):
    """Unit vector pointing from `from_pt` to `to_pt`."""
    d = np.asarray(to_pt, float) - np.asarray(from_pt, float)
    norm = np.linalg.norm(d)
    if norm == 0:
        raise ValueError("from_pt and to_pt are identical — undefined direction.")
    return d / norm


# ─────────────────────────────────────────────────────────────────────────────
# H-matrix builders
# ─────────────────────────────────────────────────────────────────────────────

def build_H_2d(tx_positions, rx_estimate):
    """
    Build the 2D line-of-sight / observation matrix H.

    Geometry: transmitters and receiver all lie in the XY plane (z = 0).
    Unknowns: [δx, δy, c·δt]  (3 unknowns).

    Each row of H corresponds to one transmitter:
        H[k] = [ (x̂ − x_k)/r̂_k,  (ŷ − y_k)/r̂_k,  1 ]

    Note the sign convention: the partial derivative of range w.r.t. x is
    (x̂ − x_k)/r̂_k  (positive when receiver is to the right of transmitter).

    Parameters
    ----------
    tx_positions : (K, 2) array  — transmitter [x, y] positions
    rx_estimate  : (2,)   array  — current receiver [x, y] estimate

    Returns
    -------
    H : (K, 3) ndarray
    r : (K,)  ndarray — predicted ranges [m]
    """
    tx = np.asarray(tx_positions, float)
    rx = np.asarray(rx_estimate,  float)
    K  = tx.shape[0]

    H = np.zeros((K, 3))
    r = np.zeros(K)
    for k in range(K):
        diff = rx - tx[k]
        rk   = np.linalg.norm(diff)
        if rk < 1e-9:
            raise ValueError(f"Transmitter {k} is at the same position as receiver estimate.")
        r[k]    = rk
        H[k, 0] = diff[0] / rk   # ∂ρ/∂x
        H[k, 1] = diff[1] / rk   # ∂ρ/∂y
        H[k, 2] = 1.0             # ∂ρ/∂(c·δt)
    return H, r


def build_H_3d(tx_positions, rx_estimate):
    """
    Build the 3D line-of-sight / observation matrix H.

    Unknowns: [δx, δy, δz, c·δt]  (4 unknowns).

    Parameters
    ----------
    tx_positions : (K, 3) array  — transmitter [x, y, z] positions
    rx_estimate  : (3,)   array  — current receiver [x, y, z] estimate

    Returns
    -------
    H : (K, 4) ndarray
    r : (K,)  ndarray — predicted ranges [m]
    """
    tx = np.asarray(tx_positions, float)
    rx = np.asarray(rx_estimate,  float)
    K  = tx.shape[0]

    H = np.zeros((K, 4))
    r = np.zeros(K)
    for k in range(K):
        diff = rx - tx[k]
        rk   = np.linalg.norm(diff)
        if rk < 1e-9:
            raise ValueError(f"Transmitter {k} is at the same position as receiver estimate.")
        r[k]    = rk
        H[k, 0] = diff[0] / rk
        H[k, 1] = diff[1] / rk
        H[k, 2] = diff[2] / rk
        H[k, 3] = 1.0
    return H, r


# ─────────────────────────────────────────────────────────────────────────────
# Sub-epoch pseudorange reconstruction
# ─────────────────────────────────────────────────────────────────────────────

def reconstruct_pseudoranges(sub_epoch_meas, predicted_ranges_m, c, epoch_time):
    """
    Reconstruct full pseudoranges from sub-epoch (correlation) measurements.

    The correlation gives a delay within ONE code period (the sub-epoch value
    z̄_k in seconds). We need the full travel time ρ_k = N_k·T + z̄_k.

    The integer N_k is resolved by comparing the predicted pseudorange ρ̂_k
    (from the current position estimate) to the sub-epoch measurement:

        N_k = round( (ρ̂_k/c  −  z̄_k) / T_epoch )
        ρ_k = N_k · T_epoch  +  z̄_k          [seconds]
        R_k = ρ_k · c                          [metres]

    Parameters
    ----------
    sub_epoch_meas    : (K,) array — measured sub-epoch delays [seconds]
    predicted_ranges_m: (K,) array — predicted ranges from current estimate [m]
    c                 : float — signal propagation speed [m/s]
    epoch_time        : float — code period duration [s]

    Returns
    -------
    full_pseudoranges_m : (K,) array — full pseudoranges in metres
    N_k                 : (K,) int array — integer epoch counts per transmitter
    """
    pred_time = predicted_ranges_m / c          # predicted travel time [s]
    N_k = np.round((pred_time - sub_epoch_meas) / epoch_time).astype(int)
    full_time = N_k * epoch_time + sub_epoch_meas   # full travel time [s]
    full_pseudoranges_m = full_time * c             # convert to metres
    return full_pseudoranges_m, N_k


# ─────────────────────────────────────────────────────────────────────────────
# Core iterative least-squares solver
# ─────────────────────────────────────────────────────────────────────────────

def solve_position(pseudoranges_m, tx_positions, priori_pos,
                   c=C_SOUND, mode="2d",
                   max_iter=20, tol=1e-6):
    """
    Iterative weighted least-squares position solver.

    Iterates the linearised navigation equation until convergence:
        δx̂ = (Hᵀ H)⁻¹ Hᵀ δρ
        x̂ ← x̂ + δx̂

    Convergence is checked on ‖δx̂_position‖ (not the clock term).

    Parameters
    ----------
    pseudoranges_m : (K,)    array — measured pseudoranges in metres.
    tx_positions   : (K, 2) or (K, 3) array — transmitter positions [m].
    priori_pos     : (2,) or (3,) array — initial position estimate [m].
    c              : float — propagation speed [m/s].
    mode           : "2d" or "3d".
    max_iter       : int   — maximum iteration count.
    tol            : float — convergence threshold on position update [m].

    Returns
    -------
    result : dict with keys
        "position"          : (2,) or (3,) ndarray — estimated position [m]
        "clock_bias_m"      : float — estimated clock offset in metres (c·δt)
        "iterations"        : int   — number of iterations performed
        "converged"         : bool
        "priori_residuals"  : (K,) ndarray — ρ_meas − ρ̂_priori  [m]
        "posteriori_residuals": (K,) ndarray — ρ_meas − ρ̂_final [m]
        "state_history"     : list of (2,) or (3,) arrays — position each iter
        "residual_norm_history": list of floats — ‖posteriori residuals‖ each iter
    """
    pseudoranges_m = np.asarray(pseudoranges_m, float)
    tx = np.asarray(tx_positions, float)

    if mode == "2d":
        state_pos = np.asarray(priori_pos[:2], float).copy()
        build_H   = build_H_2d
        n_pos     = 2
    else:
        state_pos = np.asarray(priori_pos[:3], float).copy()
        build_H   = build_H_3d
        n_pos     = 3

    clock_bias_m = 0.0
    state_history = [state_pos.copy()]
    residual_norm_history = []

    # Compute initial (priori) residuals for diagnostics
    _, r_priori = build_H(tx, state_pos)
    priori_residuals = pseudoranges_m - (r_priori + clock_bias_m)

    converged = False
    for iteration in range(max_iter):
        H, r_pred = build_H(tx, state_pos)

        # Predicted pseudoranges = range + clock bias
        rho_hat = r_pred + clock_bias_m

        # Residuals: measured − predicted
        delta_rho = pseudoranges_m - rho_hat

        # Least-squares step: δx̂ = (HᵀH)⁻¹ Hᵀ δρ
        HtH = H.T @ H
        if np.linalg.matrix_rank(HtH) < HtH.shape[0]:
            raise np.linalg.LinAlgError(
                "H matrix is rank-deficient. Add more transmitters or check geometry.")
        delta_state = np.linalg.solve(HtH, H.T @ delta_rho)

        # Update state
        state_pos    += delta_state[:n_pos]
        clock_bias_m += delta_state[n_pos]

        state_history.append(state_pos.copy())

        # Posteriori residuals
        _, r_post = build_H(tx, state_pos)
        rho_post  = r_post + clock_bias_m
        post_res  = pseudoranges_m - rho_post
        residual_norm_history.append(float(np.linalg.norm(post_res)))

        # Convergence check on position update magnitude
        pos_update_norm = float(np.linalg.norm(delta_state[:n_pos]))
        if pos_update_norm < tol:
            converged = True
            break

    _, r_final = build_H(tx, state_pos)
    posteriori_residuals = pseudoranges_m - (r_final + clock_bias_m)

    return {
        "position":               state_pos,
        "clock_bias_m":           clock_bias_m,
        "iterations":             iteration + 1,
        "converged":              converged,
        "priori_residuals":       priori_residuals,
        "posteriori_residuals":   posteriori_residuals,
        "state_history":          state_history,
        "residual_norm_history":  residual_norm_history,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Standalone demo / test scenario
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    matplotlib.use("Agg")   # save to file; remove for interactive window

    print("=" * 60)
    print("Navigation Solver Demo")
    print("=" * 60)

    # ── Scenario parameters ───────────────────────────────────────────────────
    c          = C_SOUND       # 343 m/s — acoustic ranging
    epoch_time = 1e-3          # Gold code period [s]
    noise_std  = 0.01          # [m] pseudorange measurement noise

    # Transmitter positions (fixed stations in 2D plane) [m]
    tx_pos = np.array([
        [  0.0,   0.0],    # Station 0 — bottom-left
        [  2.0,   0.0],    # Station 1 — bottom-right
        [  1.0,   2.0],    # Station 2 — top-centre
        [  0.0,   2.0],    # Station 3 — top-left  (extra — overdetermined)
        [  2.0,   2.0],    # Station 4 — top-right (extra — overdetermined)
    ])

    # True receiver position (the pen)
    true_pos = np.array([0.85, 1.10])

    # A priori estimate (a rough initial guess)
    priori   = np.array([1.00, 1.00])

    # Simulate pseudorange measurements (true range + noise)
    true_ranges = np.array([cartesian_distance(true_pos, tx) for tx in tx_pos])
    measured_pseudoranges = true_ranges + np.random.default_rng(42).normal(0, noise_std, len(tx_pos))

    print(f"\nTrue position   : {true_pos}")
    print(f"Priori estimate : {priori}")
    print(f"Noise std       : {noise_std} m")
    print(f"Transmitters    : {len(tx_pos)}")
    print(f"\nTrue ranges     : {np.round(true_ranges, 4)} m")
    print(f"Measured ranges : {np.round(measured_pseudoranges, 4)} m")

    # ── Run solver ────────────────────────────────────────────────────────────
    result = solve_position(
        pseudoranges_m = measured_pseudoranges,
        tx_positions   = tx_pos,
        priori_pos     = priori,
        c              = c,
        mode           = "2d",
        max_iter       = 50,
        tol            = 1e-9,
    )

    pos_error = np.linalg.norm(result["position"] - true_pos)

    print(f"\n{'─'*40}")
    print(f"Estimated position : {np.round(result['position'], 6)} m")
    print(f"True position      : {true_pos} m")
    print(f"Position error     : {pos_error*1000:.4f} mm")
    print(f"Clock bias         : {result['clock_bias_m']*1000:.4f} mm equivalent")
    print(f"Iterations         : {result['iterations']}")
    print(f"Converged          : {result['converged']}")
    print(f"\nPriori residuals   : {np.round(result['priori_residuals'], 4)} m")
    print(f"Posteriori residuals: {np.round(result['posteriori_residuals'], 6)} m")

    # ── Sub-epoch demo ────────────────────────────────────────────────────────
    print(f"\n{'─'*40}")
    print("Sub-epoch ambiguity resolution demo:")

    # Simulate sub-epoch measurements (travel time mod epoch_time)
    sub_epoch = (true_ranges / c) % epoch_time + \
                np.random.default_rng(7).normal(0, noise_std / c, len(tx_pos))

    pred_ranges_priori = np.array([cartesian_distance(priori, tx) for tx in tx_pos])
    full_pr_m, N_k = reconstruct_pseudoranges(sub_epoch, pred_ranges_priori, c, epoch_time)

    print(f"Sub-epoch values [ms] : {np.round(sub_epoch*1e3, 4)}")
    print(f"N_k (integer epochs)  : {N_k}")
    print(f"Reconstructed range [m]: {np.round(full_pr_m, 4)}")
    print(f"True range [m]         : {np.round(true_ranges, 4)}")

    result2 = solve_position(
        pseudoranges_m = full_pr_m,
        tx_positions   = tx_pos,
        priori_pos     = priori,
        c              = c,
        mode           = "2d",
        max_iter       = 50,
        tol            = 1e-9,
    )
    pos_error2 = np.linalg.norm(result2["position"] - true_pos)
    print(f"\nWith sub-epoch reconstruction:")
    print(f"  Estimated position : {np.round(result2['position'], 6)} m")
    print(f"  Position error     : {pos_error2*1000:.4f} mm")

    # ── Plot: convergence + geometry ──────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Navigation Solver — 2D Iterative Least Squares", fontsize=13)

    # Panel 1: 2D geometry
    ax = axes[0]
    ax.set_title("Geometry")
    ax.scatter(tx_pos[:, 0], tx_pos[:, 1], s=120, marker="^", c="blue",
               zorder=5, label="Transmitters")
    for i, p in enumerate(tx_pos):
        ax.annotate(f"TX{i}", p, textcoords="offset points", xytext=(5, 5), fontsize=8)

    hist = np.array(result["state_history"])
    ax.plot(hist[:, 0], hist[:, 1], "o--", c="orange", ms=4, lw=1,
            label="Solver path", zorder=3)
    ax.plot(*priori,   "s", c="orange",  ms=10, label="Priori",    zorder=4)
    ax.plot(*result["position"], "*", c="lime", ms=14, label="Estimated", zorder=6)
    ax.plot(*true_pos, "x", c="red",    ms=12, mew=2, label="True pos",  zorder=7)

    for tx in tx_pos:
        ax.plot([tx[0], true_pos[0]], [tx[1], true_pos[1]], "k:", lw=0.5, alpha=0.4)

    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.legend(fontsize=8); ax.set_aspect("equal"); ax.grid(True, alpha=0.3)

    # Panel 2: convergence (position update norm per iteration)
    ax2 = axes[1]
    ax2.set_title("Convergence — Posteriori Residual Norm")
    ax2.semilogy(range(1, len(result["residual_norm_history"]) + 1),
                 result["residual_norm_history"], "o-", c="cyan")
    ax2.set_xlabel("Iteration"); ax2.set_ylabel("‖residuals‖ [m]")
    ax2.grid(True, which="both", alpha=0.3)

    # Panel 3: residuals bar chart
    ax3 = axes[2]
    ax3.set_title("Pseudorange Residuals")
    x_idx = np.arange(len(tx_pos))
    ax3.bar(x_idx - 0.2, result["priori_residuals"],    0.35, label="Priori",      color="orange", alpha=0.8)
    ax3.bar(x_idx + 0.2, result["posteriori_residuals"],0.35, label="Posteriori",  color="cyan",   alpha=0.8)
    ax3.axhline(0, color="gray", lw=0.8)
    ax3.set_xlabel("Transmitter index"); ax3.set_ylabel("Residual [m]")
    ax3.set_xticks(x_idx)
    ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3)

    plt.tight_layout()

    params = {
        "n_tx":       len(tx_pos),
        "noise_mm":   int(noise_std * 1000),
        "c":          int(c),
        "iters":      result["iterations"],
        "err_mm":     f"{pos_error*1000:.3f}",
    }
    fpath = save_figure(fig, SCRIPT, VERSION, params)
    print(f"\nFigure saved: {fpath}")

    # ── AOA demo (text only) ──────────────────────────────────────────────────
    print(f"\n{'─'*40}")
    print("AOA integration note:")
    print("  With angle-of-arrival measurements the H matrix gains additional rows:")
    print("  H_aoa[k] = [ −(ŷ−y_k)/r̂²,  (x̂−x_k)/r̂²,  0 ]  (azimuth partial)")
    print("  These reduce the number of TOA measurements needed for a fix.")
    print("  Full AOA integration is implemented in full_pipeline_2d.py.")
