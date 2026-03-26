"""
sub_chip_resolution.py
======================
Demonstrates and compares two methods for achieving sub-chip delay resolution:

  1. Parabolic (quadratic) interpolation of the correlation peak
  2. Early / Late discriminator (DLL — Delay-Locked Loop)

Background
----------
The FFT circular correlator finds the delay to the nearest INTEGER sample.
At f_adc = 8 kHz and f2 = 4 kHz, one sample = one half-chip = 1/8000 s.
For acoustic ranging (c = 343 m/s) that is:
    1/8000 s × 343 m/s = 42.9 mm range resolution per sample.

Sub-chip methods improve this significantly without increasing hardware cost.

Method 1 — Parabolic interpolation
-----------------------------------
Once the integer peak index k* is found, fit a parabola through the three
points (k*−1, C[k*−1]), (k*, C[k*]), (k*+1, C[k*+1]):

    k_frac  =  k*  +  (C[k*−1] − C[k*+1])
                       ──────────────────────────────
                       2·(C[k*−1] − 2·C[k*] + C[k*+1])

This gives a fractional lag estimate. Works well when the true peak is
smooth (sinc-like or triangular), which is the case for Gold codes.

Method 2 — Early / Late discriminator (DLL)
--------------------------------------------
Generate three local replicas of the Gold code:
  Prompt (P): aligned with current delay estimate k̂
  Early  (E): shifted by +δ chips (arrives "earlier")
  Late   (L): shifted by −δ chips (arrives "later")

Compute correlation energy for each:
  Cp = Σ  received[n] · P[n]
  Ce = Σ  received[n] · E[n]
  Cl = Σ  received[n] · L[n]

Discriminator (normalised dot-product DLL):
  Δ = (Ce² − Cl²) / (Ce² + Cl²)

When Δ > 0 → true peak is earlier than k̂ (decrease k̂)
When Δ < 0 → true peak is later  than k̂ (increase k̂)
When Δ = 0 → locked on correct delay

The gain factor converts Δ to a delay correction in samples.

Outputs
-------
Animation:
  - Sweeps TRUE delays from 0 to code_length at 0.1-sample steps
  - Shows correlation and both fractional-delay estimates vs true delay
  - Saved to outputs/

Static figure:
  - Error comparison: integer vs parabolic vs DLL across all delays
  - Saved to outputs/
"""

import os
import sys
import numpy as np
from numpy.fft import fft, ifft
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.animation as animation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import generate_gold_code, circular_correlate, save_figure

VERSION = "1.0"
SCRIPT  = "sub_chip"


# ─────────────────────────────────────────────────────────────────────────────
# Sub-chip estimation functions
# ─────────────────────────────────────────────────────────────────────────────

def parabolic_interpolation(corr):
    """
    Fractional peak index via parabolic interpolation.

    Fits a parabola through the peak and its two neighbours.
    Returns a float in [0, N) — the sub-sample peak location.

    Parameters
    ----------
    corr : array-like — normalised circular correlation output (length N)

    Returns
    -------
    float — fractional peak index (= fractional delay in samples)
    """
    corr  = np.asarray(corr, float)
    N     = len(corr)
    k     = int(np.argmax(corr))

    # Neighbours (with circular wrap for edge cases)
    y_m = corr[(k - 1) % N]
    y_0 = corr[k]
    y_p = corr[(k + 1) % N]

    denom = y_m - 2 * y_0 + y_p
    if abs(denom) < 1e-12:
        return float(k)   # flat peak — no interpolation possible

    offset = 0.5 * (y_m - y_p) / denom
    # Clamp offset to ±0.5 samples (parabola only valid near peak)
    offset = np.clip(offset, -0.5, 0.5)
    return (k + offset) % N


def _fractional_delay(reference, delay):
    """
    Create a fractionally-delayed replica of `reference` using linear
    interpolation.  Correctly wraps at code boundaries.

    Parameters
    ----------
    reference : (N,) array
    delay     : float — delay in samples (may be fractional)

    Returns
    -------
    (N,) float array — delayed replica
    """
    N = len(reference)
    ref = np.asarray(reference, float)
    # Indices into reference that correspond to output samples
    idx = (np.arange(N, dtype=float) - delay) % N
    i0  = np.floor(idx).astype(int)
    frac = idx - i0
    i1  = (i0 + 1) % N
    return ref[i0] * (1.0 - frac) + ref[i1] * frac


def early_late_discriminator(received, reference, coarse_delay, chip_offset=0.5):
    """
    Early/Late power discriminator for sub-chip delay refinement.

    Generates Early and Late local replicas shifted by ±chip_offset samples
    from the current coarse estimate using fractional (linear-interpolated)
    delay, then computes the normalised discriminator:

        Δ = (‖E‖² − ‖L‖²) / (‖E‖² + ‖L‖²)

    Δ is proportional to the delay error when |error| ≤ chip_offset.

    Note: fractional delay is essential here — integer rounding would make
    the early and late replicas identical when chip_offset < 1 sample,
    collapsing the discriminator to zero regardless of actual delay error.

    Parameters
    ----------
    received    : (N,) array — received signal (ADC samples, bipolar ±1)
    reference   : (N,) array — local Gold code replica (ADC samples, bipolar ±1)
    coarse_delay: float  — current delay estimate in samples
    chip_offset : float  — E/L half-spacing in samples (default 0.5)

    Returns
    -------
    discriminator : float — Δ in range (−1, +1)
                            positive → reduce delay estimate
                            negative → increase delay estimate
    Ce, Cl        : floats — early and late correlation energies
    """
    early_replica = _fractional_delay(reference, coarse_delay + chip_offset)
    late_replica  = _fractional_delay(reference, coarse_delay - chip_offset)

    Ce = float(np.dot(received, early_replica))
    Cl = float(np.dot(received, late_replica))

    Ce2, Cl2 = Ce ** 2, Cl ** 2
    denom = Ce2 + Cl2
    if denom < 1e-12:
        return 0.0, Ce, Cl

    discriminator = (Ce2 - Cl2) / denom
    return discriminator, Ce, Cl


def dll_refine(received, reference, coarse_delay,
               chip_offset=0.5, gain=0.5, n_iter=50, tol=1e-6):
    """
    Iterative DLL tracking loop to refine a coarse delay estimate.

    Starting from `coarse_delay`, applies the Early/Late discriminator
    repeatedly with a proportional gain until convergence.

    Parameters
    ----------
    received     : (N,) array — received signal
    reference    : (N,) array — local Gold code replica (NOT shifted)
    coarse_delay : float — initial delay estimate in samples
    chip_offset  : float — E/L half-spacing in samples
    gain         : float — loop gain (step size) — tune for stability/speed
    n_iter       : int   — maximum iterations
    tol          : float — convergence threshold (samples)

    Returns
    -------
    refined_delay : float — sub-chip delay in samples
    n_iter_done   : int   — iterations performed
    """
    delay = float(coarse_delay)
    N = len(received)

    for i in range(n_iter):
        disc, _, _ = early_late_discriminator(received, reference, delay, chip_offset)
        # Our early replica uses coarse+offset (larger delay = GPS "late").
        # Positive disc → early (larger-lag) is closer to true peak → delay underestimated
        # → increase delay.  So correction = +gain * disc.
        correction = gain * disc
        delay = (delay + correction) % N
        if abs(correction) < tol:
            return delay, i + 1

    return delay, n_iter


# ─────────────────────────────────────────────────────────────────────────────
# Parameters
# ─────────────────────────────────────────────────────────────────────────────

GOLD_LENGTH      = 127
GOLD_ID          = 3
F2               = 4e3          # chip rate [Hz]
F_ADC            = 8e3          # ADC rate  [Hz]
SAMPLES_PER_CHIP = int(F_ADC / F2)   # = 2
CODE_LEN         = GOLD_LENGTH * SAMPLES_PER_CHIP   # = 254 samples

# Sub-chip sweep: step by 0.1 of an ADC sample over one full code period
DELAY_STEP       = 0.1          # samples
TRUE_DELAYS      = np.arange(0, CODE_LEN, DELAY_STEP)

C_SOUND          = 343.0        # m/s
RANGE_PER_SAMPLE = C_SOUND / F_ADC   # metres per sample

EL_CHIP_OFFSET   = 0.5          # Early/Late half-spacing [samples]
DLL_GAIN         = 0.45


# ─────────────────────────────────────────────────────────────────────────────
# Generate reference Gold code
# ─────────────────────────────────────────────────────────────────────────────

chips    = generate_gold_code(GOLD_LENGTH, GOLD_ID)
ref_code = (np.repeat(chips, SAMPLES_PER_CHIP).astype(float) * 2 - 1)


def make_received(true_delay_samples):
    """
    Create a received signal by fractionally delaying the reference code.

    Uses linear interpolation between integer sample positions to achieve
    sub-sample delay accuracy in the simulated received signal.
    """
    N = len(ref_code)
    indices = (np.arange(N) - true_delay_samples) % N
    int_idx = np.floor(indices).astype(int)
    frac    = indices - int_idx
    # Wrap-safe linear interpolation
    next_idx = (int_idx + 1) % N
    return ref_code[int_idx] * (1 - frac) + ref_code[next_idx] * frac


# ─────────────────────────────────────────────────────────────────────────────
# Pre-compute results, figures, and animation  (only when run directly)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    corr_all          = []
    integer_delays    = []
    parabolic_delays  = []
    dll_delays        = []

    print(f"Computing sub-chip estimation for {len(TRUE_DELAYS)} delay steps...")
    for d in TRUE_DELAYS:
        rcv  = make_received(d)
        corr = circular_correlate(rcv, ref_code, normalise=True)
        corr_all.append(corr)

        k_int = int(np.argmax(corr))
        integer_delays.append(float(k_int))

        k_par = parabolic_interpolation(corr)
        parabolic_delays.append(k_par)

        k_dll, _ = dll_refine(rcv, ref_code, coarse_delay=k_int,
                               chip_offset=EL_CHIP_OFFSET, gain=DLL_GAIN)
        dll_delays.append(k_dll)

    integer_delays   = np.array(integer_delays)
    parabolic_delays = np.array(parabolic_delays)
    dll_delays       = np.array(dll_delays)

    def wrap_error(measured, true, N=CODE_LEN):
        e = measured - true
        e[e >  N/2] -= N
        e[e < -N/2] += N
        return e

    int_err  = wrap_error(integer_delays,   TRUE_DELAYS)
    par_err  = wrap_error(parabolic_delays, TRUE_DELAYS)
    dll_err  = wrap_error(dll_delays,       TRUE_DELAYS)

    print(f"  Integer    RMS error: {np.sqrt(np.mean(int_err**2)):.4f} samples"
          f"  = {np.sqrt(np.mean(int_err**2))*RANGE_PER_SAMPLE*1000:.1f} mm")
    print(f"  Parabolic  RMS error: {np.sqrt(np.mean(par_err**2)):.4f} samples"
          f"  = {np.sqrt(np.mean(par_err**2))*RANGE_PER_SAMPLE*1000:.1f} mm")
    print(f"  DLL        RMS error: {np.sqrt(np.mean(dll_err**2)):.4f} samples"
          f"  = {np.sqrt(np.mean(dll_err**2))*RANGE_PER_SAMPLE*1000:.1f} mm")

    # ── Static comparison figure ──────────────────────────────────────────────

    fig_static, axes = plt.subplots(2, 1, figsize=(14, 8))
    fig_static.suptitle(
        f"Sub-Chip Delay Estimation — Gold code {GOLD_LENGTH} chips | "
        f"f_adc={F_ADC/1e3:.0f} kHz | {SAMPLES_PER_CHIP} samp/chip | "
        f"step={DELAY_STEP} samples",
        fontsize=11)

    ax_err = axes[0]
    ax_err.set_title("Delay Error vs True Delay")
    ax_err.plot(TRUE_DELAYS, int_err,  lw=0.8, color="gray",   label="Integer (no interp)")
    ax_err.plot(TRUE_DELAYS, par_err,  lw=1.2, color="cyan",   label="Parabolic interp")
    ax_err.plot(TRUE_DELAYS, dll_err,  lw=1.2, color="orange", label="DLL (E/L)")
    ax_err.axhline(0, color="white", lw=0.5)
    ax_err.set_xlabel("True delay [ADC samples]")
    ax_err.set_ylabel("Error [samples]")
    ax_err.legend(fontsize=9)
    ax_err.grid(True, alpha=0.3)
    ax_err.set_facecolor((0.1, 0.1, 0.1))

    ax_rng = axes[1]
    ax_rng.set_title("Range Error vs True Delay (c = 343 m/s)")
    ax_rng.plot(TRUE_DELAYS, int_err  * RANGE_PER_SAMPLE * 1000,
                lw=0.8, color="gray",   label="Integer")
    ax_rng.plot(TRUE_DELAYS, par_err  * RANGE_PER_SAMPLE * 1000,
                lw=1.2, color="cyan",   label="Parabolic")
    ax_rng.plot(TRUE_DELAYS, dll_err  * RANGE_PER_SAMPLE * 1000,
                lw=1.2, color="orange", label="DLL")
    ax_rng.axhline(0, color="white", lw=0.5)
    ax_rng.set_xlabel("True delay [ADC samples]")
    ax_rng.set_ylabel("Range error [mm]")
    ax_rng.legend(fontsize=9)
    ax_rng.grid(True, alpha=0.3)
    ax_rng.set_facecolor((0.1, 0.1, 0.1))

    fig_static.patch.set_facecolor((0.15, 0.15, 0.15))
    for ax in axes:
        ax.tick_params(colors="gray")
        for spine in ax.spines.values():
            spine.set_edgecolor("gray")
        ax.xaxis.label.set_color("gray")
        ax.yaxis.label.set_color("gray")
        ax.title.set_color("white")

    plt.tight_layout()

    params_static = {
        "gold": GOLD_LENGTH,
        "fadc": int(F_ADC),
        "step": DELAY_STEP,
        "int_rms_mm":  f"{np.sqrt(np.mean(int_err**2))*RANGE_PER_SAMPLE*1000:.1f}",
        "par_rms_mm":  f"{np.sqrt(np.mean(par_err**2))*RANGE_PER_SAMPLE*1000:.1f}",
        "dll_rms_mm":  f"{np.sqrt(np.mean(dll_err**2))*RANGE_PER_SAMPLE*1000:.1f}",
    }
    static_path = save_figure(fig_static, SCRIPT + "_static", VERSION, params_static)
    print(f"Static figure saved: {static_path}")

    # ── Animation ─────────────────────────────────────────────────────────────

    sample_axis = np.arange(CODE_LEN)

    fig_anim = plt.figure(figsize=(16, 9), dpi=100, facecolor=(0.15, 0.15, 0.15))
    fig_anim.suptitle(
        "Sub-Chip Resolution Animation — Parabolic Interp & DLL vs Integer Peak",
        color="white", fontsize=11)

    gs = gridspec.GridSpec(2, 2, figure=fig_anim, hspace=0.4, wspace=0.3)

    ax_corr = fig_anim.add_subplot(gs[0, :])
    ax_acc  = fig_anim.add_subplot(gs[1, 0])
    ax_info = fig_anim.add_subplot(gs[1, 1])

    for ax in [ax_corr, ax_acc, ax_info]:
        ax.set_facecolor((0.1, 0.1, 0.1))
        for spine in ax.spines.values():
            spine.set_edgecolor("gray")
        ax.tick_params(colors="gray")
        ax.xaxis.label.set_color("gray")
        ax.yaxis.label.set_color("gray")
        ax.title.set_color("white")

    ax_corr.set_title("Circular Cross-Correlation")
    ax_corr.set_xlabel("Lag [ADC samples]")
    ax_corr.set_ylabel("Normalised correlation")
    ax_corr.set_xlim(0, CODE_LEN - 1)
    ax_corr.set_ylim(-0.3, 1.05)

    line_corr, = ax_corr.plot(sample_axis, corr_all[0], color="white", lw=1.0, label="Correlation")
    vline_int  = ax_corr.axvline(x=integer_delays[0],   color="gray",   lw=1.5, linestyle="--", label="Integer peak")
    vline_par  = ax_corr.axvline(x=parabolic_delays[0], color="cyan",   lw=1.5, linestyle="-",  label="Parabolic")
    vline_dll  = ax_corr.axvline(x=dll_delays[0],       color="orange", lw=1.5, linestyle="-",  label="DLL")
    vline_true = ax_corr.axvline(x=TRUE_DELAYS[0],      color="lime",   lw=1.0, linestyle=":",  label="True delay")
    ax_corr.legend(loc="upper right", fontsize=8, facecolor=(0.2, 0.2, 0.2), labelcolor="white")

    ax_acc.set_title("Delay Error (accumulated)")
    ax_acc.set_xlabel("True delay [samples]")
    ax_acc.set_ylabel("Error [samples]")
    ax_acc.set_xlim(0, TRUE_DELAYS[-1])
    max_int_err = max(0.6, np.max(np.abs(int_err)) * 1.1)
    ax_acc.set_ylim(-max_int_err, max_int_err)
    ax_acc.axhline(0, color="gray", lw=0.5)

    line_int_err, = ax_acc.plot([], [], color="gray",   lw=0.8, label="Integer")
    line_par_err, = ax_acc.plot([], [], color="cyan",   lw=1.2, label="Parabolic")
    line_dll_err, = ax_acc.plot([], [], color="orange", lw=1.2, label="DLL")
    ax_acc.legend(loc="upper right", fontsize=7, facecolor=(0.2, 0.2, 0.2), labelcolor="white")

    ax_info.set_xticks([]); ax_info.set_yticks([])
    ax_info.set_title("Frame Info")
    ibox = dict(boxstyle="round", fc=(0.05, 0.05, 0.05), ec="gray")
    txt_delay = ax_info.text(0.05, 0.80, "", fontsize=10, color="white",
                              transform=ax_info.transAxes, bbox=ibox)
    txt_est   = ax_info.text(0.05, 0.45, "", fontsize=9,  color="white",
                              transform=ax_info.transAxes, bbox=ibox)
    txt_err   = ax_info.text(0.05, 0.10, "", fontsize=9,  color="white",
                              transform=ax_info.transAxes, bbox=ibox)

    def update(i):
        d = TRUE_DELAYS[i]
        line_corr.set_ydata(corr_all[i])
        vline_int.set_xdata([integer_delays[i],   integer_delays[i]])
        vline_par.set_xdata([parabolic_delays[i], parabolic_delays[i]])
        vline_dll.set_xdata([dll_delays[i],       dll_delays[i]])
        vline_true.set_xdata([d, d])

        line_int_err.set_data(TRUE_DELAYS[:i+1], int_err[:i+1])
        line_par_err.set_data(TRUE_DELAYS[:i+1], par_err[:i+1])
        line_dll_err.set_data(TRUE_DELAYS[:i+1], dll_err[:i+1])

        txt_delay.set_text(
            f"True delay:\n  {d:.2f} samples\n  {d*RANGE_PER_SAMPLE*1000:.1f} mm")
        txt_est.set_text(
            f"Estimated delay:\n  Int:  {integer_delays[i]:.0f}\n"
            f"  Par:  {parabolic_delays[i]:.3f}\n  DLL:  {dll_delays[i]:.3f}")
        txt_err.set_text(
            f"Error [samples]:\n  Int:  {int_err[i]:+.3f}\n"
            f"  Par:  {par_err[i]:+.4f}\n  DLL:  {dll_err[i]:+.4f}")

        return (line_corr, vline_int, vline_par, vline_dll, vline_true,
                line_int_err, line_par_err, line_dll_err,
                txt_delay, txt_est, txt_err)

    ani = animation.FuncAnimation(
        fig_anim, update,
        frames=len(TRUE_DELAYS),
        interval=40,
        blit=True,
        repeat=False,
    )

    from datetime import datetime as _dt
    anim_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "outputs",
        f"sub_chip_anim_v{VERSION}_{_dt.now().strftime('%Y%m%d_%H%M%S')}"
        f"_gold={GOLD_LENGTH}_fadc={int(F_ADC)}.gif"
    )
    print("Saving animation GIF (this may take a moment)...")
    ani.save(anim_path, writer="pillow", fps=25, dpi=80)
    print(f"Animation saved: {anim_path}")
