"""
simulation_2d.py
================
Portfolio demonstration: GPS-style 2-D acoustic pen tracking.

Full signal chain per frame per transmitter
-------------------------------------------
  Gold code  →  BPSK modulate  →  propagation delay  →  AWGN noise
  →  coherent demodulate  →  Butterworth LPF  →  ADC downsample
  →  FFT circular correlation  →  parabolic interpolation
  →  pseudorange reconstruct  →  iterative least-squares position fix

Animation layout (dark-themed, auto-saved to outputs/)
------------------------------------------------------
  Top-left  (large)  : 2-D workspace — TX stations, true path, estimated
                       position trail, live error vector, range arcs
  Top-right (stacked): Gold code chips | BPSK modulated (both static)
                       BPSK + AWGN     | Correlation + parabolic peak
  Bottom    (wide)   : Position error [mm] vs frame  +  live info panel

Usage
-----
  python simulation_2d.py              # saves GIF + PNG to outputs/
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Circle
from matplotlib.animation import FuncAnimation
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import generate_gold_code, circular_correlate, C_SOUND
from sub_chip_resolution import parabolic_interpolation
from navigation_solver import solve_position

SCRIPT  = "simulation_2d"
VERSION = "1.0"
RNG     = np.random.default_rng(42)   # fixed seed → reproducible noise

# ─────────────────────────────────────────────────────────────────────────────
# Simulation Parameters
# ─────────────────────────────────────────────────────────────────────────────

F1         =  40_000   # ultrasonic carrier frequency      [Hz]
F2         =   4_000   # chip rate                         [Hz]
F_ADC      = 500_000   # ADC sample rate  (e.g. TI ADS7866/ADS7950, 500 kSPS)
ANALOG_SR  = 4_000_000 # internal simulation sample rate   [Hz]  (8× F_ADC)
SNR_DB     = 10.0     # signal-to-noise ratio at receiver [dB]
C          = C_SOUND  # speed of sound                    [m/s]

GOLD_LEN   = 63       # code length in chips  (2^6 − 1)
GOLD_IDS   = [5, 21, 47, 13]   # phase-offset identifier per TX

# Derived constants
SPC       = int(F_ADC   / F2)     # ADC samples per chip
CODE_LEN  = GOLD_LEN * SPC        # ADC samples per epoch
APC       = int(ANALOG_SR / F2)   # analog samples per chip
CODE_ANA  = GOLD_LEN * APC        # analog samples per epoch
EPOCH_T   = GOLD_LEN / F2         # epoch duration [s]

# TX station geometry [m]  — equilateral triangle + 1 station below centre
# 4th station improves overdetermination: 4 equations, 3 unknowns (x, y, bias)
TX = np.array([[0.00,  0.00 ],
               [1.00,  0.00 ],
               [0.50,  0.866],
               [0.50, -0.35 ]])   # TX3: below baseline, symmetric
N_TX = len(TX)

# Pen trajectory: Lissajous figure-of-8 centred inside TX triangle
N_FRAMES = 80
_t       = np.linspace(0, 2 * np.pi, N_FRAMES, endpoint=False)
PEN_TRUE = np.column_stack([0.50 + 0.28 * np.sin(_t),
                             0.32 + 0.18 * np.sin(2 * _t)])

TRAIL_LEN = 20   # number of past estimates shown in map trail

# ─────────────────────────────────────────────────────────────────────────────
# Pre-compute reference codes & static signal segments
# ─────────────────────────────────────────────────────────────────────────────

_chips_all = [generate_gold_code(GOLD_LEN, gid) for gid in GOLD_IDS]
REF_ADC    = [(np.repeat(c, SPC).astype(float) * 2 - 1) for c in _chips_all]

_t_ana     = np.arange(CODE_ANA) / ANALOG_SR          # analog time axis [s]
_carrier   = np.sin(2 * np.pi * F1 * _t_ana)
_adc_t     = np.arange(CODE_LEN) / F_ADC              # ADC time axis [s]

N_DISP     = 3 * APC   # analog samples to display in signal panels (3 chips)

# Baseband (no carrier) for each TX — used for ranging calculations
# Each TX has a separate correlator channel; processing them independently
# avoids cross-correlation interference from phase-offset m-sequences.
_bb_all    = [np.repeat(c, APC).astype(float) * 2 - 1 for c in _chips_all]

# Static TX0 BPSK for the "modulated signal" display panel (educational only)
_bpsk0_full = _bb_all[0] * _carrier
BPSK0_DISP  = _bpsk0_full[:N_DISP]


# ─────────────────────────────────────────────────────────────────────────────
# Signal chain functions
# ─────────────────────────────────────────────────────────────────────────────

def _fractional_roll(code_adc, delay_samples):
    """
    Apply a fractional delay to an ADC-rate code via linear interpolation.

    Rolling by a non-integer number of ADC samples places the correlation peak
    at the exact sub-sample location so that parabolic_interpolation sees a
    smooth peak centred on the true delay (rather than ±0.5-sample quantisation
    from integer analog→ADC rounding).
    """
    idx  = (np.arange(CODE_LEN, dtype=float) - delay_samples) % CODE_LEN
    i0   = np.floor(idx).astype(int)
    frac = idx - i0
    i1   = (i0 + 1) % CODE_LEN
    return code_adc[i0] * (1.0 - frac) + code_adc[i1] * frac


def _rx_chain(tx_idx, pen_pos):
    """
    Simulate TX → fractional propagation delay → AWGN → correlate.

    Delay is applied directly at ADC rate using linear interpolation, which:
    1. Avoids carrier-phase cancellation (cos(2πf1τ) factor from np.roll BPSK).
    2. Eliminates the ±0.5-sample chip-alignment quantisation that occurs when
       integer analog delay is divided down to ADC rate.

    Returns
    -------
    adc        : (CODE_LEN,) float — ADC baseband signal
    noisy_disp : (N_DISP,)  float — BPSK + noise for display panel
    corr       : (CODE_LEN,) float — normalised circular correlation
    delay_adc  : float — parabolic sub-chip delay estimate [ADC samples]
    true_delay : float — true delay                        [ADC samples]
    """
    true_range = float(np.linalg.norm(pen_pos - TX[tx_idx]))
    true_delay = (true_range / C * F_ADC) % CODE_LEN   # fractional ADC samples

    # --- fractional delay + noise at ADC rate ---
    adc_rx  = _fractional_roll(REF_ADC[tx_idx], true_delay)
    nse_std = np.sqrt(1.0 / (10 ** (SNR_DB / 10)))   # signal power = 1 for ±1
    adc     = adc_rx + RNG.normal(0.0, nse_std, CODE_LEN)

    # --- BPSK + noise for the display panel (analog rate, TX0 only) ---
    d_ana      = int(true_range / C * ANALOG_SR) % CODE_ANA
    bpsk_src   = _bpsk0_full if tx_idx == 0 else _bb_all[tx_idx] * _carrier
    noisy_bpsk = (np.roll(bpsk_src, d_ana) +
                  RNG.normal(0.0, nse_std, CODE_ANA))[:N_DISP]

    # --- correlate ---
    pk    = np.max(np.abs(adc))
    adc_n = adc / pk if pk > 1e-10 else adc
    corr  = circular_correlate(adc_n, REF_ADC[tx_idx], normalise=True)

    delay_adc = parabolic_interpolation(corr)
    return adc, noisy_bpsk, corr, delay_adc, true_delay


# ─────────────────────────────────────────────────────────────────────────────
# Pre-simulate all frames
# ─────────────────────────────────────────────────────────────────────────────

print(f"Pre-simulating {N_FRAMES} frames  (GOLD_LEN={GOLD_LEN}, "
      f"SNR={SNR_DB:.0f} dB, c={C} m/s) …")

frames = []
priori = np.mean(TX, axis=0)

for fi, pen in enumerate(PEN_TRUE):
    delays_adc = []

    # Process every TX; keep signal data for TX0
    for ti in range(N_TX):
        adc, noisy_disp, corr, d_adc, d_true = _rx_chain(ti, pen)
        delays_adc.append(d_adc)
        if ti == 0:
            tx0_noisy  = noisy_disp
            tx0_corr   = corr
            tx0_delay  = d_adc
            tx0_true_d = d_true

    # Direct range from delay (workspace < 2 m → no integer-epoch ambiguity)
    ranges = np.array(delays_adc) / F_ADC * C

    # Least-squares position fix
    try:
        result  = solve_position(ranges, TX, priori, c=C, mode="2d", tol=1e-9)
        est_pos = result["position"] if result["converged"] else priori.copy()
    except (np.linalg.LinAlgError, ValueError):
        result  = {"converged": False}
        est_pos = priori.copy()
    priori  = est_pos.copy()

    frames.append({
        "pen":       pen,
        "est":       est_pos,
        "error_mm":  np.linalg.norm(est_pos - pen) * 1000,
        "converged": result["converged"],
        "noisy":     tx0_noisy,
        "corr":      tx0_corr,
        "delay_adc": tx0_delay,
        "true_delay":tx0_true_d,
    })

errors = [f["error_mm"] for f in frames]
print(f"  Median error : {np.median(errors):.2f} mm")
print(f"  95th pct     : {np.percentile(errors, 95):.2f} mm")
print(f"  Max error    : {np.max(errors):.2f} mm")

# ─────────────────────────────────────────────────────────────────────────────
# Colour palette (GitHub dark)
# ─────────────────────────────────────────────────────────────────────────────

BG      = "#0d1117"
AX_BG   = "#161b22"
GRID    = "#30363d"
TXT     = "#e6edf3"
BLUE    = "#58a6ff"   # estimated position
GREEN   = "#3fb950"   # true / Gold code
RED     = "#f85149"   # error
YELLOW  = "#d29922"   # TX stations
PURPLE  = "#bc8cff"   # correlation
ORANGE  = "#ffa657"   # BPSK + noise

# ─────────────────────────────────────────────────────────────────────────────
# Figure & axes layout
# ─────────────────────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(18, 10), facecolor=BG)
fig.suptitle(
    f"GPS-Style 2-D Acoustic Pen Tracking  │  "
    f"GOLD_LEN={GOLD_LEN}  ·  f_adc={F_ADC//1000} kHz  ·  "
    f"SNR={SNR_DB:.0f} dB  ·  c={C} m/s  ·  parabolic interpolation",
    color=TXT, fontsize=9, y=0.98)

gs = gridspec.GridSpec(3, 4,
                       figure=fig,
                       height_ratios=[4, 4, 2],
                       width_ratios=[2, 2, 1.5, 1.5],
                       hspace=0.42, wspace=0.38,
                       left=0.05, right=0.97,
                       top=0.94, bottom=0.06)

ax_map   = fig.add_subplot(gs[:2, :2])   # 2-D workspace (large, left)
ax_gold  = fig.add_subplot(gs[0, 2])     # Gold code chips
ax_bpsk  = fig.add_subplot(gs[0, 3])     # BPSK clean
ax_noise = fig.add_subplot(gs[1, 2])     # BPSK + AWGN
ax_corr  = fig.add_subplot(gs[1, 3])     # Circular correlation
ax_err   = fig.add_subplot(gs[2, :3])    # Error time series
ax_info  = fig.add_subplot(gs[2, 3])     # Live info text

for ax in [ax_map, ax_gold, ax_bpsk, ax_noise, ax_corr, ax_err, ax_info]:
    ax.set_facecolor(AX_BG)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID)
    ax.tick_params(colors=TXT, labelsize=7)
    ax.xaxis.label.set_color(TXT)
    ax.yaxis.label.set_color(TXT)
    ax.title.set_color(TXT)
    ax.grid(True, color=GRID, alpha=0.4, lw=0.5)

# ─────────────────────────────────────────────────────────────────────────────
# 2-D Map panel  (static elements drawn once)
# ─────────────────────────────────────────────────────────────────────────────

ax_map.set_title("2-D Workspace — True vs Estimated Position", fontsize=9)
ax_map.set_xlabel("x  [m]", fontsize=8)
ax_map.set_ylabel("y  [m]", fontsize=8)
ax_map.set_xlim(-0.15, 1.15)
ax_map.set_ylim(-0.50, 1.05)
ax_map.set_aspect("equal")

# True trajectory (faint dashed background)
ax_map.plot(PEN_TRUE[:, 0], PEN_TRUE[:, 1], "--",
            color=GREEN, alpha=0.22, lw=1.2, zorder=1)

# TX stations
for i, (px, py) in enumerate(TX):
    ax_map.scatter(px, py, s=200, marker="^", color=YELLOW,
                   zorder=6, edgecolors="white", linewidths=0.8)
    ax_map.text(px + 0.04, py + 0.04, f"TX{i}",
                color=YELLOW, fontsize=8, fontweight="bold", zorder=7)

# Range arcs (one per TX, update radius each frame)
_range_arcs = []
for i in range(N_TX):
    circ = Circle(TX[i], 0.01, fill=False,
                  color=YELLOW, alpha=0.25, lw=0.8, linestyle=":")
    ax_map.add_patch(circ)
    _range_arcs.append(circ)

# Estimated position trail (scatter — updated each frame)
_trail = np.full((TRAIL_LEN, 2), np.nan)
_alphas = np.linspace(0.15, 0.85, TRAIL_LEN)
_trail_scatter = ax_map.scatter([], [], s=15, color=BLUE,
                                 alpha=0.6, zorder=3)

# Current true & estimated positions
_true_dot,  = ax_map.plot([], [], "o", color=GREEN, ms=11, zorder=8,
                           label="True pos",
                           markeredgecolor="white", markeredgewidth=1.0)
_est_dot,   = ax_map.plot([], [], "x", color=BLUE, ms=13, zorder=8,
                           label="Estimated pos",
                           markeredgewidth=2.5)
_err_vec,   = ax_map.plot([], [], "-", color=RED,
                           lw=2.0, alpha=0.9, zorder=4, label="Error vector")

ax_map.legend(loc="upper right", fontsize=7.5,
              facecolor=AX_BG, labelcolor=TXT, edgecolor=GRID)

# ─────────────────────────────────────────────────────────────────────────────
# Gold code panel  (STATIC — drawn once, never updated)
# ─────────────────────────────────────────────────────────────────────────────

N_CHIP_DISP = 31   # display first 31 of 63 chips
_chips0_bip = (_chips_all[0][:N_CHIP_DISP].astype(float) * 2 - 1)

ax_gold.set_title(f"TX0 — Spreading Code  (first {N_CHIP_DISP} of {GOLD_LEN} chips)",
                  fontsize=8)
ax_gold.set_xlabel("Chip index", fontsize=7)
ax_gold.set_xlim(-0.5, N_CHIP_DISP - 0.5)
ax_gold.set_ylim(-1.6, 1.6)
ax_gold.set_yticks([-1, 0, 1])
ax_gold.axhline(0, color=GRID, lw=0.6)

for idx, val in enumerate(_chips0_bip):
    color = GREEN if val > 0 else RED
    ax_gold.bar(idx, val, color=color, alpha=0.8, width=0.85,
                edgecolor="none")
ax_gold.text(0.97, 0.92, f"ID={GOLD_IDS[0]}  len={GOLD_LEN}",
             transform=ax_gold.transAxes, ha="right", va="top",
             color=TXT, fontsize=7)

# ─────────────────────────────────────────────────────────────────────────────
# BPSK panel  (STATIC — same code / carrier every frame)
# ─────────────────────────────────────────────────────────────────────────────

_t_disp_ms = np.arange(N_DISP) / ANALOG_SR * 1000   # [ms]

ax_bpsk.set_title("TX0 — BPSK Modulated  (3 chips)", fontsize=8)
ax_bpsk.set_xlabel("Time  [ms]", fontsize=7)
ax_bpsk.set_xlim(_t_disp_ms[0], _t_disp_ms[-1])
ax_bpsk.set_ylim(-1.4, 1.4)
ax_bpsk.set_yticks([-1, 0, 1])
ax_bpsk.plot(_t_disp_ms, BPSK0_DISP, color=BLUE, lw=0.7, alpha=0.9)
ax_bpsk.text(0.97, 0.92, f"f₁={F1//1000} kHz  f₂={F2//1000} kHz",
             transform=ax_bpsk.transAxes, ha="right", va="top",
             color=TXT, fontsize=7)

# ─────────────────────────────────────────────────────────────────────────────
# BPSK + AWGN panel  (DYNAMIC)
# ─────────────────────────────────────────────────────────────────────────────

ax_noise.set_title(f"TX0 — Received Signal + AWGN  (SNR = {SNR_DB:.0f} dB)",
                   fontsize=8)
ax_noise.set_xlabel("Time  [ms]", fontsize=7)
ax_noise.set_xlim(_t_disp_ms[0], _t_disp_ms[-1])
ax_noise.set_ylim(-3.5, 3.5)

_noise_line, = ax_noise.plot(_t_disp_ms, np.zeros(N_DISP),
                              color=ORANGE, lw=0.6, alpha=0.9)

# ─────────────────────────────────────────────────────────────────────────────
# Correlation panel  (DYNAMIC)
# ─────────────────────────────────────────────────────────────────────────────

_lag_ax = np.arange(CODE_LEN)

ax_corr.set_title("TX0 — Circular Correlation", fontsize=8)
ax_corr.set_xlabel("Lag  [ADC samples]", fontsize=7)
ax_corr.set_ylabel("Normalised", fontsize=7)
ax_corr.set_xlim(0, CODE_LEN - 1)
ax_corr.set_ylim(-0.25, 1.1)
ax_corr.axhline(0, color=GRID, lw=0.5)

_corr_line, = ax_corr.plot(_lag_ax, np.zeros(CODE_LEN),
                            color=PURPLE, lw=0.9)
_par_vline  = ax_corr.axvline(0, color=BLUE,  lw=1.8, ls="--",
                               alpha=0.9, label="Parabolic")
_true_vline = ax_corr.axvline(0, color=GREEN, lw=1.2, ls=":",
                               alpha=0.8, label="True delay")
ax_corr.legend(loc="upper right", fontsize=6,
               facecolor=AX_BG, labelcolor=TXT, edgecolor=GRID)

# ─────────────────────────────────────────────────────────────────────────────
# Error time-series panel  (DYNAMIC)
# ─────────────────────────────────────────────────────────────────────────────

ax_err.set_title("Position Error  [mm]  vs  Frame", fontsize=8)
ax_err.set_xlabel("Frame", fontsize=7)
ax_err.set_ylabel("Error  [mm]", fontsize=7)
ax_err.set_xlim(0, N_FRAMES - 1)
_err_ymax = max(errors) * 1.35 + 2.0
ax_err.set_ylim(0, _err_ymax)

_mean_err = np.mean(errors)
ax_err.axhline(_mean_err, color=RED, lw=0.9, ls="--", alpha=0.5)
ax_err.text(N_FRAMES * 0.01, _mean_err + _err_ymax * 0.03,
            f"mean {_mean_err:.1f} mm",
            color=RED, fontsize=6.5, alpha=0.7)

_err_history, = ax_err.plot([], [], color=RED,   lw=1.2)
_err_cur_dot, = ax_err.plot([], [], "o",  color=BLUE, ms=5, zorder=5)

# ─────────────────────────────────────────────────────────────────────────────
# Info panel  (DYNAMIC)
# ─────────────────────────────────────────────────────────────────────────────

ax_info.set_xticks([]); ax_info.set_yticks([])
ax_info.set_title("Live Stats", fontsize=8)
_ibox = dict(boxstyle="round,pad=0.5", fc=AX_BG, ec=GRID, alpha=0.95)
_info_txt = ax_info.text(0.07, 0.92, "", fontsize=7.5, color=TXT,
                          transform=ax_info.transAxes,
                          va="top", family="monospace", bbox=_ibox)

# ─────────────────────────────────────────────────────────────────────────────
# Animation update  (called once per frame)
# ─────────────────────────────────────────────────────────────────────────────

def _update(fi):
    f   = frames[fi]
    pen = f["pen"]
    est = f["est"]

    # ── Map ──────────────────────────────────────────────────────────────────
    # Update range arcs to true TX→pen distances
    for i, arc in enumerate(_range_arcs):
        arc.set_radius(np.linalg.norm(pen - TX[i]))

    # Shift trail buffer and add new estimate
    _trail[:-1] = _trail[1:]
    _trail[-1]  = est
    valid = ~np.any(np.isnan(_trail), axis=1)
    if valid.any():
        _trail_scatter.set_offsets(_trail[valid])
        _trail_scatter.set_sizes(np.linspace(6, 22, valid.sum()))

    _true_dot.set_data([pen[0]], [pen[1]])
    _est_dot.set_data([est[0]], [est[1]])
    _err_vec.set_data([pen[0], est[0]], [pen[1], est[1]])

    # ── BPSK + noise ─────────────────────────────────────────────────────────
    _noise_line.set_ydata(f["noisy"])

    # ── Correlation ──────────────────────────────────────────────────────────
    _corr_line.set_ydata(f["corr"])
    _par_vline.set_xdata([f["delay_adc"],  f["delay_adc"]])
    _true_vline.set_xdata([f["true_delay"], f["true_delay"]])

    # ── Error history ─────────────────────────────────────────────────────────
    _err_history.set_data(np.arange(fi + 1),
                          [frames[i]["error_mm"] for i in range(fi + 1)])
    _err_cur_dot.set_data([fi], [f["error_mm"]])

    # ── Info text ─────────────────────────────────────────────────────────────
    _info_txt.set_text(
        f"Frame    : {fi + 1:3d} / {N_FRAMES}\n"
        f"\n"
        f"True pos :\n"
        f"  x = {pen[0]:.4f} m\n"
        f"  y = {pen[1]:.4f} m\n"
        f"\n"
        f"Estimated:\n"
        f"  x = {est[0]:.4f} m\n"
        f"  y = {est[1]:.4f} m\n"
        f"\n"
        f"Error    : {f['error_mm']:6.2f} mm\n"
        f"Converged: {'✓' if f['converged'] else '✗'}\n"
        f"\n"
        f"SNR      : {SNR_DB:.0f} dB\n"
        f"Gain     : {10 * np.log10(GOLD_LEN):.1f} dB"
    )

    return (_trail_scatter, _true_dot, _est_dot, _err_vec,
            _noise_line,
            _corr_line, _par_vline, _true_vline,
            _err_history, _err_cur_dot,
            _info_txt,
            *_range_arcs)


# ─────────────────────────────────────────────────────────────────────────────
# Build & save animation
# ─────────────────────────────────────────────────────────────────────────────

ani = FuncAnimation(fig, _update, frames=N_FRAMES,
                    interval=120, blit=False, repeat=True)

_outputs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(_outputs, exist_ok=True)
_stamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
_params  = (f"gl{GOLD_LEN}_snr{int(SNR_DB)}dB_"
            f"fadc{F_ADC//1000}kHz_{N_FRAMES}fr")

_gif_path = os.path.join(_outputs,
    f"{SCRIPT}_v{VERSION}_{_stamp}_{_params}.gif")
_png_path = os.path.join(_outputs,
    f"{SCRIPT}_v{VERSION}_{_stamp}_{_params}_preview.png")

print("Saving animation GIF …")
ani.save(_gif_path, writer="pillow", fps=12, dpi=90)
print(f"  -> {_gif_path}")

# Save a static preview at the midpoint frame
_update(N_FRAMES // 2)
fig.savefig(_png_path, dpi=130, bbox_inches="tight", facecolor=BG)
print(f"  -> {_png_path}")
print("Done.")
