"""
signal_chain_detail.py
======================
Step-by-step signal chain analysis for GPS-style 2-D acoustic pen tracking.

A single fixed pen position is processed through the full signal chain and
every intermediate signal is plotted.  Two parallel paths are compared:

  CLEAN  — no AWGN  (ideal baseline, shows algorithmic limits)
  NOISY  — AWGN at SNR = 10 dB per transmitter  (realistic system)

Signal chain overview
---------------------
  1. Each TX generates a unique Gold spreading code (±1 chips at chip rate F2)
  2. BPSK modulation: code × carrier at F1  [displayed; not used for ranging]
  3. Propagation: time-delay of the baseband code by the true range / c
  4. At receiver: sum of all 3 TX signals arrives simultaneously (CDMA)
  5. Noise added: AWGN scaled to SNR_DB per TX
  6. Ranging: downsample combined baseband to F_ADC; correlate with each
     reference code; parabolic sub-chip interpolation on peak
  7. Position: iterative least-squares with 3 range measurements

Note on BPSK vs baseband
------------------------
  Rolling the BPSK waveform to simulate delay produces a carrier phase shift
  phi = 2*pi*f1*tau that scales the demodulated amplitude by cos(phi).  For
  arbitrary delays this factor can be near zero (signal cancelled) or negative
  (peak inverted), making peak-finding unreliable.  A real receiver uses a
  carrier-tracking PLL to maintain phase coherence.  Here we simulate the
  equivalent result: work at baseband after perfect coherent demodulation.
  The BPSK waveform is shown in panels B/C purely for educational display.

Layout (top to bottom)
----------------------
  A  Workspace geometry  |  System parameters  |  True range / delay table
  B  Gold code chips per TX  |  BPSK analogue signal (TX0)
  C  Combined received signal: BPSK (display) and baseband (correlator input)
  D  Per-TX circular correlations — CLEAN row
  E  Per-TX circular correlations — NOISY row
  F  Position solver convergence  |  Final position map
  G  Range error comparison  |  Numerical summary

Usage
-----
  python signal_chain_detail.py        # saves PNG to outputs/
"""

import os
import sys
import numpy as np
from scipy import signal as sp_signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import generate_gold_code, circular_correlate, C_SOUND
from sub_chip_resolution import parabolic_interpolation
from navigation_solver import solve_position

SCRIPT  = "signal_chain_detail"
VERSION = "1.0"
RNG     = np.random.default_rng(7)      # fixed seed -> reproducible

# =============================================================================
# Simulation parameters
# =============================================================================

F1        =  40_000    # carrier frequency      [Hz]
F2        =   4_000    # chip rate              [Hz]
F_ADC     = 500_000    # ADC sample rate  (e.g. TI ADS7866/ADS7950, 500 kSPS)
ANALOG_SR = 4_000_000  # internal analogue rate [Hz]  (8× F_ADC)
SNR_DB    = 10.0      # per-TX SNR             [dB]
C         = C_SOUND   # speed of sound         [m/s]

GOLD_LEN  = 63        # code length (2^6 - 1)
GOLD_IDS  = [5, 21, 47]

SPC       = int(F_ADC   / F2)    # ADC samples per chip       =   2
CODE_LEN  = GOLD_LEN * SPC       # ADC samples per epoch      = 126
APC       = int(ANALOG_SR / F2)  # analogue samples per chip  = 100
CODE_ANA  = GOLD_LEN * APC       # analogue samples per epoch = 6300
EPOCH_T   = GOLD_LEN / F2        # epoch duration             = 15.75 ms

TX = np.array([[0.00,  0.00 ],
               [1.00,  0.00 ],
               [0.50,  0.866]])
N_TX     = len(TX)

PEN_POS  = np.array([0.52, 0.38])    # fixed pen position

# True ranges and delays
TRUE_RANGES     = np.array([np.linalg.norm(PEN_POS - TX[i]) for i in range(N_TX)])
TRUE_DELAYS_ANA = (TRUE_RANGES / C * ANALOG_SR) % CODE_ANA   # analogue samples
TRUE_DELAYS_ADC = (TRUE_RANGES / C * F_ADC) % CODE_LEN       # ADC samples (frac)

# =============================================================================
# Signal construction
# =============================================================================

_chips_all = [generate_gold_code(GOLD_LEN, gid) for gid in GOLD_IDS]
_t_ana     = np.arange(CODE_ANA) / ANALOG_SR          # analogue time axis [s]
_carrier   = np.sin(2 * np.pi * F1 * _t_ana)
_adc_t     = np.arange(CODE_LEN) / F_ADC              # ADC time axis [s]
REF_ADC    = [np.repeat(c, SPC).astype(float) * 2 - 1 for c in _chips_all]

# ---------- baseband signals (used for all ranging calculations) -------------
# Bipolar NRZ at ANALOG_SR: ±1 chip pulses, no carrier.
# Each TX is processed by its own dedicated correlator channel — avoids the
# cross-correlation peaks that arise when phase-offset m-sequences are summed
# (their cross-correlation has a peak equal to the autocorrelation peak at the
# inter-code phase offset lag, making the combined correlator ambiguous).
_bb_all = [np.repeat(_chips_all[i], APC).astype(float) * 2 - 1
           for i in range(N_TX)]

# ---------- fractional ADC-rate delay (used for ranging) --------------------
# Apply exact fractional delay directly at ADC rate using linear interpolation.
# This eliminates the ±0.5-sample quantisation from integer analog→ADC rounding
# and places the correlation peak at the correct sub-sample location for
# parabolic interpolation to work accurately.

def _frac_delay_adc(tx_idx, delay_samples):
    """Return ADC-rate code fractionally delayed by `delay_samples`."""
    ref = REF_ADC[tx_idx]
    idx  = (np.arange(CODE_LEN, dtype=float) - delay_samples) % CODE_LEN
    i0   = np.floor(idx).astype(int)
    frac = idx - i0
    i1   = (i0 + 1) % CODE_LEN
    return ref[i0] * (1.0 - frac) + ref[i1] * frac

_nse_std = np.sqrt(1.0 / (10 ** (SNR_DB / 10)))   # signal power = 1 for ±1

_adc_clean = [_frac_delay_adc(i, TRUE_DELAYS_ADC[i]) for i in range(N_TX)]
_adc_noisy = [_adc_clean[i] + RNG.normal(0, _nse_std, CODE_LEN)
              for i in range(N_TX)]

# ---------- analogue-rate signals (display panels only) ----------------------
_bb_delayed   = [np.roll(_bb_all[i], int(TRUE_DELAYS_ANA[i])) for i in range(N_TX)]
_bpsk_all     = [_bb_all[i] * _carrier for i in range(N_TX)]
_bpsk_delayed = [np.roll(_bpsk_all[i], int(TRUE_DELAYS_ANA[i])) for i in range(N_TX)]

_combined_noise_ana = RNG.normal(0, _nse_std, CODE_ANA)
_rx_bpsk_clean      = sum(_bpsk_delayed)
_rx_bpsk_noisy      = _rx_bpsk_clean + _combined_noise_ana
_rx_bb_clean        = sum(_bb_delayed)
_rx_bb_noisy        = _rx_bb_clean + _combined_noise_ana


def _correlate(adc_sig, tx_idx):
    """Circular-correlate an ADC-rate signal with the TX reference."""
    pk    = np.max(np.abs(adc_sig))
    adc_n = adc_sig / pk if pk > 1e-10 else adc_sig
    corr  = circular_correlate(adc_n, REF_ADC[tx_idx], normalise=True)
    return corr, parabolic_interpolation(corr), adc_sig


# =============================================================================
# Run both signal chains
# =============================================================================

print(f"Signal chain analysis  |  PEN_POS={PEN_POS}  |  SNR={SNR_DB:.0f} dB")

corrs_clean, delays_clean, adcs_clean = [], [], []
corrs_noisy, delays_noisy, adcs_noisy = [], [], []

for ti in range(N_TX):
    co, de, ad = _correlate(_adc_clean[ti], ti)
    corrs_clean.append(co);  delays_clean.append(de);  adcs_clean.append(ad)
    co, de, ad = _correlate(_adc_noisy[ti], ti)
    corrs_noisy.append(co);  delays_noisy.append(de);  adcs_noisy.append(ad)

ranges_clean = np.array(delays_clean) / F_ADC * C
ranges_noisy = np.array(delays_noisy) / F_ADC * C

range_err_clean_mm = (ranges_clean - TRUE_RANGES) * 1000
range_err_noisy_mm = (ranges_noisy - TRUE_RANGES) * 1000

priori = np.mean(TX, axis=0)

try:
    res_clean = solve_position(ranges_clean, TX, priori, c=C, mode="2d",
                               tol=1e-12, max_iter=50)
except (np.linalg.LinAlgError, ValueError):
    res_clean = {"converged": False, "position": priori.copy(),
                 "state_history": [priori], "residual_norm_history": [0],
                 "iterations": 0}

try:
    res_noisy = solve_position(ranges_noisy, TX, priori, c=C, mode="2d",
                               tol=1e-9, max_iter=50)
except (np.linalg.LinAlgError, ValueError):
    res_noisy = {"converged": False, "position": priori.copy(),
                 "state_history": [priori], "residual_norm_history": [0],
                 "iterations": 0}

pos_clean    = res_clean["position"]
pos_noisy    = res_noisy["position"]
err_clean_mm = np.linalg.norm(pos_clean - PEN_POS) * 1000
err_noisy_mm = np.linalg.norm(pos_noisy - PEN_POS) * 1000

print(f"  True delays [ADC]:     {TRUE_DELAYS_ADC}")
print(f"  Clean delays [ADC]:    {np.array(delays_clean)}")
print(f"  Noisy delays [ADC]:    {np.array(delays_noisy)}")
print(f"  Range errors clean [mm]: {range_err_clean_mm}")
print(f"  Range errors noisy [mm]: {range_err_noisy_mm}")
print(f"  Position error CLEAN:  {err_clean_mm:.4f} mm")
print(f"  Position error NOISY:  {err_noisy_mm:.3f} mm")

# =============================================================================
# Colour palette (GitHub dark)
# =============================================================================

BG     = "#0d1117"
AX_BG  = "#161b22"
GRID   = "#30363d"
TXT    = "#e6edf3"
BLUE   = "#58a6ff"
GREEN  = "#3fb950"
RED    = "#f85149"
YELLOW = "#d29922"
PURPLE = "#bc8cff"
ORANGE = "#ffa657"
TEAL   = "#39d353"
DIM    = "#484f58"

TX_COLORS = [YELLOW, TEAL, PURPLE]

# =============================================================================
# Figure & gridspec
# =============================================================================

fig = plt.figure(figsize=(20, 28), facecolor=BG)
fig.suptitle(
    "GPS-Style 2-D Acoustic Pen Tracking  —  Detailed Signal Chain Analysis  |  "
    f"GOLD_LEN={GOLD_LEN}  f_carrier={F1//1000} kHz  "
    f"f_chip={F2//1000} kHz  f_adc={F_ADC//1000} kHz  SNR={SNR_DB:.0f} dB",
    color=TXT, fontsize=10, y=0.993)

gs = gridspec.GridSpec(
    7, 4,
    figure=fig,
    height_ratios=[2.4, 1.25, 1.35, 1.35, 1.35, 2.2, 1.8],
    width_ratios=[1, 1, 1, 1],
    hspace=0.50, wspace=0.38,
    left=0.05, right=0.97,
    top=0.975, bottom=0.04
)


def _style(ax, title="", xlabel="", ylabel="", fontsize=7.5):
    ax.set_facecolor(AX_BG)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID)
    ax.tick_params(colors=TXT, labelsize=6.5)
    ax.xaxis.label.set_color(TXT)
    ax.yaxis.label.set_color(TXT)
    ax.title.set_color(TXT)
    ax.grid(True, color=GRID, alpha=0.4, lw=0.4)
    if title:   ax.set_title(title,   fontsize=fontsize, color=TXT)
    if xlabel:  ax.set_xlabel(xlabel, fontsize=6.5)
    if ylabel:  ax.set_ylabel(ylabel, fontsize=6.5)


# Create axes
ax_map   = fig.add_subplot(gs[0, 0:2])
ax_param = fig.add_subplot(gs[0, 2])
ax_rtbl  = fig.add_subplot(gs[0, 3])

ax_gold  = [fig.add_subplot(gs[1, i]) for i in range(3)]
ax_bpsk  = fig.add_subplot(gs[1, 3])

ax_rx_bpsk  = fig.add_subplot(gs[2, 0:2])
ax_rx_bb    = fig.add_subplot(gs[2, 2:4])

ax_corr_clean = [fig.add_subplot(gs[3, i]) for i in range(3)]
ax_derr_clean  = fig.add_subplot(gs[3, 3])

ax_corr_noisy = [fig.add_subplot(gs[4, i]) for i in range(3)]
ax_derr_noisy  = fig.add_subplot(gs[4, 3])

ax_conv   = fig.add_subplot(gs[5, 0:2])
ax_posmap = fig.add_subplot(gs[5, 2:4])

ax_rerr  = fig.add_subplot(gs[6, 0:2])
ax_summ  = fig.add_subplot(gs[6, 2:4])

# =============================================================================
# A — Workspace geometry
# =============================================================================

_style(ax_map, title="A  Workspace Geometry — True Ranges & Propagation Delays",
       fontsize=8)
ax_map.set_xlabel("x  [m]", fontsize=7)
ax_map.set_ylabel("y  [m]", fontsize=7)
ax_map.set_xlim(-0.18, 1.18)
ax_map.set_ylim(-0.22, 1.05)
ax_map.set_aspect("equal")

for i, (px, py) in enumerate(TX):
    arc = plt.Circle(TX[i], TRUE_RANGES[i], fill=False,
                     color=TX_COLORS[i], alpha=0.28, lw=1.0, ls="--")
    ax_map.add_patch(arc)
    ax_map.scatter(px, py, s=220, marker="^", color=TX_COLORS[i],
                   zorder=6, edgecolors="white", linewidths=0.8)
    ax_map.text(px + 0.04, py + 0.04, f"TX{i}", color=TX_COLORS[i],
                fontsize=9, fontweight="bold", zorder=7)
    ax_map.plot([px, PEN_POS[0]], [py, PEN_POS[1]],
                ls=":", color=TX_COLORS[i], alpha=0.55, lw=1.0, zorder=2)
    mx, my = (px + PEN_POS[0]) / 2, (py + PEN_POS[1]) / 2
    ax_map.text(mx, my,
                f"{TRUE_RANGES[i]*100:.1f} cm\n{TRUE_DELAYS_ADC[i]:.2f} smp",
                color=TX_COLORS[i], fontsize=6.5, ha="center",
                bbox=dict(fc=AX_BG, ec="none", alpha=0.75, pad=1))

ax_map.scatter(*PEN_POS, s=180, color=GREEN, zorder=8,
               marker="o", edgecolors="white", linewidths=1.2)
ax_map.text(PEN_POS[0] + 0.05, PEN_POS[1] + 0.03,
            f"Pen  ({PEN_POS[0]:.2f}, {PEN_POS[1]:.2f}) m",
            color=GREEN, fontsize=8, zorder=9)

# =============================================================================
# A — System parameters
# =============================================================================

_style(ax_param, title="A  System Parameters")
ax_param.set_xticks([]); ax_param.set_yticks([]); ax_param.grid(False)

proc_gain_db = 10 * np.log10(GOLD_LEN)
range_res_mm = (C / F_ADC) * 1000

params_txt = (
    f"Carrier   f1 = {F1//1000} kHz\n"
    f"Chip rate f2 = {F2//1000} kHz\n"
    f"ADC rate     = {F_ADC//1000} kHz\n"
    f"Analogue SR  = {ANALOG_SR//1000} kHz\n\n"
    f"Code length  = {GOLD_LEN} chips\n"
    f"Epoch length = {EPOCH_T*1000:.2f} ms\n"
    f"ADC smp/chip = {SPC}\n"
    f"ADC smp/epoch= {CODE_LEN}\n\n"
    f"Range res.   = {range_res_mm:.1f} mm/smp\n"
    f"Proc. gain   = {proc_gain_db:.1f} dB\n"
    f"SNR in       = {SNR_DB:.0f} dB\n"
    f"SNR eff.     = {SNR_DB + proc_gain_db:.1f} dB\n\n"
    f"Speed sound  = {C:.0f} m/s\n\n"
    f"Note: each TX has a dedicated\n"
    f"correlator channel (per-TX\n"
    f"baseband processing). BPSK\n"
    f"shown in B/C for illustration.\n"
    f"Combined display in C shows\n"
    f"the CDMA signal at the sensor."
)
ax_param.text(0.07, 0.96, params_txt, transform=ax_param.transAxes,
              va="top", fontsize=7.5, color=TXT, family="monospace",
              bbox=dict(boxstyle="round,pad=0.5", fc=AX_BG, ec=GRID, alpha=0.9))

# =============================================================================
# A — True range / delay table
# =============================================================================

_style(ax_rtbl, title="A  True Ranges & Delays")
ax_rtbl.set_xticks([]); ax_rtbl.set_yticks([]); ax_rtbl.grid(False)

lines = [
    "TX  Range [cm]  Delay[smp]  [mm]",
    "-" * 34,
]
for i in range(N_TX):
    lines.append(
        f" {i}    {TRUE_RANGES[i]*100:6.3f}    "
        f"{TRUE_DELAYS_ADC[i]:7.4f}  "
        f"{TRUE_RANGES[i]*1000:7.2f}"
    )
lines += [
    "",
    f"ADC sample = {range_res_mm:.2f} mm",
    f"0.5 sample = {range_res_mm/2:.2f} mm",
    "",
    "Parabolic interp reduces",
    "delay error well below",
    "0.5 samples (<<21 mm).",
    "",
    f"Pen  x={PEN_POS[0]:.3f}  y={PEN_POS[1]:.3f} m",
]
ax_rtbl.text(0.05, 0.96, "\n".join(lines), transform=ax_rtbl.transAxes,
             va="top", fontsize=7.5, color=TXT, family="monospace",
             bbox=dict(boxstyle="round,pad=0.5", fc=AX_BG, ec=GRID, alpha=0.9))

# =============================================================================
# B — Gold codes per TX
# =============================================================================

N_CHIP_DISP = 31
for i in range(N_TX):
    ax = ax_gold[i]
    _style(ax, title=f"B  TX{i} Gold Code  (ID={GOLD_IDS[i]}, "
                     f"first {N_CHIP_DISP}/{GOLD_LEN} chips)")
    ax.set_xlim(-0.5, N_CHIP_DISP - 0.5)
    ax.set_ylim(-1.6, 1.6)
    ax.set_yticks([-1, 1])
    ax.set_xlabel("Chip index", fontsize=6.5)
    ax.axhline(0, color=GRID, lw=0.5)
    chips_bip = (_chips_all[i][:N_CHIP_DISP].astype(float) * 2 - 1)
    for idx, val in enumerate(chips_bip):
        ax.bar(idx, val,
               color=TX_COLORS[i] if val > 0 else DIM,
               alpha=0.85, width=0.88, edgecolor="none")

# =============================================================================
# B — BPSK analogue signal (TX0, first 5 chips)
# =============================================================================

N_CHIP_ANA = 5
N_ANA_DISP = N_CHIP_ANA * APC
_t_disp_ms = np.arange(N_ANA_DISP) / ANALOG_SR * 1000  # [ms]

_style(ax_bpsk, title=f"B  TX0 BPSK Modulated  ({N_CHIP_ANA} chips @ {ANALOG_SR//1000} kHz)")
ax_bpsk.set_xlabel("Time  [ms]", fontsize=6.5)
ax_bpsk.set_xlim(_t_disp_ms[0], _t_disp_ms[-1])
ax_bpsk.set_ylim(-1.4, 1.4)
ax_bpsk.set_yticks([-1, 0, 1])
ax_bpsk.plot(_t_disp_ms, _bpsk_all[0][:N_ANA_DISP],
             color=TX_COLORS[0], lw=0.65, alpha=0.9)
for ci in range(1, N_CHIP_ANA):
    ax_bpsk.axvline(ci / F2 * 1000, color=GRID, lw=0.6, ls="--")
ax_bpsk.text(0.98, 0.94, f"f1={F1//1000} kHz  f2={F2//1000} kHz",
             transform=ax_bpsk.transAxes, ha="right", va="top",
             color=TXT, fontsize=7)

# =============================================================================
# C — Received signals: BPSK display and baseband (correlator input)
# =============================================================================

def _plot_combined(ax, sig_full, tx_sig_list, title, color, label_suffix):
    _style(ax, title=title)
    ax.set_xlabel("Time  [ms]", fontsize=6.5)
    ax.set_xlim(_t_disp_ms[0], _t_disp_ms[-1])
    # Individual TX signals as faint underlays
    for i in range(N_TX):
        ax.plot(_t_disp_ms, tx_sig_list[i][:N_ANA_DISP],
                color=TX_COLORS[i], lw=0.55, alpha=0.28, zorder=1)
    # Combined signal
    ax.plot(_t_disp_ms, sig_full[:N_ANA_DISP],
            color=color, lw=0.75, alpha=0.9, zorder=3)
    ymax = np.max(np.abs(sig_full[:N_ANA_DISP])) * 1.3 + 0.2
    ax.set_ylim(-ymax, ymax)
    handles = [Line2D([0], [0], color=TX_COLORS[i], lw=1.5, alpha=0.45,
                      label=f"TX{i} {label_suffix}") for i in range(N_TX)]
    handles.append(Line2D([0], [0], color=color, lw=1.5, label="Combined"))
    ax.legend(handles=handles, fontsize=6, loc="upper right",
              facecolor=AX_BG, labelcolor=TXT, edgecolor=GRID)

_plot_combined(ax_rx_bpsk, _rx_bpsk_noisy, _bpsk_delayed,
               f"C  BPSK Received Signal  (SNR={SNR_DB:.0f} dB per TX — "
               f"what the microphone hears)",
               ORANGE, "BPSK delayed")

_plot_combined(ax_rx_bb, _rx_bb_noisy, _bb_delayed,
               "C  Baseband Received Signal  "
               "(post-demodulation correlator input — CLEAN + NOISY overlay)",
               BLUE, "baseband delayed")
# Also overlay clean on baseband panel
ax_rx_bb.plot(_t_disp_ms, _rx_bb_clean[:N_ANA_DISP],
              color=GREEN, lw=0.6, alpha=0.5, zorder=2)
ax_rx_bb.text(0.02, 0.94, "green=clean", transform=ax_rx_bb.transAxes,
              va="top", fontsize=6.5, color=GREEN, alpha=0.8)

# =============================================================================
# D / E — Per-TX correlations
# =============================================================================

_lag_ax = np.arange(CODE_LEN)


def _plot_corr(ax, corr, delay_est, true_delay, tx_idx, row_label, label):
    col = TX_COLORS[tx_idx]
    _style(ax, title=f"{row_label}  TX{tx_idx} Correlation  ({label})")
    ax.set_xlabel("Lag  [ADC samples]", fontsize=6.5)
    ax.set_ylabel("Norm. corr.", fontsize=6.5)
    ax.set_xlim(0, CODE_LEN - 1)
    ax.set_ylim(-0.35, 1.15)
    ax.axhline(0, color=GRID, lw=0.4)
    ax.plot(_lag_ax, corr, color=col, lw=0.8, alpha=0.9)
    ax.axvline(true_delay, color=GREEN, lw=1.4, ls=":",
               label=f"True  {true_delay:.2f}")
    ax.axvline(delay_est,  color=BLUE,  lw=1.4, ls="--",
               label=f"Est   {delay_est:.2f}")
    err_smp = delay_est - true_delay
    err_mm  = err_smp / F_ADC * C * 1000
    col_e   = GREEN if abs(err_mm) < 5 else (YELLOW if abs(err_mm) < 20 else RED)
    ax.text(0.97, 0.95, f"err = {err_mm:+.2f} mm",
            transform=ax.transAxes, ha="right", va="top",
            color=col_e, fontsize=7, family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", fc=AX_BG, ec=col_e, alpha=0.85))
    ax.legend(fontsize=6, loc="upper left",
              facecolor=AX_BG, labelcolor=TXT, edgecolor=GRID)


for i in range(N_TX):
    _plot_corr(ax_corr_clean[i], corrs_clean[i], delays_clean[i],
               TRUE_DELAYS_ADC[i], i, "D", "CLEAN")
    _plot_corr(ax_corr_noisy[i], corrs_noisy[i], delays_noisy[i],
               TRUE_DELAYS_ADC[i], i, "E", "NOISY")

# =============================================================================
# D / E — Delay error bar charts
# =============================================================================

def _plot_derr(ax, errs_mm, true_d, est_d, label, row_label):
    _style(ax, title=f"{row_label}  Delay Errors  ({label})")
    ax.set_ylabel("Range error  [mm]", fontsize=6.5)
    ax.axhline(0, color=TXT, lw=0.6)
    x = np.arange(N_TX)
    bars = ax.bar(x, errs_mm, color=[TX_COLORS[i] for i in range(N_TX)],
                  alpha=0.85, width=0.55, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"TX{i}\nT={true_d[i]:.2f}\nE={est_d[i]:.2f}" for i in range(N_TX)],
        fontsize=6)
    ymax = max(np.max(np.abs(errs_mm)) * 1.5, 3)
    ax.set_ylim(-ymax, ymax)
    for bar, val in zip(bars, errs_mm):
        ax.text(bar.get_x() + bar.get_width() / 2,
                val + np.sign(val) * ymax * 0.06,
                f"{val:+.2f}", ha="center", fontsize=7, color=TXT)
    _hres = C / F_ADC * 1000 / 2
    ax.axhline( _hres, color=DIM, lw=0.8, ls="--", alpha=0.7,
                label=f"+-0.5 smp")
    ax.axhline(-_hres, color=DIM, lw=0.8, ls="--", alpha=0.7)
    ax.legend(fontsize=6.5, facecolor=AX_BG, labelcolor=TXT, edgecolor=GRID)


_plot_derr(ax_derr_clean, range_err_clean_mm, TRUE_DELAYS_ADC, delays_clean,
           "CLEAN", "D")
_plot_derr(ax_derr_noisy, range_err_noisy_mm, TRUE_DELAYS_ADC, delays_noisy,
           "NOISY", "E")

# =============================================================================
# F — Solver convergence
# =============================================================================

_style(ax_conv,
       title="F  Least-Squares Solver  —  Residual Norm vs Iteration",
       fontsize=8)
ax_conv.set_xlabel("Iteration", fontsize=7)
ax_conv.set_ylabel("||residuals||  [m]", fontsize=7)

hist_c = res_clean.get("residual_norm_history", [])
hist_n = res_noisy.get("residual_norm_history", [])

if hist_c:
    ax_conv.semilogy(range(1, len(hist_c) + 1), hist_c,
                     color=BLUE, lw=1.8, marker="o", ms=5,
                     label=f"Clean  ({res_clean['iterations']} iters)")
if hist_n:
    ax_conv.semilogy(range(1, len(hist_n) + 1), hist_n,
                     color=ORANGE, lw=1.8, marker="s", ms=5,
                     label=f"Noisy  ({res_noisy['iterations']} iters)")

ax_conv.legend(fontsize=8, facecolor=AX_BG, labelcolor=TXT, edgecolor=GRID)

if hist_c:
    ax_conv.annotate(f"Clean: {hist_c[-1]:.2e} m",
                     xy=(len(hist_c), hist_c[-1]),
                     xytext=(max(len(hist_c)-1, 1), hist_c[-1] * 5),
                     color=BLUE, fontsize=7,
                     arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
if hist_n:
    ax_conv.annotate(f"Noisy: {hist_n[-1]:.2e} m",
                     xy=(len(hist_n), hist_n[-1]),
                     xytext=(max(len(hist_n)-1, 1), hist_n[-1] * 5),
                     color=ORANGE, fontsize=7,
                     arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8))

# =============================================================================
# F — Final position map
# =============================================================================

_style(ax_posmap,
       title="F  Final Position  (True vs Clean Estimate vs Noisy Estimate)",
       fontsize=8)
ax_posmap.set_xlabel("x  [m]", fontsize=7)
ax_posmap.set_ylabel("y  [m]", fontsize=7)
ax_posmap.set_xlim(-0.18, 1.18)
ax_posmap.set_ylim(-0.22, 1.05)
ax_posmap.set_aspect("equal")

for i, (px, py) in enumerate(TX):
    ax_posmap.scatter(px, py, s=160, marker="^", color=TX_COLORS[i],
                      zorder=6, edgecolors="white", linewidths=0.7)
    ax_posmap.text(px + 0.03, py + 0.03, f"TX{i}", color=TX_COLORS[i],
                   fontsize=8, fontweight="bold")

ax_posmap.scatter(*PEN_POS, s=200, color=GREEN, zorder=8, marker="o",
                  edgecolors="white", linewidths=1.2, label="True position")

# Clean estimate
ax_posmap.scatter(*pos_clean, s=200, color=BLUE, zorder=9, marker="x",
                  linewidths=2.5, label=f"Clean  ({err_clean_mm:.3f} mm)")
ax_posmap.plot([PEN_POS[0], pos_clean[0]], [PEN_POS[1], pos_clean[1]],
               color=BLUE, lw=1.8, alpha=0.8)

# Noisy estimate
ax_posmap.scatter(*pos_noisy, s=200, color=ORANGE, zorder=9, marker="+",
                  linewidths=2.5, label=f"Noisy  ({err_noisy_mm:.2f} mm)")
ax_posmap.plot([PEN_POS[0], pos_noisy[0]], [PEN_POS[1], pos_noisy[1]],
               color=ORANGE, lw=1.8, alpha=0.8)

# Iteration path
for res, col in [(res_clean, BLUE), (res_noisy, ORANGE)]:
    path = np.array(res.get("state_history", []))
    if len(path) > 1:
        ax_posmap.plot(path[:, 0], path[:, 1], ".", color=col, ms=3, alpha=0.4)

# Initial priori
ax_posmap.scatter(*priori, s=80, color=DIM, zorder=4, marker="D",
                  label="Initial priori")

ax_posmap.legend(fontsize=6.5, loc="upper right",
                 facecolor=AX_BG, labelcolor=TXT, edgecolor=GRID)

# =============================================================================
# G — Range error comparison
# =============================================================================

_style(ax_rerr,
       title="G  Range Estimation Errors  (Clean vs Noisy, per Transmitter)",
       fontsize=8)
ax_rerr.set_ylabel("Range error  [mm]", fontsize=7)
ax_rerr.set_xlabel("Transmitter", fontsize=7)
ax_rerr.axhline(0, color=TXT, lw=0.6)

x  = np.arange(N_TX)
w  = 0.35
b1 = ax_rerr.bar(x - w/2, range_err_clean_mm, w, color=BLUE,
                 alpha=0.85, label="Clean", edgecolor="white", lw=0.5)
b2 = ax_rerr.bar(x + w/2, range_err_noisy_mm, w, color=ORANGE,
                 alpha=0.85, label="Noisy", edgecolor="white", lw=0.5)
ax_rerr.set_xticks(x)
ax_rerr.set_xticklabels([f"TX{i}" for i in range(N_TX)], fontsize=8)

all_errs = np.concatenate([range_err_clean_mm, range_err_noisy_mm])
ymax = max(np.max(np.abs(all_errs)) * 1.5, 5)
ax_rerr.set_ylim(-ymax, ymax)

for bar, val in list(zip(b1, range_err_clean_mm)) + list(zip(b2, range_err_noisy_mm)):
    ax_rerr.text(bar.get_x() + bar.get_width() / 2,
                 val + np.sign(val) * ymax * 0.04,
                 f"{val:+.1f}", ha="center", fontsize=7, color=TXT)

_hres = C / F_ADC * 1000 / 2
ax_rerr.axhline( _hres, color=DIM, ls="--", lw=0.9, alpha=0.7,
                 label=f"+-0.5 smp = {_hres:.0f} mm")
ax_rerr.axhline(-_hres, color=DIM, ls="--", lw=0.9, alpha=0.7)
ax_rerr.legend(fontsize=7.5, facecolor=AX_BG, labelcolor=TXT, edgecolor=GRID)

# =============================================================================
# G — Numerical summary
# =============================================================================

_style(ax_summ, title="G  Numerical Summary")
ax_summ.set_xticks([]); ax_summ.set_yticks([]); ax_summ.grid(False)

rms_clean = np.sqrt(np.mean(range_err_clean_mm ** 2))
rms_noisy = np.sqrt(np.mean(range_err_noisy_mm ** 2))

summary = [
    "SIGNAL CHAIN SUMMARY",
    "=" * 37,
    f"Pen position  ({PEN_POS[0]:.3f}, {PEN_POS[1]:.3f}) m",
    "",
    "RANGE ESTIMATION",
    f"{'TX':3} {'True[cm]':>9} {'Cl err':>8} {'Ny err':>8}",
    "-" * 37,
]
for i in range(N_TX):
    summary.append(
        f" {i}  {TRUE_RANGES[i]*100:8.3f}   "
        f"{range_err_clean_mm[i]:+7.2f}   "
        f"{range_err_noisy_mm[i]:+7.2f} mm"
    )
summary += [
    "-" * 37,
    f"RMS:             {rms_clean:+7.2f}   {rms_noisy:+7.2f} mm",
    "",
    "POSITION FIX",
    f"  Clean pos error : {err_clean_mm:.4f} mm",
    f"  Noisy pos error : {err_noisy_mm:.3f} mm",
    f"  Clean iterations: {res_clean['iterations']}",
    f"  Noisy iterations: {res_noisy['iterations']}",
    f"  Clean converged : {'YES' if res_clean['converged'] else 'NO'}",
    f"  Noisy converged : {'YES' if res_noisy['converged'] else 'NO'}",
    "",
    "ERROR BUDGET",
    f"  ADC sample res  : {C/F_ADC*1000:.2f} mm/smp",
    f"  +/-0.5 smp max  : {C/F_ADC*1000/2:.2f} mm",
    f"  Processing gain : {10*np.log10(GOLD_LEN):.1f} dB",
    f"  Effective SNR   : {SNR_DB + 10*np.log10(GOLD_LEN):.1f} dB",
    f"  Clock bias(cl)  : {res_clean.get('clock_bias_m', 0)*1000:.4f} mm",
    f"  Clock bias(ny)  : {res_noisy.get('clock_bias_m', 0)*1000:.4f} mm",
]
ax_summ.text(0.03, 0.97, "\n".join(summary),
             transform=ax_summ.transAxes, va="top", fontsize=7,
             color=TXT, family="monospace",
             bbox=dict(boxstyle="round,pad=0.4", fc=AX_BG, ec=GRID, alpha=0.9))

# =============================================================================
# Save
# =============================================================================

_outputs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(_outputs, exist_ok=True)
_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
_fname = (f"{SCRIPT}_v{VERSION}_{_stamp}_"
          f"gl{GOLD_LEN}_snr{int(SNR_DB)}dB_"
          f"pen{int(PEN_POS[0]*100)}x{int(PEN_POS[1]*100)}cm.png")
_out = os.path.join(_outputs, _fname)

fig.savefig(_out, dpi=140, bbox_inches="tight", facecolor=BG)
print(f"Saved -> {_out}")
print("Done.")
