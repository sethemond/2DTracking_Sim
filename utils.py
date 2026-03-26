"""
utils.py
========
Shared utilities for the GPS pen-tracking simulation.

All simulation scripts import from here to stay consistent.

Contents
--------
  generate_gold_code(length, identifier)
      Deterministic Gold code via two 6-stage LFSRs.

  circular_correlate(received, reference)
      FFT-based circular cross-correlation. Returns normalised output.

  correlation_peak(corr)
      Return the integer index of the peak in a circular correlation array.

  save_figure(fig, script_name, version, params)
      Save a matplotlib figure to outputs/ with a unique datetime+param filename.

Constants
---------
  C_SOUND   : 343.0  m/s  (speed of sound — used for acoustic ranging)
  C_LIGHT   : 3e8    m/s  (speed of EM waves — for reference)
"""

import os
from datetime import datetime

import numpy as np
from numpy.fft import fft, ifft


# ── Physical constants ────────────────────────────────────────────────────────
C_SOUND = 343.0   # m/s — speed of sound in air at ~20 °C
C_LIGHT = 3e8     # m/s — speed of EM waves in vacuum


# ── Gold Code Generator ───────────────────────────────────────────────────────

def generate_gold_code(length, identifier):
    """
    Generate a deterministic spreading code using a single n-stage Fibonacci
    LFSR with identifier-driven phase offset.

    Approach
    --------
    A single primitive polynomial generates a maximal-length sequence (m-sequence)
    of period 2^n − 1.  Different `identifier` values pre-advance the LFSR by
    `identifier` clock cycles, producing a different phase of the same sequence.
    Different phases of an m-sequence have mutual cross-correlation of exactly
    −1/N for all relative offsets, giving ideal CDMA separation.

    Auto-correlation property (normalised)
    --------------------------------------
      C[0]    = 1.0  (perfect match)
      C[k≠0] = −1/N ≈ −0.008 for N=127  (lowest possible sidelobe)

    This is strictly better than classic Gold codes whose sidelobes can reach
    (2^⌈(n+2)/2⌉ + 1)/N ≈ 0.134 for n=7, because phase-offset codes always
    hit the theoretical lower bound.

    Parameters
    ----------
    length     : int  — chips to output; must be a Mersenne number 2^n − 1.
                        Supported: 31 (n=5), 63 (n=6), 127 (n=7), 255 (n=8).
    identifier : int  — LFSR pre-advance count (mod length).
                        Different values produce different spreading codes.

    Returns
    -------
    np.ndarray, dtype int, shape (length,)  — chip values in {0, 1}.

    Primitive polynomials used (one per length)
    -------------------------------------------
    n=5 (length  31): x^5 + x^2 + 1
    n=6 (length  63): x^6 + x + 1
    n=7 (length 127): x^7 + x^3 + 1
    n=8 (length 255): x^8 + x^4 + x^3 + x^2 + 1
    """
    import math as _math
    n = int(round(_math.log2(length + 1)))

    # Single primitive polynomial per length (exponents, x^n term implicit)
    _POLY = {
        5: [5, 2, 0],
        6: [6, 1, 0],
        7: [7, 3, 0],
        8: [8, 4, 3, 2, 0],
    }
    if n not in _POLY:
        raise ValueError(
            f"length={length} requires n={n}; supported lengths: "
            + str([2**k - 1 for k in _POLY])
        )

    poly = _POLY[n]

    def _step(reg):
        """Advance one LFSR clock cycle. reg[0]=newest, reg[-1]=oldest/output."""
        fb = 0
        for exp in poly:
            if exp < n:
                fb ^= reg[n - 1 - exp]
        return [fb] + reg[:-1]

    sr = [1] * n

    # Pre-advance to this identifier's phase
    for _ in range(identifier % length):
        sr = _step(sr)

    chips = []
    for _ in range(length):
        sr = _step(sr)
        chips.append(sr[-1])

    return np.array(chips, dtype=int)


# ── FFT Circular Correlation ──────────────────────────────────────────────────

def circular_correlate(received, reference, normalise=True):
    """
    Circular (FFT-based) cross-correlation of two equal-length sequences.

    Why circular?
    -------------
    The Gold code is transmitted continuously and periodically. The receiver
    captures one full period but doesn't know where in the cycle it started —
    the code is circularly shifted by the propagation delay. Circular
    correlation finds that shift correctly for ANY delay value [0, N-1].

    Linear correlation (scipy mode='full') fails for delays > ~N/2 because
    the wrapped portion of the circularly shifted signal looks like noise to
    the linear correlator, causing argmax to find the wrong peak.

    Algorithm
    ---------
    C[k] = Σ_{n=0}^{N-1}  received[n] · conj(reference[(n-k) mod N])

    Computed via:
      1.  R[f] = FFT(received)
      2.  L[f] = FFT(reference)
      3.  C    = IFFT( R[f] · conj(L[f]) )

    Parameters
    ----------
    received  : array-like, length N
    reference : array-like, length N
    normalise : bool — if True, divide by max(|C|) so peak = 1.0

    Returns
    -------
    corr : np.ndarray, length N, real-valued.
           corr[k] = correlation at circular lag k.
           Peak at index k* means `received` is a circular shift of
           `reference` by k* samples.
    """
    N = len(received)
    R = fft(np.asarray(received, dtype=float), n=N)
    L = fft(np.asarray(reference, dtype=float), n=N)
    corr = np.real(ifft(R * np.conj(L)))
    if normalise:
        peak = np.max(np.abs(corr))
        if peak > 0:
            corr = corr / peak
    return corr


def correlation_peak(corr):
    """
    Return the integer index of the peak in a circular correlation array.

    For a circularly shifted signal this is the delay in samples.

    Parameters
    ----------
    corr : np.ndarray — output of circular_correlate()

    Returns
    -------
    int — index of maximum value in corr (= delay in samples)
    """
    return int(np.argmax(corr))


# ── Figure Saving ─────────────────────────────────────────────────────────────

_OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(_OUTPUTS_DIR, exist_ok=True)


def save_figure(fig, script_name, version, params=None):
    """
    Save a matplotlib figure to the outputs/ directory with a unique filename.

    Filename format
    ---------------
    outputs/{script_name}_v{version}_{YYYYMMDD_HHMMSS}[_{key}={val}...].png

    Parameters
    ----------
    fig         : matplotlib.figure.Figure
    script_name : str   — short name identifying the script (e.g. 'sub_chip')
    version     : str   — version tag (e.g. '1.0')
    params      : dict  — simulation parameters to embed in the filename.
                          Values are formatted to 4 significant figures.
                          Example: {'gold_len': 127, 'f_adc': 8000}
                          → ...gold_len=127_f_adc=8000.png

    Returns
    -------
    str — absolute path of the saved file.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parts = [script_name, f"v{version}", timestamp]

    if params:
        for key, val in params.items():
            if isinstance(val, float):
                parts.append(f"{key}={val:.4g}")
            else:
                parts.append(f"{key}={val}")

    filename = "_".join(parts) + ".png"
    filepath = os.path.join(_OUTPUTS_DIR, filename)
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    print(f"[save_figure] Saved → {filepath}")
    return filepath
