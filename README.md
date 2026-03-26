# Phase 1 — 2D Acoustic Pen Tracking Simulation

A GPS-inspired **2D proof-of-concept simulation** for indoor pen (or other object) tracking using acoustic CDMA ranging.  Multiple fixed ultrasonic transmitters broadcast unique spreading codes; a microphone on the pen measures arrival-time differences to triangulate position — the same mathematics as GPS, scaled to a desktop work surface.

---

## Simulation Visuals

### Motion Simulation — 80-frame Lissajous trajectory
![2D Simulation](outputs/sim2d_animation.gif)

### Signal Chain Detail — single position, step-by-step
![Signal Chain Detail](outputs/signal_chain_detail.png)

---

## Intent

This repository is a **Phase 1 simulation-only proof of concept**.  The goal is to validate that GPS-style acoustic ranging can achieve sub-millimetre position accuracy on a ~1 m² work surface, and to characterise each error source (code-phase quantisation, noise, geometry) before committing to hardware.

Potential tracking targets: stylus/pen, finger, physical tokens on a smart board or drafting surface.

---

## Signal Chain

### Architecture

```
┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
│  TX Station 0│   │  TX Station 1│   │  TX Station 2│   │  TX Station 3│
│  Gold ID=5   │   │  Gold ID=21  │   │  Gold ID=47  │   │  Gold ID=13  │
│  40 kHz BPSK │   │  40 kHz BPSK │   │  40 kHz BPSK │   │  40 kHz BPSK │
│  @ 4 kchip/s │   │  @ 4 kchip/s │   │  @ 4 kchip/s │   │  @ 4 kchip/s │
└──────┬───────┘   └──────┬───────┘   └──────┬───────┘   └──────┬───────┘
       │  acoustic propagation delay τ = d/c per TX              │
       └──────────────────┴──────────────────┴───────────────────┘
                                    │
                           ┌────────▼────────┐
                           │  Pen Microphone  │
                           │  (single RX)     │
                           └────────┬────────┘
                                    │
                     ┌──────────────▼──────────────┐
                     │  ADC  —  500 kSPS             │
                     │  (TI ADS7866 / ADS7950 class) │
                     └──────────────┬──────────────┘
                                    │
              ┌─────────────────────┼─────────────────────┐
              │   Per-TX Correlator Channel (×4)           │
              │                                             │
              │   FFT Circular Cross-Correlation            │
              │   → Parabolic Sub-chip Interpolation        │
              │   → Range estimate  r̂ᵢ  [m]                │
              └─────────────────────┬─────────────────────┘
                                    │
                     ┌──────────────▼──────────────┐
                     │  Iterative Least-Squares     │
                     │  Position Solver (2D + bias) │
                     │  → (x̂, ŷ)  [m]              │
                     └─────────────────────────────┘
```

### Signal Flow with Mathematics

**1. Gold Code Generation**

Each TX broadcasts a unique phase-offset m-sequence of length N = 63 chips at chip rate F₂ = 4 kHz:

```
gᵢ[n] ∈ {-1, +1},   n = 0…62,   period T_epoch = N/F₂ = 15.75 ms
```

Auto-correlation:  `R_auto[0] = 1`,  `R_auto[k≠0] = -1/N ≈ -0.016`
Cross-correlation: `|R_cross[k]| ≤ (2^⌈(n+2)/2⌉+1)/N ≈ 0.13`  → CDMA separation

**2. BPSK Modulation (TX)**

```
s_TX(t) = g(t) · cos(2π F₁ t),    F₁ = 40 kHz
```

**3. Acoustic Propagation**

```
τᵢ = dᵢ / c,    c = 343 m/s,    dᵢ = ‖pen − TXᵢ‖
s_RX,i(t) = sᵢ(t − τᵢ) + n(t),   n ~ N(0, σ²)
```

**4. Baseband Ranging (per-TX correlator channel)**

Working at baseband (after coherent demodulation equivalent) avoids carrier phase ambiguity:

```
r_BB,i[k] = g_ref,i[k] delayed by τᵢ · F_ADC samples
```

Fractional sample delay via linear interpolation:

```
r_frac[k] = r_ref[floor(k-δ)] · (1-frac) + r_ref[ceil(k-δ)] · frac,   δ = τᵢ · F_ADC
```

**5. FFT Circular Cross-Correlation**

```
C[k] = IFFT( FFT(r_RX) · conj(FFT(r_ref)) )
```

Peak at lag k* gives coarse delay in samples.

**6. Parabolic Sub-chip Interpolation**

Fit a parabola to the three samples around the peak to resolve sub-sample delay:

```
δ_fine = k* + (C[k*-1] - C[k*+1]) / (2·C[k*-1] - 4·C[k*] + 2·C[k*+1])
r̂ᵢ = δ_fine / F_ADC · c
```

**7. Iterative Least-Squares (WGS-style, 2D)**

With range measurements r̂ᵢ and TX positions **p**ᵢ, solve for pen position **x** = (x, y) and clock bias b:

```
‖x − pᵢ‖ + b = r̂ᵢ   for i = 0…N_TX−1

Linearise:  H Δx = Δρ
H = [ (x−pᵢ)/‖x−pᵢ‖  |  1 ]   (Jacobian row per TX)

Iterate:  x ← x + (HᵀH)⁻¹Hᵀ Δρ   until ‖Δx‖ < 1 µm
```

---

## System Parameters

| Parameter | Value | Notes |
|---|---|---|
| Carrier frequency F₁ | 40 kHz | Ultrasonic — above audible range |
| Chip rate F₂ | 4 kHz | Code bandwidth |
| Gold code length N | 63 chips | 2⁶−1 m-sequence; epoch = 15.75 ms |
| ADC sample rate F_ADC | **500 kSPS** | TI ADS7866 / ADS7950 class |
| ADC samples/chip (SPC) | 125 | F_ADC / F₂ |
| Speed of sound c | 343 m/s | Air at ~20 °C |
| Range resolution (1 sample) | 0.686 mm | c / F_ADC |
| Per-TX SNR | 10 dB | AWGN at receiver |
| Processing gain | ~18 dB | 10·log₁₀(63) |
| Effective SNR after correlation | ~28 dB | — |
| TX geometry | 1 m equilateral + 1 below | ~1 m² workspace |
| Number of TX stations | **4** | 3 equations + 1 overdetermination |
| Median position error | **0.04 mm** | Parabolic interpolation limit |
| 95th percentile error | 0.10 mm | — |

### ADC Selection Rationale

The 500 kSPS rate was chosen because:
- It matches commercially available single-supply ADC chips (TI ADS7866, ADS7950) requiring no specialised hardware
- It provides 125 samples/chip, giving the parabolic interpolator enough shape information to achieve ~0.05 mm accuracy
- At 8 kSPS (2 samples/chip) accuracy degrades to ~2.5 mm RMS — sufficient for coarse tracking but not sub-mm
- Higher rates (>1 MSPS) give marginal improvement (accuracy is then parabolic-bias limited, not sample-limited)

### TX Station Geometry

```
TX2 (0.50, 0.866)
        *
       / \
      /   \
     /     \
TX0 *-------* TX1
(0,0)     (1.00, 0)
        *
   TX3 (0.50, -0.35)
```

Three stations (TX0–TX2) form an equilateral triangle over a ~1 m² workspace.  TX3 is added below the baseline to improve geometry (GDOP) and provide one redundant measurement for noise averaging.

---

## File Structure

```
phase1_finalized/
├── simulation_2d.py         # Animated motion simulation (80-frame Lissajous)
├── signal_chain_detail.py   # Static single-position signal chain analysis
├── navigation_solver.py     # Iterative least-squares position solver
├── sub_chip_resolution.py   # Parabolic interpolation & DLL sub-chip ranging
├── utils.py                 # Gold code generator, FFT correlator, save_figure
├── requirements.txt         # Python dependencies
├── README.md                # This file
└── outputs/                 # Auto-created; all PNGs and GIFs saved here
```

---

## Quick Start

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the motion simulation  (saves GIF + preview PNG to outputs/)
python simulation_2d.py

# 4. Run the signal chain analysis  (saves detailed PNG to outputs/)
python signal_chain_detail.py
```

> **Windows note:** if `python` is not on your PATH, use `py` or the full path to your interpreter.

---

## Scripts

### `simulation_2d.py` — Animated Motion Simulation

Traces an 80-frame Lissajous figure-of-8 trajectory through the workspace.  Each frame runs the full signal chain for all 4 TX channels and solves position.

**Output panels:**
- Large 2D map: TX stations, true path, estimated trail, live error vector, range arcs
- Signal panels: Gold code chips, BPSK waveform, noisy received signal, correlation + parabolic peak
- Error time series: position error [mm] vs frame number

**Key results:** median error 0.04 mm, 95th pct 0.10 mm at 500 kSPS / SNR 10 dB.

### `signal_chain_detail.py` — Single-Position Analysis

Processes one fixed pen position through every stage of the signal chain and plots all intermediate signals.  Runs both a **CLEAN** (no noise) path and a **NOISY** (SNR = 10 dB) path in parallel so error contributions are visible at each step.

**Output rows (top to bottom):**
- A: Workspace geometry + system parameters + true range/delay table
- B: Gold code chips per TX + BPSK analogue signal
- C: Combined received signal (BPSK display + baseband correlator input)
- D: Per-TX circular correlations — CLEAN
- E: Per-TX circular correlations — NOISY
- F: Position solver convergence + final position map
- G: Range error bars + numerical summary

---

## Accuracy vs ADC Rate

| ADC Rate | Samples/Chip | Median Error | Notes |
|---|---|---|---|
| 8 kSPS | 2 | ~2.5 mm | Minimum viable; parabola poorly conditioned |
| 500 kSPS | 125 | ~0.05 mm | **Chosen** — standard ADC chip |
| >1 MSPS | >250 | ~0.04 mm | Diminishing returns |

---

## Limitations (Phase 1 Scope)

- **Simulation only** — no hardware, no real acoustic propagation, no multipath
- **2D only** — Z-axis tracking requires additional geometry (Phase 2)
- **Single receiver** — real system would need microphone array or synchronisation
- **AWGN noise model** — does not include real-world interference (reflections, quantisation, ADC nonlinearity)
- **Perfect time synchronisation** assumed between TX and RX
