# 5G mmWave Adaptive Beamforming System

A Python simulation of hybrid analog-digital beamforming for 5G millimeter-wave massive MIMO systems. Implements 3GPP-standard channel modeling, OMP-based sparse precoding, and Extended Kalman Filter beam tracking — built entirely with NumPy, SciPy, and Matplotlib.

## Features

- **3GPP TR 38.901 Channel Model** — UMi-Street Canyon scenario at 28 GHz with cluster-based multipath generation (12 LOS / 19 NLOS clusters, 20 rays per cluster)
- **Hybrid Beamforming** — OMP spatially sparse precoding (El Ayach et al. 2014), alternating minimization, SVD-optimal digital, and analog-only baselines
- **EKF Beam Tracking** — Extended Kalman Filter tracking mobile users via nonlinear AoD measurement with 0.52° RMSE
- **32×16 MIMO** — 32-element TX and 16-element RX uniform linear arrays with 4 RF chains and 2 data streams
- **Publication-Quality Plots** — Beam patterns, spectral efficiency vs SNR, tracking performance, user trajectory, and channel profiles

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

This generates 6 plots in the `output/` directory and prints performance metrics to the console. Runs in under 1 second on Apple M3.

## Project Structure

```
├── main.py                      # End-to-end demo (run this)
├── requirements.txt             # numpy, scipy, matplotlib
├── src/
│   ├── utils.py                 # dB conversion, angle wrapping
│   ├── antenna_array.py         # ULA and UPA steering vectors
│   ├── channel_model.py         # 3GPP TR 38.901 channel generation
│   ├── hybrid_beamforming.py    # OMP, Alt-Min, SVD, analog beamforming
│   ├── beam_tracking.py         # EKF tracker + user mobility model
│   └── visualization.py         # All plotting functions
├── tests/                       # 49 unit tests
│   ├── test_antenna_array.py
│   ├── test_channel_model.py
│   ├── test_hybrid_beamforming.py
│   └── test_beam_tracking.py
└── output/                      # Generated plots (created at runtime)
```

## System Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Carrier frequency | 28 GHz | 5G NR FR2 band |
| TX antennas | 32 | Base station ULA |
| RX antennas | 16 | User equipment ULA |
| RF chains | 4 (TX & RX) | 8:1 antenna-to-RF compression |
| Data streams | 2 | N_s ≤ min(N_RF_t, N_RF_r) |
| Antenna spacing | 0.5λ | Half-wavelength |
| BS-UE distance | 80 m | UMi-Street Canyon |
| User speed | 5.4 m/s | ~19 km/h (urban cyclist) |

## Results

### Spectral Efficiency at 0 dB SNR

| Algorithm | SE (bits/s/Hz) | % of Optimal |
|-----------|---------------|--------------|
| Optimal Digital (SVD) | 12.85 | 100% |
| OMP Hybrid | 12.52 | 97.4% |
| Alt. Min. Hybrid | 12.53 | 97.5% |
| Analog Only | 6.98 | 54.3% |

### Beam Tracking Performance

| Metric | Value |
|--------|-------|
| Tracking RMSE | 0.52° |
| Mean SNR (EKF tracking) | 24.8 dB |
| Mean SNR (fixed beam) | 13.3 dB |
| **Tracking gain** | **11.5 dB** |

## Generated Plots

| Plot | Description |
|------|-------------|
| `beam_pattern.png` | Polar beam patterns for broadside, +30°, and -15° steering |
| `spectral_efficiency.png` | SE vs SNR comparing all four algorithms |
| `channel_profile.png` | Power-delay-angle profile of the 3GPP channel |
| `tracking_trajectory.png` | True vs estimated AoD over time with RMSE |
| `tracking_snr.png` | SNR comparison: EKF tracking vs oracle vs fixed beam |
| `user_trajectory.png` | Bird's-eye view of user movement |

## Running Tests

```bash
python -m pytest tests/ -v
```

All 49 tests verify: steering vector normalization, array factor peak alignment, path loss formulas, channel matrix properties, OMP unit-modulus and power constraints, spectral efficiency ordering, EKF Jacobian correctness, and tracking convergence.


