# GSO Optimizer Family

**GSOv3c: +3.1% accuracy vs AdamW with flat momentum + SoftSignum + LGI probe.**

* **📖 Article [RU]:** [Theory and Implementation Details](https://synthcore.org/gsov3c-kak-my-zamenili-adamw-i-poluchili-3-1-tochnost/)
* **📺 Video Explanation [RU]:**
[![GSOv3c Optimizer](https://img.youtube.com/vi/-_g8R36Eyd0/maxresdefault.jpg)](https://youtu.be/-_g8R36Eyd0)

## Key Result

| Optimizer | CIFAR-10 (5 ep) | Speed | Notes |
|-----------|----------------|-------|-------|
| AdamW | 53.1% | 7.8s/epoch | Baseline |
| GSOv3c τ=5 | 55.4% | 8.5s/epoch | +2.3% |
| GSOv3c τ=10 | 55.8% | 8.6s/epoch | +2.7% |
| **GSOv3c τ=20** | **56.2%** | **8.7s/epoch** | **+3.1%** |

Only **1.12× slower** than AdamW (GSOv2 was 5× slower — removed SVD bottleneck).

## Architecture: Three Components

### 1. GSOv3c (main optimizer)
- **Flat momentum vector** — ONE vector for the entire model, not per-parameter
- **SoftSignum** — `tanh(τ·mom)` applied in ONE call
- **LGI probe** — global variance → adaptive damping
- No SVD, no per-parameter loops except final split

### 2. SoftSignum — 12× more stable than sign(m)
- `tanh(τ·m)` vs `sign(m)`: MSE 5.36 vs 63.64
- Oscillation: 1.14 vs 13.20 (11.6× less)
- Smooth gradient, no binarization artifacts

### 3. S-Adam LGI Probe — singularity detector
- ReLU kink/away ratio: **313M×**
- GELU, SiLU, Tanh — no kink (smooth activations)
- Used in GSOv3c for adaptive damping: `exp(-λ·ρ)`

### 4. Phase-Aware Detector — auto-scheduler
- 3/3 phase transitions detected
- `variance/cos(grad, EMA)` ratio: 2.9× transient vs steady
- Potential: automatic LR scheduling, GSO integration

## Quick Start

```bash
# Main optimizer benchmark (CIFAR-10, 5 epochs, ~2 min)
python gso_v3c_flat.py

# SoftSignum vs sign(m) test (synthetic, ~5 sec)
python softsignum_test.py

# LGI probe singularity detection (~5 sec)
python sadam_lgi_probe.py

# Phase-aware detector test (~5 sec)
python phase_detector.py
```

**Requirements:** `torch >= 2.0`, `torchvision`, `numpy`

## Evolution

| Version | Method | Accuracy | Speed vs AdamW | Status |
|---------|--------|----------|---------------|--------|
| GSOv2 | TSD + LGI + Adam | +6.1% | 5× slower | ❌ Too slow (SVD per param) |
| GSOv3b | LGI + SoftSignum | +2.5% | 1.15× | ✅ Viable |
| **GSOv3c** | **Flat momentum + LGI + SoftSignum** | **+3.1%** | **1.12×** | **✅ Production-ready** |

## Files

- `gso_v3c_flat.py` — GSOv3c optimizer + CIFAR-10 benchmark
- `softsignum_test.py` — SoftSignum vs sign(m) comparison
- `sadam_lgi_probe.py` — LGI probe: ReLU kink detection
- `phase_detector.py` — Phase-aware auto-scheduler test

## License

MIT
