# Supplement Tables S19 and S20: Pairing Controls and RoboDojo Specialization Mechanism

Reference values for the mechanistic controls in Supplement Tables S19 and S20.

## Table S19: True vs Shuffled Pairing Controls (Original vs Equalized `H`)

Reduction in top-pick regret (pp) and gain in RBO for true observation--noise pairing versus shuffled pairing. Positive values favor true pairing.
Equalized `H` replaces the hidden representation with a spectrum-equalized control while preserving marginal rank statistics (`src/alignment/controls.py`).

| Benchmark | Regret Gain, Original `H` (pp) | Regret Gain, Equalized `H` (pp) | RBO Gain, Original `H` |
| --- | ---: | ---: | ---: |
| Dojo | 18.22 | 0.00 | +0.922 |
| Twin | 0.30 | 0.00 | +0.628 |
| Casa365 | 17.80 | 17.80 | +0.516 |
| Coliseum | 7.61 | 0.00 | +0.219 |
| **Equal benchmark mean** | **10.98** | **4.45** | **+0.571** |

## Table S20: Native First-Call Responses Under Identical Simulated RoboDojo Inputs

Comparison of GR00T N1.7 (`ID 5`) base pretrained weights versus its 60k-step seed-0 specialized checkpoint on simulated RoboDojo (`arx_x5_sim`, `embodiment_id=10`, identical noise and observation panels).

| Measurement | Base Weights | Specialized Weights (60k, seed 0) |
| --- | ---: | ---: |
| Velocity response slope for scored-coordinate swaps | `6.87e-7` | `-1.006430` |
| Normalized `H` response for complement-only swaps | `0.873044` | `0.000046` |
| Mixed-observation QH Align (`U`) | `0.475520` | `0.998837` |
| Relative squared deviation of velocity change | `1.000002` | `0.000156` |
