# Robust Multi-Objective Evolutionary Optimization for Optical Design (NSGA-II)

A self-contained Python demonstration of **mixed-variable evolutionary computation under manufacturing uncertainty**, applied to an air-spaced achromatic doublet lens (`F = 100 mm`, `f/4`).

![Pareto Front and Explainable Tolerance Sensitivity](results/robust_optical_pareto.png)

## Problem Formulation

* **Mixed-Variable Decision Space:**
  * **Continuous variables (4):** Optical power ratio ($\phi_1/\phi$), Coddington shape factors ($X_1, X_2$), and inter-element air gap ($d$).
  * **Discrete variables (2):** Crown/flint optical glass pair selected from an 8-glass Schott-inspired catalog (`N-BK7` to `N-SF11`) with real refractive indices ($n_d$) and Abbe numbers ($V_d$).
* **Bi-Objective Robust Optimization:**
  * **Objective 1 (Nominal Merit):** Third-order Seidel spherical aberration, coma, axial chromatic aberration, focal-length error, and compactness/material cost.
  * **Objective 2 (Tolerance Degradation):** 95th-percentile worst-case degradation plus standard deviation ($P_{95} - f_{\text{nom}} + 0.35\sigma$) across Monte Carlo manufacturing and alignment perturbations (power error, curvature/bending tolerances, air-gap misalignment, and glass index drift).
* **Algorithm:** From-scratch mixed-variable **NSGA-II** using fast non-dominated sorting, crowding distance, Simulated Binary Crossover (SBX), bounded polynomial mutation, and discrete catalog crossover/mutation.
* **Explainable Diagnostics:** One-factor-at-a-time variance sensitivity analysis at the recommended Pareto knee solution to pinpoint which manufacturing tolerance dominates performance loss.

## Quick Start

```bash
pip install -r requirements.txt
python robust_optical_nsga2.py --pop-size 60 --generations 60 --mc-samples 24