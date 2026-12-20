"""Mixed-Variable Robust Multi-Objective Evolutionary Optimization for Optical Design.

Demonstrates evolutionary computation under manufacturing uncertainty on an
achromatic doublet lens design problem inspired by robust optical system
optimization:

  1. Mixed-Variable Search Space:
     - Continuous geometric parameters: lens surface powers/bending factors
       (shape factors X1, X2) and element air-gap spacing (d).
     - Discrete material choices: optical glass pair selected from a real
       Schott-inspired crown/flint glass catalog (n_d, Abbe number V_d).

  2. Bi-Objective Robust Formulation (Nominal Performance vs. Tolerance Stability):
     - Objective 1 (f_nom): Nominal optical aberration merit function combining
       third-order spherical aberration, coma, axial chromatic aberration, and
       compactness penalty at target focal length F_target = 100 mm.
     - Objective 2 (f_rob): Worst-case (95th percentile) merit degradation under
       Monte Carlo manufacturing & alignment tolerances (curvature/power errors,
       air-gap misalignment, refractive index drift).

  3. Mixed-Variable NSGA-II:
     - Fast non-dominated sorting + crowding distance selection.
     - Simulated Binary Crossover (SBX) & polynomial mutation for continuous
       variables; discrete crossover & catalog mutation for glass choices.

  4. Explainable Sensitivity Analysis:
     - Local variance-based sensitivity analysis around the selected robust knee
       design to identify which design parameters drive tolerance failure.

Usage:
    python robust_optical_nsga2.py --pop-size 60 --generations 60 --mc-samples 24
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class OpticalGlass:
    """Simplified optical glass specification at Fraunhofer d-line (587.6 nm)."""
    name: str
    nd: float   # Refractive index at d-line
    vd: float   # Abbe number (dispersion)
    cost: float # Relative material cost factor


# Representative Schott-inspired optical glass catalog (crown & flint glasses)
GLASS_CATALOG: tuple[OpticalGlass, ...] = (
    OpticalGlass("N-BK7",  1.5168, 64.17, 1.0),
    OpticalGlass("N-K5",   1.5225, 59.48, 1.1),
    OpticalGlass("N-SK16", 1.6204, 60.32, 1.5),
    OpticalGlass("N-LAK9", 1.6910, 54.71, 1.9),
    OpticalGlass("N-F2",   1.6200, 36.37, 1.3),
    OpticalGlass("N-SF2",  1.6477, 33.85, 1.4),
    OpticalGlass("N-SF5",  1.6727, 32.21, 1.6),
    OpticalGlass("N-SF11", 1.7847, 25.76, 2.2),
)

# Continuous decision bounds:
#   x0: phi1_ratio  - relative optical power of element 1 (phi1 / phi_total)
#   x1: X1          - Coddington shape factor of element 1
#   x2: X2          - Coddington shape factor of element 2
#   x3: air_gap_mm  - axial spacing between elements (mm)
CONT_LOWER = np.array([1.2, -3.0, -3.0, 0.5], dtype=np.float64)
CONT_UPPER = np.array([3.2,  3.0,  3.0, 12.0], dtype=np.float64)
PARAM_NAMES = ("Power Ratio (phi1/phi)", "Shape Factor X1", "Shape Factor X2", "Air Gap d (mm)")

TARGET_FOCAL_MM = 100.0
TARGET_POWER = 1.0 / TARGET_FOCAL_MM  # 0.01 mm^-1
APERTURE_RADIUS_MM = 12.5             # f/4 doublet


def evaluate_optical_merit(
    cont: np.ndarray,
    g1_idx: int,
    g2_idx: int,
    delta_phi1: float = 0.0,
    delta_x1: float = 0.0,
    delta_x2: float = 0.0,
    delta_gap: float = 0.0,
    delta_n1: float = 0.0,
    delta_n2: float = 0.0,
) -> float:
    """Compute a physics-inspired optical aberration merit score (lower is better).

    Models a thin-lens air-spaced doublet with target effective focal length
    F_target = 100 mm using third-order Seidel spherical aberration, coma,
    axial chromatic aberration, and extreme-curvature sensitivity penalties.
    """
    glass1 = GLASS_CATALOG[g1_idx]
    glass2 = GLASS_CATALOG[g2_idx]

    # Penalize choosing identical glass for both elements (cannot correct color)
    if g1_idx == g2_idx:
        return 50.0

    phi_ratio = float(cont[0])
    x1 = float(cont[1]) + delta_x1
    x2 = float(cont[2]) + delta_x2
    d = max(0.0, float(cont[3]) + delta_gap)

    n1 = glass1.nd + delta_n1
    n2 = glass2.nd + delta_n2
    v1 = glass1.vd
    v2 = glass2.vd

    # Nominal element powers satisfy effective power: phi_eff = phi1 + phi2 - d*phi1*phi2
    phi1_nom = phi_ratio * TARGET_POWER
    denom = 1.0 - d * phi1_nom
    if abs(denom) < 0.15:
        return 50.0
    phi2_nom = (TARGET_POWER - phi1_nom) / denom

    # Apply manufacturing power perturbation to element 1 (and correlated drift on 2)
    phi1 = phi1_nom * (1.0 + delta_phi1)
    phi2 = phi2_nom * (1.0 - 0.5 * delta_phi1)

    # Effective focal length drift under perturbation
    phi_eff = phi1 + phi2 - d * phi1 * phi2
    if phi_eff <= 1e-5:
        return 50.0
    focal_err = abs((1.0 / phi_eff) - TARGET_FOCAL_MM) / TARGET_FOCAL_MM

    # Marginal ray heights at element 1 and element 2 (object at infinity)
    y1 = APERTURE_RADIUS_MM
    y2 = y1 * (1.0 - d * phi1)

    # Position (conjugate) factors Y1, Y2 for an object at infinity
    Y1 = -1.0
    # Intermediate vergence entering lens 2
    u_mid = -y1 * phi1
    u_out = u_mid - y2 * phi2
    Y2 = np.clip((u_out + u_mid) / (u_out - u_mid + 1e-9), -5.0, 5.0)

    # Coddington third-order spherical aberration coefficients (scaled)
    def seidel_spherical(n: float, phi: float, y: float, X: float, Y: float) -> float:
        a = (n + 2.0) / (n * (n - 1.0) ** 2)
        b = 4.0 * (n + 1.0) / (n * (n - 1.0))
        c = (3.0 * n + 2.0) / n
        d_term = (n / (n - 1.0)) ** 2
        return 0.25 * (y ** 4) * (phi ** 3) * (a * X ** 2 + b * X * Y + c * Y ** 2 + d_term)

    def seidel_coma(n: float, phi: float, y: float, X: float, Y: float) -> float:
        p1 = (n + 1.0) / (n * (n - 1.0))
        p2 = (2.0 * n + 1.0) / n
        return 0.5 * (y ** 2) * (phi ** 2) * (p1 * X + p2 * Y)

    s1_total = (
        seidel_spherical(n1, phi1, y1, x1, Y1)
        + seidel_spherical(n2, phi2, y2, x2, Y2)
    )
    coma_total = (
        seidel_coma(n1, phi1, y1, x1, Y1)
        + seidel_coma(n2, phi2, y2, x2, Y2)
    )

    # Axial chromatic aberration (weighted by marginal ray height squared)
    chroma = ((y1 / APERTURE_RADIUS_MM) ** 2) * (phi1 / v1) + ((y2 / APERTURE_RADIUS_MM) ** 2) * (phi2 / v2)
    chroma_norm = abs(chroma) / TARGET_POWER * 100.0

    # Steep-surface & sensitivity nonlinearity: high individual power + strong bending
    # creates sharper optical performance peaks that degrade rapidly under tolerances
    steepness = (phi_ratio ** 2) * (1.0 + 0.12 * (x1 ** 2 + x2 ** 2))
    tolerance_amplification = (
        0.15 * steepness * (abs(delta_phi1) * 40.0 + abs(delta_x1) * 6.0 + abs(delta_x2) * 6.0)
        + 0.08 * abs(delta_gap) * (phi_ratio ** 2)
    )

    # Compactness & mild glass cost regularizer
    compact_cost = 0.015 * d + 0.04 * (glass1.cost + glass2.cost)

    merit = (
        0.45 * abs(s1_total)
        + 0.35 * abs(coma_total)
        + 0.80 * chroma_norm
        + 12.0 * focal_err
        + tolerance_amplification
        + compact_cost
    )
    return float(merit)


def evaluate_robust_objectives(
    cont: np.ndarray,
    g1_idx: int,
    g2_idx: int,
    perturbations: np.ndarray,
) -> tuple[float, float]:
    """Return (f_nominal, f_robust_p95_degradation) for a candidate optical design.

    Args:
        cont: Continuous design vector [phi_ratio, X1, X2, air_gap_mm].
        g1_idx: Discrete catalog index for glass 1.
        g2_idx: Discrete catalog index for glass 2.
        perturbations: Array of shape (M, 6) containing common-random-number
            manufacturing tolerances for [d_phi1, d_X1, d_X2, d_gap, d_n1, d_n2].
    """
    f_nom = evaluate_optical_merit(cont, g1_idx, g2_idx)
    if f_nom >= 49.0:
        return 50.0, 50.0

    perturbed_scores = np.empty(len(perturbations), dtype=np.float64)
    for k, p in enumerate(perturbations):
        perturbed_scores[k] = evaluate_optical_merit(
            cont,
            g1_idx,
            g2_idx,
            delta_phi1=float(p[0]),
            delta_x1=float(p[1]),
            delta_x2=float(p[2]),
            delta_gap=float(p[3]),
            delta_n1=float(p[4]),
            delta_n2=float(p[5]),
        )

    # 95th-percentile worst-case degradation relative to nominal performance
    p95_score = float(np.percentile(perturbed_scores, 95))
    f_degradation = max(0.0, p95_score - f_nom) + 0.35 * float(np.std(perturbed_scores))
    return f_nom, f_degradation


def sample_manufacturing_tolerances(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Sample realistic manufacturing & alignment tolerances (common random numbers)."""
    return np.column_stack(
        [
            rng.normal(0.0, 0.008, size=n_samples),   # +/-0.8% surface power error
            rng.normal(0.0, 0.06, size=n_samples),    # Shape factor / curvature tolerance
            rng.normal(0.0, 0.06, size=n_samples),    # Shape factor / curvature tolerance
            rng.normal(0.0, 0.15, size=n_samples),    # +/-0.15 mm air-gap alignment error
            rng.normal(0.0, 0.0005, size=n_samples),  # Glass refractive index melt tolerance
            rng.normal(0.0, 0.0005, size=n_samples),  # Glass refractive index melt tolerance
        ]
    )


def fast_non_dominated_sort(objectives: np.ndarray) -> list[list[int]]:
    """Standard Deb et al. (2002) fast non-dominated sorting for minimization."""
    n = len(objectives)
    dominated_sets: list[list[int]] = [[] for _ in range(n)]
    domination_counts = np.zeros(n, dtype=int)
    fronts: list[list[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            p_le_q = np.all(objectives[p] <= objectives[q])
            p_lt_q = np.any(objectives[p] < objectives[q])
            if p_le_q and p_lt_q:
                dominated_sets[p].append(q)
            else:
                q_le_p = np.all(objectives[q] <= objectives[p])
                q_lt_p = np.any(objectives[q] < objectives[p])
                if q_le_p and q_lt_p:
                    domination_counts[p] += 1
        if domination_counts[p] == 0:
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        next_front: list[int] = []
        for p in fronts[i]:
            for q in dominated_sets[p]:
                domination_counts[q] -= 1
                if domination_counts[q] == 0:
                    next_front.append(q)
        i += 1
        fronts.append(next_front)

    return fronts[:-1]


def crowding_distance(objectives: np.ndarray, front: list[int]) -> np.ndarray:
    """Compute crowding distances for solutions within a single Pareto front."""
    m = len(front)
    distances = np.zeros(m, dtype=np.float64)
    if m <= 2:
        distances[:] = np.inf
        return distances

    front_objs = objectives[front]
    n_obj = front_objs.shape[1]

    for obj_idx in range(n_obj):
        order = np.argsort(front_objs[:, obj_idx])
        distances[order[0]] = np.inf
        distances[order[-1]] = np.inf
        span = front_objs[order[-1], obj_idx] - front_objs[order[0], obj_idx]
        if span < 1e-12:
            continue
        for k in range(1, m - 1):
            distances[order[k]] += (
                front_objs[order[k + 1], obj_idx] - front_objs[order[k - 1], obj_idx]
            ) / span

    return distances


def sbx_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    rng: np.random.Generator,
    eta_c: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulated Binary Crossover (SBX) for continuous design variables."""
    c1, c2 = p1.copy(), p2.copy()
    for i in range(len(p1)):
        if rng.random() <= 0.9 and abs(p1[i] - p2[i]) > 1e-10:
            u = rng.random()
            if u <= 0.5:
                beta = (2.0 * u) ** (1.0 / (eta_c + 1.0))
            else:
                beta = (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta_c + 1.0))
            c1[i] = 0.5 * ((1.0 + beta) * p1[i] + (1.0 - beta) * p2[i])
            c2[i] = 0.5 * ((1.0 - beta) * p1[i] + (1.0 + beta) * p2[i])
    return np.clip(c1, CONT_LOWER, CONT_UPPER), np.clip(c2, CONT_LOWER, CONT_UPPER)


def polynomial_mutation(
    x: np.ndarray,
    rng: np.random.Generator,
    prob: float = 0.25,
    eta_m: float = 20.0,
) -> np.ndarray:
    """Bounded polynomial mutation for continuous variables."""
    mutated = x.copy()
    for i in range(len(x)):
        if rng.random() < prob:
            u = rng.random()
            span = CONT_UPPER[i] - CONT_LOWER[i]
            if u < 0.5:
                delta = (2.0 * u) ** (1.0 / (eta_m + 1.0)) - 1.0
            else:
                delta = 1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta_m + 1.0))
            mutated[i] = np.clip(mutated[i] + delta * span, CONT_LOWER[i], CONT_UPPER[i])
    return mutated


def run_mixed_variable_nsga2(
    pop_size: int = 60,
    generations: int = 60,
    mc_samples: int = 24,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Execute mixed-variable NSGA-II for robust optical doublet optimization."""
    rng = np.random.default_rng(seed)
    n_glasses = len(GLASS_CATALOG)
    perturbations = sample_manufacturing_tolerances(mc_samples, rng)

    # Initialize mixed population: continuous geometry + discrete glass indices
    pop_cont = rng.uniform(CONT_LOWER, CONT_UPPER, size=(pop_size, len(CONT_LOWER)))
    pop_disc = np.column_stack(
        [
            rng.integers(0, 4, size=pop_size),          # Crown glass candidate
            rng.integers(4, n_glasses, size=pop_size),  # Flint glass candidate
        ]
    )

    def eval_population(cont_arr: np.ndarray, disc_arr: np.ndarray) -> np.ndarray:
        objs = np.empty((len(cont_arr), 2), dtype=np.float64)
        for idx in range(len(cont_arr)):
            objs[idx] = evaluate_robust_objectives(
                cont_arr[idx], int(disc_arr[idx, 0]), int(disc_arr[idx, 1]), perturbations
            )
        return objs

    pop_objs = eval_population(pop_cont, pop_disc)

    for _ in range(generations):
        fronts = fast_non_dominated_sort(pop_objs)
        ranks = np.empty(pop_size, dtype=int)
        crowds = np.zeros(pop_size, dtype=np.float64)
        for rank_idx, front in enumerate(fronts):
            dists = crowding_distance(pop_objs, front)
            for pos, ind in enumerate(front):
                ranks[ind] = rank_idx
                crowds[ind] = dists[pos]

        def tournament_select() -> int:
            a, b = int(rng.integers(0, pop_size)), int(rng.integers(0, pop_size))
            if ranks[a] < ranks[b]:
                return a
            if ranks[b] < ranks[a]:
                return b
            return a if crowds[a] >= crowds[b] else b

        off_cont = np.empty_like(pop_cont)
        off_disc = np.empty_like(pop_disc)

        for k in range(0, pop_size, 2):
            p1, p2 = tournament_select(), tournament_select()
            c1, c2 = sbx_crossover(pop_cont[p1], pop_cont[p2], rng)
            off_cont[k] = polynomial_mutation(c1, rng)
            if k + 1 < pop_size:
                off_cont[k + 1] = polynomial_mutation(c2, rng)

            # Discrete uniform crossover + catalog mutation for glass pairs
            d1, d2 = pop_disc[p1].copy(), pop_disc[p2].copy()
            if rng.random() < 0.5:
                d1[0], d2[0] = d2[0], d1[0]
            if rng.random() < 0.5:
                d1[1], d2[1] = d2[1], d1[1]
            for g in range(2):
                if rng.random() < 0.20:
                    d1[g] = int(rng.integers(0, n_glasses))
                if rng.random() < 0.20:
                    d2[g] = int(rng.integers(0, n_glasses))

            off_disc[k] = d1
            if k + 1 < pop_size:
                off_disc[k + 1] = d2

        off_objs = eval_population(off_cont, off_disc)

        # Elitist (mu + lambda) environmental selection
        comb_cont = np.vstack([pop_cont, off_cont])
        comb_disc = np.vstack([pop_disc, off_disc])
        comb_objs = np.vstack([pop_objs, off_objs])

        comb_fronts = fast_non_dominated_sort(comb_objs)
        selected: list[int] = []
        for front in comb_fronts:
            if len(selected) + len(front) <= pop_size:
                selected.extend(front)
            else:
                needed = pop_size - len(selected)
                dists = crowding_distance(comb_objs, front)
                best_in_front = np.argsort(dists)[::-1][:needed]
                selected.extend(front[idx] for idx in best_in_front)
                break

        pop_cont = comb_cont[selected]
        pop_disc = comb_disc[selected]
        pop_objs = comb_objs[selected]

    final_fronts = fast_non_dominated_sort(pop_objs)
    pareto_idx = np.array(final_fronts[0], dtype=int)
    order = np.argsort(pop_objs[pareto_idx, 0])
    pareto_idx = pareto_idx[order]

    return {
        "pop_cont": pop_cont,
        "pop_disc": pop_disc,
        "pop_objs": pop_objs,
        "pareto_cont": pop_cont[pareto_idx],
        "pareto_disc": pop_disc[pareto_idx],
        "pareto_objs": pop_objs[pareto_idx],
        "perturbations": perturbations,
    }


def compute_local_sensitivity(
    cont: np.ndarray,
    g1_idx: int,
    g2_idx: int,
    n_samples: int = 400,
    seed: int = 123,
) -> dict[str, float]:
    """Explainable one-factor-at-a-time variance sensitivity around a design.

    Quantifies what fraction of tolerance-induced merit variance comes from
    each physical manufacturing uncertainty source.
    """
    rng = np.random.default_rng(seed)
    base_pert = sample_manufacturing_tolerances(n_samples, rng)
    labels = [
        "Element Power Tolerance (d_phi)",
        "Front Bending Tolerance (d_X1)",
        "Rear Bending Tolerance (d_X2)",
        "Air-Gap Alignment (d_gap)",
        "Glass 1 Index Drift (d_n1)",
        "Glass 2 Index Drift (d_n2)",
    ]
    variances: list[float] = []

    for col in range(base_pert.shape[1]):
        scores = np.empty(n_samples, dtype=np.float64)
        for k in range(n_samples):
            p = np.zeros(6, dtype=np.float64)
            p[col] = base_pert[k, col]
            scores[k] = evaluate_optical_merit(
                cont,
                g1_idx,
                g2_idx,
                delta_phi1=float(p[0]),
                delta_x1=float(p[1]),
                delta_x2=float(p[2]),
                delta_gap=float(p[3]),
                delta_n1=float(p[4]),
                delta_n2=float(p[5]),
            )
        variances.append(float(np.var(scores)))

    total_var = sum(variances) + 1e-12
    return {label: 100.0 * var / total_var for label, var in zip(labels, variances)}


def select_knee_index(pareto_objs: np.ndarray) -> int:
    """Select the balanced knee solution closest to the normalized utopia point."""
    mins = pareto_objs.min(axis=0)
    spans = np.maximum(pareto_objs.max(axis=0) - mins, 1e-9)
    normed = (pareto_objs - mins) / spans
    return int(np.argmin(np.linalg.norm(normed, axis=1)))


def save_summary_plot(
    pareto_objs: np.ndarray,
    knee_idx: int,
    sensitivity: dict[str, float],
    output_path: Path,
) -> None:
    """Save a 2-panel visualization of the Pareto trade-off and parameter sensitivity."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Panel 1: Nominal Error vs. Tolerance Degradation Pareto Front
    ax0 = axes[0]
    ax0.plot(
        pareto_objs[:, 0],
        pareto_objs[:, 1],
        "-o",
        color="#1b4f72",
        markersize=4.5,
        linewidth=1.5,
        label="NSGA-II Robust Pareto Front",
    )
    ax0.scatter(
        pareto_objs[0, 0],
        pareto_objs[0, 1],
        color="#c0392b",
        s=90,
        zorder=5,
        label="Best Nominal Design (Fragile)",
    )
    ax0.scatter(
        pareto_objs[knee_idx, 0],
        pareto_objs[knee_idx, 1],
        color="#1e8449",
        marker="*",
        s=190,
        zorder=6,
        label="Recommended Robust Knee",
    )
    ax0.set_xlabel("Nominal Optical Merit Error (lower is better)")
    ax0.set_ylabel("Tolerance Degradation: P95 - Nominal + 0.35*STD")
    ax0.set_title("Multi-Objective Trade-Off: Nominal vs. Robust Optical Design")
    ax0.grid(True, linestyle="--", alpha=0.4)
    ax0.legend(frameon=True, fontsize=8.5)

    # Panel 2: Explainable Tolerance Sensitivity Breakdown
    ax1 = axes[1]
    items = sorted(sensitivity.items(), key=lambda kv: kv[1])
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    ax1.barh(names, vals, color="#2e86c1")
    ax1.set_xlabel("Share of Tolerance Variance (%)")
    ax1.set_title("Explainable Tolerance Sensitivity (Knee Solution)")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mixed-variable NSGA-II demo for robust optical doublet optimization."
    )
    parser.add_argument("--pop-size", type=int, default=60, help="Population size (default: 60).")
    parser.add_argument("--generations", type=int, default=60, help="Number of generations (default: 60).")
    parser.add_argument("--mc-samples", type=int, default=24, help="Tolerance Monte Carlo samples (default: 24).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/robust_optical_pareto.png"),
        help="Path for saving the Pareto front and sensitivity plot.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_mixed_variable_nsga2(
        pop_size=args.pop_size,
        generations=args.generations,
        mc_samples=args.mc_samples,
        seed=args.seed,
    )

    pareto_objs = results["pareto_objs"]
    pareto_cont = results["pareto_cont"]
    pareto_disc = results["pareto_disc"]

    # Keep strictly improving trade-off points (remove duplicates & flat-tail points)
    unique_mask = np.zeros(len(pareto_objs), dtype=bool)
    best_f2_so_far = np.inf
    for i in range(len(pareto_objs)):
        if pareto_objs[i, 1] < best_f2_so_far - 1e-4:
            unique_mask[i] = True
            best_f2_so_far = pareto_objs[i, 1]
    pareto_objs = pareto_objs[unique_mask]
    pareto_cont = pareto_cont[unique_mask]
    pareto_disc = pareto_disc[unique_mask]

    knee_idx = select_knee_index(pareto_objs)
    nom_idx = 0
    rob_idx = len(pareto_objs) - 1

    def describe(idx: int, label: str) -> None:
        c = pareto_cont[idx]
        g1 = GLASS_CATALOG[int(pareto_disc[idx, 0])].name
        g2 = GLASS_CATALOG[int(pareto_disc[idx, 1])].name
        f1, f2 = pareto_objs[idx]
        print(
            f"{label:22s} | Glasses: {g1:6s}/{g2:6s} | "
            f"phi1/phi={c[0]:.2f}, X1={c[1]:+.2f}, X2={c[2]:+.2f}, d={c[3]:.2f} mm | "
            f"Nominal={f1:.4f}, Robustness={f2:.4f}"
        )

    print(f"Found {len(pareto_objs)} non-dominated robust optical designs:")
    describe(nom_idx, "Best Nominal (Fragile)")
    describe(knee_idx, "Balanced Robust Knee")
    describe(rob_idx, "Most Robust Design")

    sensitivity = compute_local_sensitivity(
        pareto_cont[knee_idx],
        int(pareto_disc[knee_idx, 0]),
        int(pareto_disc[knee_idx, 1]),
        seed=args.seed + 1,
    )
    print("\nExplainable Sensitivity Breakdown at Knee Design:")
    for param, pct in sorted(sensitivity.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  - {param:34s}: {pct:5.1f}%")

    save_summary_plot(pareto_objs, knee_idx, sensitivity, args.output)
    print(f"\nSaved Pareto front & sensitivity plot to: {args.output}")


if __name__ == "__main__":
    main()