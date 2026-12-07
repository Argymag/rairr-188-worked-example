"""Reproduce a CPU experiment on mistaking a doublet mixture for one state."""

import argparse
import csv
import json
import math
import os
import platform
import statistics
import sys
import tracemalloc
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
import scipy
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.special import roots_legendre


HALF_WIDTH = 5.0
WELL_POSITION = 1.5
SIZES = (399, 799, 1599)
STRENGTHS = (0.5, 2.0, 4.0, 8.0, 16.0)
NORM_TOL = 1e-8
BOUNDARY_TOL = 1e-10
RESIDUAL_TOL = 1e-3
ENERGY_TOL = 1e-3
DISTANCE_TOL = 0.05
RELATIVE_GAP_TOL = 0.05
EPS = np.finfo(float).eps


@dataclass(frozen=True)
class Problem:
    strength: float | None = None

    @property
    def name(self):
        return "harmonic" if self.strength is None else "double_well"

    @property
    def barrier(self):
        return None if self.strength is None else self.strength * WELL_POSITION**4

    def potential(self, x):
        if self.strength is None:
            return x**2
        return self.strength * (x**2 - WELL_POSITION**2)**2


@dataclass(frozen=True)
class Grid:
    x: np.ndarray
    h: float
    potential: np.ndarray

    @classmethod
    def build(cls, problem, n):
        h = 2 * HALF_WIDTH / (n + 1)
        x = (np.arange(n + 2) - (n + 1) / 2) * h
        return cls(x, h, problem.potential(x[1:-1]))

    def norm(self, u):
        return float(np.linalg.norm(u) * math.sqrt(self.h))

    def boundary_norm(self, u):
        # Trapezoidal endpoints. For a Dirichlet candidate this equals the interior norm.
        return math.sqrt(self.h * (u[1:-1] @ u[1:-1] + (u[0]**2 + u[-1]**2) / 2))

    def apply(self, u):
        return -np.diff(u, n=2) / self.h**2 + self.potential * u[1:-1]

    def quotient(self, u):
        # Equivalent positive quadratic form for the zero-endpoint stencil.
        derivative = np.diff(u) / self.h
        return float(self.h * (derivative @ derivative + self.potential @ u[1:-1]**2))


@dataclass(frozen=True)
class Spectrum:
    values: np.ndarray
    vectors: np.ndarray
    allowance: float


@dataclass(frozen=True)
class Reference:
    values: np.ndarray
    coarse_values: np.ndarray


@dataclass(frozen=True)
class Candidate:
    name: str
    wave: np.ndarray
    target: int
    true_state: bool
    true_cluster: bool


def finite_difference(grid):
    inverse_h2 = 1 / grid.h**2
    diagonal = 2 * inverse_h2 + grid.potential
    off_diagonal = np.full(diagonal.size - 1, -inverse_h2)
    _, raw = eigh_tridiagonal(
        diagonal, off_diagonal, select="i", select_range=(0, 3), lapack_driver="stebz"
    )
    vectors = np.zeros((grid.x.size, 4))
    for k, v in enumerate(raw.T):
        # Reflection sectors fix orientation even when the eigensolver mixes a close pair.
        parity = v + (-1)**k * v[::-1]
        vectors[1:-1, k] = parity / grid.norm(parity)
    values = np.array([grid.quotient(v) for v in vectors.T])
    residuals = [
        grid.norm(grid.apply(v) - energy * v[1:-1])
        for energy, v in zip(values, vectors.T)
    ]
    if values[2] <= max(values[:2]) or values[3] <= values[2]:
        raise ArithmeticError("The computation did not resolve the order of the exterior modes")
    # Empirical numerical safety allowance, not a roundoff enclosure.
    scale = 4 * inverse_h2 + np.max(np.abs(grid.potential))
    allowance = max(64 * EPS * scale, 4 * max(residuals))
    return Spectrum(values, vectors, float(allowance))


def sine_galerkin(problem, modes):
    """Independent continuum-basis Ritz calculation with floating-point quadrature."""
    nodes, weights = roots_legendre(3 * modes)
    x = HALF_WIDTH * nodes
    k = np.arange(1, modes + 1)
    sine = np.sin(np.pi * np.outer((nodes + 1) / 2, k)) / math.sqrt(HALF_WIDTH)
    weighted_potential = HALF_WIDTH * weights * problem.potential(x)
    values = []
    for parity in (0, 1):
        basis = sine[:, parity::2]
        matrix = basis.T @ (weighted_potential[:, None] * basis)
        matrix = (matrix + matrix.T) / 2
        matrix += np.diag((np.pi * k[parity::2] / (2 * HALF_WIDTH))**2)
        values.extend(eigh(matrix, eigvals_only=True, subset_by_index=(0, 1)))
    return np.sort(values)


def make_candidates(spectrum, grid):
    ground, first, third, _ = spectrum.vectors.T
    bad_boundary = ground.copy()
    bad_boundary[0] = 0.02
    bad_boundary /= grid.boundary_norm(bad_boundary)
    return (
        Candidate("ground", ground, 0, True, True),
        Candidate("first_excited", first, 1, True, True),
        Candidate("doublet_mix", (ground + first) / math.sqrt(2), 0, False, True),
        Candidate("wrong_label", first, 0, False, True),
        Candidate("bad_norm", 1.1 * ground, 0, False, False),
        Candidate("third_admixture", math.sqrt(0.96) * ground + 0.2 * third, 0, False, False),
        Candidate("bad_boundary", bad_boundary, 0, False, False),
    )


def gap_resolved(grid_gap, coarse_gap, fine_gap, allowance):
    discrepancy = max(abs(grid_gap - fine_gap), abs(fine_gap - coarse_gap), allowance)
    return min(grid_gap, fine_gap) > 0 and discrepancy <= RELATIVE_GAP_TOL * min(grid_gap, fine_gap)


def check_candidate(candidate, grid, spectrum, reference):
    values = spectrum.values
    gap01 = values[1] - values[0]
    gap12 = values[2] - max(values[:2])
    gap23 = values[3] - values[2]
    fine_gaps = np.diff(reference.values)
    coarse_gaps = np.diff(reference.coarse_values)
    margin = spectrum.allowance
    inner_resolved = gap_resolved(gap01, coarse_gaps[0], fine_gaps[0], margin)
    outer_resolved = gap_resolved(gap12, coarse_gaps[1], fine_gaps[1], margin)
    third_resolved = gap_resolved(gap23, coarse_gaps[2], fine_gaps[2], margin)
    norm_error = abs(grid.boundary_norm(candidate.wave) - 1)
    boundary_error = float(max(abs(candidate.wave[[0, -1]])))

    # For an invalid boundary the following quantities are diagnostic only:
    # evaluate its interior after imposing the grid operator's Dirichlet endpoints.
    u = candidate.wave.copy()
    u[[0, -1]] = 0
    u /= grid.norm(u[1:-1])
    energy = grid.quotient(u)
    residual = grid.norm(grid.apply(u) - energy * u[1:-1])
    energy_error = abs(energy - values[candidate.target])
    independent_energy_error = abs(energy - reference.values[candidate.target])
    coeffs = grid.h * (spectrum.vectors.T @ u)
    basis = spectrum.vectors
    state_distance = grid.norm(u - coeffs[candidate.target] * basis[:, candidate.target])
    cluster_distance = grid.norm(u - basis[:, :2] @ coeffs[:2])

    # All omitted levels are at or above the third level for either claim.
    sep_cluster = max(0.0, values[2] - energy - margin)
    sep_single = min(sep_cluster, max(0.0, abs(values[1 - candidate.target] - energy) - margin))
    bound_single = min(1.0, (residual + margin) / sep_single) if sep_single > 0 else 1.0
    bound_cluster = min(1.0, (residual + margin) / sep_cluster) if sep_cluster > 0 else 1.0

    # A resolved third mode provides a positive witness for rejection.
    third_isolation = min(gap12, gap23) - margin
    third_lower = 0.0
    if outer_resolved and third_resolved and third_isolation > 0:
        third_lower = max(0.0, abs(coeffs[2]) - math.sqrt(2) * margin / third_isolation)
    # The component along the claimed eigenvector contributes to the residual.
    target_distance_in_energy = max(0.0, energy_error - margin)
    overlap_upper = (
        min(1.0, (residual + margin) / target_distance_in_energy)
        if target_distance_in_energy > 0
        else 1.0
    )

    failure = None
    if norm_error > NORM_TOL:
        failure = "normalization"
    elif boundary_error > BOUNDARY_TOL:
        failure = "dirichlet_boundary"

    basic_ok = failure is None and residual <= RESIDUAL_TOL
    ordinary = "accept" if basic_ok and energy_error <= ENERGY_TOL else "reject"
    ordinary_ritz = "accept" if basic_ok and independent_energy_error <= ENERGY_TOL else "reject"

    if failure:
        single, why_single = "reject", failure
        cluster, why_cluster = "reject", failure
    else:
        if third_lower > DISTANCE_TOL:
            single, why_single = "reject", "resolved_third_mode"
        elif inner_resolved and target_distance_in_energy > ENERGY_TOL:
            single, why_single = "reject", "energy_mismatch"
        elif inner_resolved and overlap_upper < math.sqrt(1 - DISTANCE_TOL**2):
            single, why_single = "reject", "target_overlap_too_small"
        elif inner_resolved and outer_resolved and energy_error + margin <= ENERGY_TOL and bound_single <= DISTANCE_TOL:
            single, why_single = "accept", "residual_separates_target"
        else:
            single, why_single = "abstain", "insufficient_spectral_separation"

        if third_lower > DISTANCE_TOL:
            cluster, why_cluster = "reject", "resolved_third_mode"
        elif outer_resolved and bound_cluster <= DISTANCE_TOL:
            cluster, why_cluster = "accept", "residual_separates_cluster"
        else:
            cluster, why_cluster = "abstain", "insufficient_external_separation"

    return {
        "case": candidate.name,
        "claimed_index": candidate.target,
        "true_single": candidate.true_state,
        "true_cluster": candidate.true_cluster,
        "norm_error": norm_error,
        "boundary_error": boundary_error,
        "rayleigh": energy,
        "residual": residual,
        "energy_error": energy_error,
        "energy_error_vs_ritz": independent_energy_error,
        "distance_single": state_distance,
        "distance_cluster": cluster_distance,
        "distance_bound_single": bound_single,
        "distance_bound_cluster": bound_cluster,
        "separation_single": sep_single,
        "separation_cluster": sep_cluster,
        "third_overlap": abs(coeffs[2]),
        "third_overlap_lower": third_lower,
        "target_overlap_upper": overlap_upper,
        "inner_gap_crosscheck_ok": inner_resolved,
        "outer_gap_crosscheck_ok": outer_resolved,
        "ordinary": ordinary,
        "ordinary_ritz": ordinary_ritz,
        "single": single,
        "single_reason": why_single,
        "cluster": cluster,
        "cluster_reason": why_cluster,
    }


def run_on_grid(problem, n, reference):
    grid = Grid.build(problem, n)
    spectrum = finite_difference(grid)
    values = spectrum.values
    gap01 = values[1] - values[0]
    gap12 = values[2] - max(values[:2])
    ref_gap01, ref_gap12 = np.diff(reference.values)[:2]
    common = {
        "potential": problem.name,
        "a": problem.strength,
        "barrier": problem.barrier,
        "n": n,
        "h": grid.h,
        "lambda0": values[0],
        "lambda1": values[1],
        "lambda2": values[2],
        "lambda3": values[3],
        "gap01": gap01,
        "gap12": gap12,
        "ref_lambda0": reference.values[0],
        "ref_lambda1": reference.values[1],
        "ref_lambda2": reference.values[2],
        "ref_gap01": ref_gap01,
        "ref_gap12": ref_gap12,
        "abs_gap01_diff": abs(gap01 - ref_gap01),
        "ref_gap01_change_64_to_128": abs(ref_gap01 - np.diff(reference.coarse_values)[0]),
        "fp_allowance": spectrum.allowance,
    }
    return [
        common | check_candidate(candidate, grid, spectrum, reference)
        for candidate in make_candidates(spectrum, grid)
    ]


def disposition(decision, correct_claim):
    if decision == "abstain":
        return "abstain_true" if correct_claim else "abstain_false"
    if decision == "accept":
        return "true_accept" if correct_claim else "false_accept"
    return "false_reject" if correct_claim else "true_reject"


def score(rows):
    counts = []
    for method, truth in (
        ("ordinary", "true_single"), ("single", "true_single"),
        ("cluster", "true_cluster"), ("ordinary_ritz", "true_single"),
    ):
        decisions = Counter(disposition(row[method], row[truth]) for row in rows)
        counts.append({"method": method} | {
            name: decisions[name]
            for name in ("true_accept", "false_accept", "true_reject", "false_reject", "abstain_true", "abstain_false")
        })
    return counts


def peak_process_mib():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                *[(name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage",
                )],
            ]

        get_current_process = ctypes.windll.kernel32.GetCurrentProcess
        get_current_process.restype = wintypes.HANDLE
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if get_memory(get_current_process(), ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / 2**20
        return None
    try:
        import resource
    except ImportError:
        return None
    units = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * units / 2**20


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(output, repeats):
    output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    rows, timings, references = [], [], []
    for problem in (Problem(), *(Problem(a) for a in STRENGTHS)):
        reference_start = perf_counter()
        reference = Reference(sine_galerkin(problem, 128), sine_galerkin(problem, 64))
        references.append({
            "potential": problem.name,
            "a": problem.strength,
            "sine_64_and_128_ms": 1000 * (perf_counter() - reference_start),
        })
        for n in SIZES:
            samples = []
            first = run_on_grid(problem, n, reference)
            for _ in range(repeats):
                trial_start = perf_counter()
                run_on_grid(problem, n, reference)
                samples.append(1000 * (perf_counter() - trial_start))
            tracemalloc.start()
            try:
                run_on_grid(problem, n, reference)
                _, traced = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            rows.extend(first)
            timings.append({
                "potential": problem.name, "a": problem.strength, "n": n, "repeats": repeats,
                "median_ms": statistics.median(samples), "min_ms": min(samples),
                "max_ms": max(samples), "traced_peak_KiB": traced / 1024,
            })
    scores = score(rows)
    mixes = [row for row in rows if row["case"] == "doublet_mix"]
    false_accepts_avoided = [
        row for row in mixes
        if row["gap01"] > 0 and row["ordinary"] == "accept"
        and row["single"] == "abstain" and row["cluster"] == "accept"
    ]
    identity_error = max(abs(row["residual"] - row["gap01"] / 2) for row in mixes)
    identity_ok = all(
        abs(row["residual"] - row["gap01"] / 2) <= row["fp_allowance"] for row in mixes
    )
    positives_ok = all(
        row["single"] == "accept" for row in rows if row["true_single"]
    )
    contamination_ok = all(
        row["single"] == row["cluster"] == "reject"
        for row in rows if row["case"] in {"bad_norm", "bad_boundary", "third_admixture"}
    )
    calibration = next(
        row for row in rows if row["potential"] == "harmonic" and row["n"] == max(SIZES)
    )
    harmonic_error = float(max(abs(calibration[f"lambda{i}"] - (2 * i + 1)) for i in range(3)))
    diagnostic_ok = identity_ok and positives_ok and contamination_ok and harmonic_error < 1e-4
    if diagnostic_ok and false_accepts_avoided:
        verdict = "EXPERIMENT CONFIRMED"
    elif diagnostic_ok and not any(row["ordinary"] == "accept" for row in mixes):
        verdict = "HYPOTHESIS REJECTED"
    else:
        verdict = "INCONCLUSIVE"
    summary = {
        "verdict": verdict,
        "rows": len(rows),
        "mix_cases_with_false_accept_prevented": len(false_accepts_avoided),
        "mix_cases_also_accepted_with_ritz_energy": sum(
            row["ordinary_ritz"] == "accept" for row in false_accepts_avoided
        ),
        "mix_identity_max_absolute_error": identity_error,
        "checks": {
            "identity_consistent_at_working_precision": identity_ok,
            "all_correct_state_controls_accepted": positives_ok,
            "all_norm_boundary_and_third_controls_rejected": contamination_ok,
            "harmonic_error_under_1e-4": harmonic_error < 1e-4,
        },
        "harmonic_max_error_first_three_vs_line_on_finest_grid": harmonic_error,
        "scores": scores,
        "runtime_s_including_repeats_and_tracing_excluding_plots": perf_counter() - start,
        "peak_process_working_set_MiB": peak_process_mib(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "os": platform.platform(),
        "blas_thread_environment": {
            name: os.environ[name] for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
        },
        "thresholds": {
            "norm": NORM_TOL, "boundary": BOUNDARY_TOL, "residual": RESIDUAL_TOL,
            "energy": ENERGY_TOL, "distance": DISTANCE_TOL, "relative_gap": RELATIVE_GAP_TOL,
        },
    }
    write_csv(output / "results.csv", rows)
    write_csv(output / "timings.csv", timings)
    write_csv(output / "reference_timings.csv", references)
    write_csv(output / "decision_counts.csv", scores)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    print(json.dumps(run_experiment(args.output, args.repeats), indent=2))


if __name__ == "__main__":
    main()
