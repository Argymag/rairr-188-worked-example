"""Audit the existing PHYSICS-02 replay and measure its two-case CPU cost."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import spectral_experiment as experiment


DECISIONS = ("true_single", "true_cluster", "ordinary", "ordinary_ritz",
             "single", "single_reason", "cluster", "cluster_reason")
DEMO_EXPECTED = {
    "ground": ("accept", "accept", "accept", "accept"),
    "doublet_mix": ("accept", "accept", "abstain", "accept"),
}


def read_results(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {(r["potential"], r["a"], r["n"], r["case"]): r for r in rows}
    if len(rows) != 126 or len(indexed) != len(rows):
        raise RuntimeError(f"Expected 126 unique case keys in {path.name}")
    return indexed


def audit_replay(archived_path, replayed_path, output):
    archived = read_results(archived_path)
    replayed = read_results(replayed_path)
    if set(archived) != set(replayed):
        raise RuntimeError("Case keys differ from the archive")
    for key, old in archived.items():
        for field in DECISIONS:
            if old[field] != replayed[key][field]:
                raise RuntimeError(f"Decision or label changed for {key}: {field}")

    demo = [replayed[("double_well", "8.0", "1599", name)] for name in DEMO_EXPECTED]
    mixture = demo[1]
    for row in demo:
        actual = tuple(row[name] for name in ("ordinary", "ordinary_ritz", "single", "cluster"))
        if actual != DEMO_EXPECTED[row["case"]]:
            raise RuntimeError(f"Unexpected demo decisions for {row['case']}: {actual}")
    identity_error = abs(float(mixture["residual"]) - float(mixture["gap01"]) / 2)
    if float(mixture["gap01"]) <= 0 or identity_error > float(mixture["fp_allowance"]):
        raise RuntimeError("The replay did not resolve the mixture residual identity")
    if not math.isclose(float(mixture["distance_single"]), 1 / math.sqrt(2), abs_tol=1e-10):
        raise RuntimeError("The replayed mixture geometry is inconsistent")
    if float(mixture["distance_cluster"]) > 1e-10:
        raise RuntimeError("The replayed mixture lies outside the discrete doublet")
    experiment.write_csv(output / "two-case-results.csv", demo)
    return {
        "matching_case_keys": len(replayed),
        "matching_fields_per_case": list(DECISIONS),
        "mixture_residual_identity_error": identity_error,
    }


def ordinary_against_ritz(candidate, grid, reference):
    """Run just the fixed checks required to emit the archived ordinary_ritz label."""
    norm_error = abs(grid.boundary_norm(candidate.wave) - 1)
    boundary_error = float(max(abs(candidate.wave[[0, -1]])))
    u = candidate.wave.copy()
    u[[0, -1]] = 0
    u /= grid.norm(u[1:-1])
    energy = grid.quotient(u)
    residual = grid.norm(grid.apply(u) - energy * u[1:-1])
    energy_error = abs(energy - reference.values[candidate.target])
    passed = (norm_error <= experiment.NORM_TOL and boundary_error <= experiment.BOUNDARY_TOL
              and residual <= experiment.RESIDUAL_TOL and energy_error <= experiment.ENERGY_TOL)
    return "accept" if passed else "reject"


def measure(task, rounds, block):
    wall_start = perf_counter_ns()
    cpu_start = process_time_ns()
    for _ in range(rounds):
        task()
    cpu_ns = process_time_ns() - cpu_start
    wall_ns = perf_counter_ns() - wall_start
    return {"block": block, "iterations": rounds, "wall_ns": wall_ns, "cpu_ns": cpu_ns}


def run_timing(output, replayed_csv):
    problem = experiment.Problem(8.0)

    def prepare_reference():
        return experiment.Reference(experiment.sine_galerkin(problem, 128),
                                    experiment.sine_galerkin(problem, 64))

    def prepare_grid_spectrum():
        grid = experiment.Grid.build(problem, 1599)
        return grid, experiment.finite_difference(grid)

    reference = prepare_reference()
    grid, spectrum = prepare_grid_spectrum()
    cases = experiment.make_candidates(spectrum, grid)
    selected = tuple(case for case in cases if case.name in DEMO_EXPECTED)
    for case in cases:
        full = experiment.check_candidate(case, grid, spectrum, reference)
        if ordinary_against_ritz(case, grid, reference) != full["ordinary_ritz"]:
            raise RuntimeError(f"Fixed-only timing baseline diverges on {case.name}")

    def fixed_only():
        return tuple(ordinary_against_ritz(case, grid, reference) for case in selected)

    def archived_full():
        return tuple(experiment.check_candidate(case, grid, spectrum, reference) for case in selected)

    methods = (("fixed_only", fixed_only), ("archived_full", archived_full))
    audit = read_results(replayed_csv)
    for case, row in zip(selected, archived_full(), strict=True):
        expected = audit[("double_well", "8.0", "1599", case.name)]
        for field in ("ordinary", "ordinary_ritz", "single", "cluster"):
            if row[field] != expected[field]:
                raise RuntimeError(f"The timed output differs from the replay for {case.name}")

    rows = []
    for name, task in (("ritz_reference_setup", prepare_reference),
                       ("grid_spectrum_setup", prepare_grid_spectrum)):
        for block in range(1, 22):
            rows.append({"phase": name, "position": 1, **measure(task, 10, block)})

    for _, task in methods:
        for _ in range(50):
            task()
    for block in range(1, 22):
        order = methods if block % 2 else methods[::-1]
        for position, (name, task) in enumerate(order, start=1):
            rows.append({"phase": name, "position": position, **measure(task, 500, block)})
    experiment.write_csv(output / "timing-blocks.csv", rows)

    def per_iteration_ms(row, key):
        return row[key] / row["iterations"] / 1e6

    timing = {}
    for phase in dict.fromkeys(row["phase"] for row in rows):
        group = [row for row in rows if row["phase"] == phase]
        timing[phase] = {f"{stat}_{clock.removesuffix('_ns')}_ms": function(
            per_iteration_ms(row, clock) for row in group)
            for clock in ("wall_ns", "cpu_ns")
            for stat, function in (("median", statistics.median), ("min", min), ("max", max))}

    timing["paired_full_minus_fixed"] = {}
    for clock in ("wall_ns", "cpu_ns"):
        deltas = []
        for block in range(1, 22):
            paired = {row["phase"]: per_iteration_ms(row, clock) for row in rows
                      if row["block"] == block}
            deltas.append(paired["archived_full"] - paired["fixed_only"])
        for stat, function in (("median", statistics.median), ("min", min), ("max", max)):
            timing["paired_full_minus_fixed"][f"{stat}_{clock.removesuffix('_ns')}_ms"] = function(deltas)
    return timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived", required=True, type=Path)
    parser.add_argument("--replayed", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = {"audit": audit_replay(args.archived, args.replayed, args.output),
              "timing_ms": run_timing(args.output, args.replayed)}
    (args.output / "timing-summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
