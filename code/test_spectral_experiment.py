"""Run with python -m unittest -v test_spectral_experiment."""

import math
import unittest
from dataclasses import replace

import numpy as np

from spectral_experiment import (
    DISTANCE_TOL,
    Grid,
    Problem,
    Reference,
    check_candidate,
    finite_difference,
    make_candidates,
    run_on_grid,
    score,
    sine_galerkin,
)


def reference_for(problem):
    return Reference(sine_galerkin(problem, 128), sine_galerkin(problem, 64))


class SpectralChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = Problem(16.0)
        cls.reference = reference_for(cls.problem)
        cls.rows = {
            row["case"]: row for row in run_on_grid(cls.problem, 1599, cls.reference)
        }

    def test_harmonic_levels_and_second_order_convergence(self):
        problem = Problem()
        reference = reference_for(problem)
        np.testing.assert_allclose(reference.values[:3], [1, 3, 5], atol=1e-6, rtol=0)
        errors = []
        for n in (399, 799, 1599):
            row = run_on_grid(problem, n, reference)[0]
            error = max(abs(row[f"lambda{i}"] - reference.values[i]) for i in range(3))
            errors.append(error)
        for coarse, fine in zip(errors, errors[1:]):
            self.assertGreater(coarse / fine, 3.8)
            self.assertLess(coarse / fine, 4.2)

    def test_weighted_spectrum_orthonormality_and_parity(self):
        grid = Grid.build(self.problem, 799)
        spectrum = finite_difference(grid)
        np.testing.assert_allclose(grid.h * spectrum.vectors.T @ spectrum.vectors, np.eye(4), atol=1e-11, rtol=0)
        for k, wave in enumerate(spectrum.vectors.T):
            np.testing.assert_allclose(wave[::-1], (-1)**k * wave, atol=1e-13, rtol=0)

    def test_equal_mix_rayleigh_residual_and_true_distance_on_all_grids(self):
        for n in (399, 799, 1599):
            with self.subTest(n=n):
                row = run_on_grid(self.problem, n, self.reference)[2]
                self.assertGreater(row["gap01"], 0)
                self.assertAlmostEqual(row["rayleigh"], (row["lambda0"] + row["lambda1"]) / 2, places=11)
                self.assertAlmostEqual(row["residual"], row["gap01"] / 2, places=12)
                self.assertAlmostEqual(row["energy_error"], row["gap01"] / 2, places=11)
                self.assertAlmostEqual(row["distance_single"], 1 / math.sqrt(2), places=11)
                self.assertLess(row["distance_cluster"], 1e-11)

    def test_false_accept_is_replaced_by_abstention_with_cluster_acceptance(self):
        mix = self.rows["doublet_mix"]
        self.assertEqual((mix["ordinary"], mix["single"], mix["cluster"]), ("accept", "abstain", "accept"))
        self.assertEqual(mix["ordinary_ritz"], "accept")
        self.assertGreater(mix["distance_bound_single"], DISTANCE_TOL)
        self.assertLess(mix["distance_bound_cluster"], DISTANCE_TOL)
        self.assertEqual(mix["single_reason"], "insufficient_spectral_separation")

    def test_controls_and_wrong_level(self):
        for name in ("ground", "first_excited"):
            row = self.rows[name]
            self.assertEqual((row["ordinary"], row["single"], row["cluster"]), ("accept", "accept", "accept"))
        for name, reason in (
            ("bad_norm", "normalization"), ("bad_boundary", "dirichlet_boundary"),
            ("third_admixture", "resolved_third_mode"),
        ):
            row = self.rows[name]
            self.assertEqual((row["single"], row["cluster"]), ("reject", "reject"))
            self.assertEqual(row["cluster_reason"], reason)
        self.assertAlmostEqual(self.rows["third_admixture"]["distance_cluster"], 0.2)
        wrong = self.rows["wrong_label"]
        self.assertEqual((wrong["ordinary"], wrong["single"], wrong["cluster"]), ("accept", "reject", "accept"))
        self.assertEqual(wrong["single_reason"], "target_overlap_too_small")

    def test_unresolved_reference_gap_does_not_reject_a_correct_state(self):
        grid = Grid.build(self.problem, 799)
        spectrum = finite_difference(grid)
        ground = make_candidates(spectrum, grid)[0]
        values = self.reference.values.copy()
        values[1] += values[1] - values[0]
        mismatched = replace(self.reference, values=values)
        row = check_candidate(ground, grid, spectrum, mismatched)
        self.assertFalse(row["inner_gap_crosscheck_ok"])
        self.assertEqual((row["single"], row["cluster"]), ("abstain", "accept"))

    def test_coincident_numerical_levels_are_treated_as_unresolved(self):
        grid = Grid.build(self.problem, 799)
        spectrum = finite_difference(grid)
        ground = make_candidates(spectrum, grid)[0]
        values = spectrum.values.copy()
        values[1] = values[0]
        unresolved = replace(spectrum, values=values)
        row = check_candidate(ground, grid, unresolved, self.reference)
        self.assertFalse(row["inner_gap_crosscheck_ok"])
        self.assertEqual((row["single"], row["cluster"]), ("abstain", "accept"))

    def test_cluster_abstention_is_not_rejection(self):
        problem = Problem()
        rows = run_on_grid(problem, 399, reference_for(problem))
        self.assertTrue(rows[2]["true_cluster"])
        self.assertEqual(rows[2]["cluster"], "abstain")
        counts = score(rows)[2]
        self.assertEqual(counts["abstain_true"], 1)
        self.assertEqual(counts["false_reject"], 0)

    def test_state_claims_are_invariant_under_global_sign(self):
        grid = Grid.build(self.problem, 799)
        spectrum = finite_difference(grid)
        mix = make_candidates(spectrum, grid)[2]
        row = check_candidate(replace(mix, wave=-mix.wave), grid, spectrum, self.reference)
        self.assertEqual(row["cluster"], "accept")
        self.assertEqual(row["single"], "abstain")
        self.assertAlmostEqual(row["distance_single"], 1 / math.sqrt(2), places=12)


if __name__ == "__main__":
    unittest.main()
