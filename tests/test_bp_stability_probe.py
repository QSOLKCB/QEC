"""
Tests for v11.0.0 — BP Stability Probe and BP Instability Estimate.

Covers:
  - deterministic behavior
  - valid metric ranges
  - trials=0 edge case
  - no input mutation
  - Jacobian spectral radius estimation
"""

from unittest.mock import patch

import numpy as np

from qec.decoder.stability_probe import BPStabilityProbe, estimate_bp_instability


def _make_small_ldpc():
    """Small (4, 8) LDPC-like matrix."""
    H = np.array([
        [1, 1, 1, 0, 1, 0, 0, 0],
        [0, 1, 0, 1, 0, 1, 1, 0],
        [1, 0, 0, 1, 0, 0, 1, 1],
        [0, 0, 1, 0, 1, 1, 0, 1],
    ], dtype=np.float64)
    return H


class TestBPStabilityProbe:
    def test_result_structure(self):
        H = _make_small_ldpc()
        probe = BPStabilityProbe(trials=10, iterations=5, seed=42)
        result = probe.probe(H)

        assert "bp_stability_score" in result
        assert "divergence_rate" in result
        assert "stagnation_rate" in result
        assert "oscillation_score" in result
        assert "average_iterations" in result

    def test_deterministic(self):
        H = _make_small_ldpc()
        probe = BPStabilityProbe(trials=10, iterations=5, seed=42)
        r1 = probe.probe(H)
        r2 = probe.probe(H)

        assert r1 == r2

    def test_valid_ranges(self):
        H = _make_small_ldpc()
        probe = BPStabilityProbe(trials=20, iterations=5, seed=42)
        result = probe.probe(H)

        assert 0.0 <= result["bp_stability_score"] <= 1.0
        assert 0.0 <= result["divergence_rate"] <= 1.0
        assert 0.0 <= result["stagnation_rate"] <= 1.0
        assert result["oscillation_score"] >= 0.0
        assert result["average_iterations"] == 1.0

    def test_degree_one_check_does_not_force_infinite_decision(self):
        probe = BPStabilityProbe(iterations=3)
        # Positive LLR conflicts with the requested syndrome. A degree-one
        # check has no peer message and must leave the decision finite.
        result = probe._run_min_sum(
            np.ones((1, 1)), 1, 1, np.ones(1), np.array([2.0]), [[0]], [[0]],
        )
        assert result == (False, 3, 0.0, False)

    def test_cutoff_is_distinct_from_exhausting_iterations(self):
        H = np.ones((1, 2))
        for limit in (1, 3):
            probe = BPStabilityProbe(trials=3, iterations=limit)
            # Equal LLRs cancel for an odd syndrome. Only the large pair
            # exceeds the magnitude cutoff, including on the last iteration.
            def trial(llr):
                return probe._run_min_sum(
                    H, 1, 2, np.ones(1), np.full(2, llr), [[0, 1]], [[0], [0]],
                )
            stalled = trial(2.0)
            runaway = trial(2e6)
            assert stalled == (False, limit, 0.0, False)
            assert runaway == (False, 1, 0.0, True)
            with patch.object(probe, "_run_min_sum", side_effect=[stalled, stalled, runaway]) as run:
                result = probe.probe(H)
            assert run.call_count == 3
            assert result["stagnation_rate"] == round(2 / 3, 12)
            assert result["divergence_rate"] == round(1 / 3, 12)

    def test_trials_zero(self):
        H = _make_small_ldpc()
        probe = BPStabilityProbe(trials=0, iterations=5, seed=42)
        result = probe.probe(H)

        assert result["bp_stability_score"] == 1.0
        assert result["divergence_rate"] == 0.0
        assert result["stagnation_rate"] == 0.0
        assert result["oscillation_score"] == 0.0
        assert result["average_iterations"] == 0.0

    def test_no_input_mutation(self):
        H = _make_small_ldpc()
        H_copy = H.copy()
        probe = BPStabilityProbe(trials=10, iterations=5, seed=42)
        probe.probe(H)

        np.testing.assert_array_equal(H, H_copy)

    def test_empty_matrix(self):
        H = np.zeros((0, 0), dtype=np.float64)
        probe = BPStabilityProbe(trials=5, iterations=5, seed=42)
        result = probe.probe(H)

        assert result["bp_stability_score"] == 1.0

    def test_different_seeds_may_differ(self):
        H = _make_small_ldpc()
        probe1 = BPStabilityProbe(trials=20, iterations=5, seed=1)
        probe2 = BPStabilityProbe(trials=20, iterations=5, seed=999)
        r1 = probe1.probe(H)
        r2 = probe2.probe(H)

        # Different seeds may produce different results
        # (but both should be valid)
        assert 0.0 <= r1["bp_stability_score"] <= 1.0
        assert 0.0 <= r2["bp_stability_score"] <= 1.0


class TestEstimateBPInstability:
    def test_result_structure(self):
        H = _make_small_ldpc()
        result = estimate_bp_instability(H, seed=42)

        assert "jacobian_spectral_radius_est" in result
        assert isinstance(result["jacobian_spectral_radius_est"], float)

    def test_deterministic(self):
        H = _make_small_ldpc()
        r1 = estimate_bp_instability(H, seed=42)
        r2 = estimate_bp_instability(H, seed=42)

        assert r1 == r2

    def test_no_input_mutation(self):
        H = _make_small_ldpc()
        H_copy = H.copy()
        estimate_bp_instability(H, seed=42)

        np.testing.assert_array_equal(H, H_copy)

    def test_empty_matrix(self):
        H = np.zeros((0, 0), dtype=np.float64)
        result = estimate_bp_instability(H, seed=42)

        assert result["jacobian_spectral_radius_est"] == 0.0

    def test_unit_radius_on_four_cycle(self):
        # Every directed edge has one predecessor, so J is a permutation.
        result = estimate_bp_instability(np.ones((2, 2)), seed=42)
        assert result["jacobian_spectral_radius_est"] == 1.0
