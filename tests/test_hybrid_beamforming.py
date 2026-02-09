"""Tests for hybrid beamforming algorithms."""

import numpy as np
import pytest
from src.antenna_array import UniformLinearArray
from src.channel_model import generate_channel_matrix
from src.hybrid_beamforming import (
    optimal_digital_precoder, analog_beam_steering,
    omp_hybrid_precoder, omp_hybrid_combiner,
    alternating_minimization_precoder,
    compute_spectral_efficiency, spectral_efficiency_vs_snr,
)


class TestOptimalDigital:

    def setup_method(self):
        self.rng = np.random.default_rng(42)
        tx = UniformLinearArray(32, 0.5)
        rx = UniformLinearArray(16, 0.5)
        self.H, _ = generate_channel_matrix(
            tx, rx, 28.0, 80.0, 78.0, 1.5,
            los=True, aod_los=np.radians(15), aoa_los=np.radians(-20),
            rng=self.rng,
        )

    def test_precoder_shape(self):
        """F_opt should have shape (N_t, N_s)."""
        F, W = optimal_digital_precoder(self.H, 2)
        assert F.shape == (32, 2)
        assert W.shape == (16, 2)

    def test_precoder_orthonormal_columns(self):
        """F_opt should have orthonormal columns."""
        F, _ = optimal_digital_precoder(self.H, 2)
        I_approx = F.conj().T @ F
        np.testing.assert_allclose(I_approx, np.eye(2), atol=1e-10)


class TestOMPHybrid:

    def setup_method(self):
        self.rng = np.random.default_rng(42)
        self.tx = UniformLinearArray(32, 0.5)
        self.rx = UniformLinearArray(16, 0.5)
        self.H, _ = generate_channel_matrix(
            self.tx, self.rx, 28.0, 80.0, 78.0, 1.5,
            los=True, aod_los=np.radians(15), aoa_los=np.radians(-20),
            rng=self.rng,
        )
        self.N_RF = 4
        self.N_s = 2

    def test_frf_shape(self):
        """F_RF should have shape (N_t, N_RF)."""
        F_RF, F_BB = omp_hybrid_precoder(self.H, self.tx, self.N_RF, self.N_s)
        assert F_RF.shape == (32, 4)

    def test_fbb_shape(self):
        """F_BB should have shape (N_RF, N_s)."""
        F_RF, F_BB = omp_hybrid_precoder(self.H, self.tx, self.N_RF, self.N_s)
        assert F_BB.shape == (4, 2)

    def test_frf_unit_modulus(self):
        """All entries of F_RF should have magnitude 1/sqrt(N_t)."""
        F_RF, _ = omp_hybrid_precoder(self.H, self.tx, self.N_RF, self.N_s)
        expected_mag = 1.0 / np.sqrt(32)
        np.testing.assert_allclose(np.abs(F_RF), expected_mag, atol=1e-10)

    def test_power_constraint(self):
        """||F_RF @ F_BB||_F^2 should equal N_s."""
        F_RF, F_BB = omp_hybrid_precoder(self.H, self.tx, self.N_RF, self.N_s)
        total_power = np.linalg.norm(F_RF @ F_BB, 'fro') ** 2
        np.testing.assert_allclose(total_power, self.N_s, atol=0.01)


class TestAltMinHybrid:

    def setup_method(self):
        self.rng = np.random.default_rng(42)
        self.tx = UniformLinearArray(32, 0.5)
        self.rx = UniformLinearArray(16, 0.5)
        self.H, _ = generate_channel_matrix(
            self.tx, self.rx, 28.0, 80.0, 78.0, 1.5,
            los=True, aod_los=np.radians(15), aoa_los=np.radians(-20),
            rng=self.rng,
        )

    def test_same_shapes_as_omp(self):
        """Alt-Min should return same shapes as OMP."""
        F_RF, F_BB = alternating_minimization_precoder(self.H, self.tx, 4, 2)
        assert F_RF.shape == (32, 4)
        assert F_BB.shape == (4, 2)

    def test_frf_unit_modulus(self):
        """Alt-Min F_RF should have unit-modulus entries."""
        F_RF, _ = alternating_minimization_precoder(self.H, self.tx, 4, 2)
        expected_mag = 1.0 / np.sqrt(32)
        np.testing.assert_allclose(np.abs(F_RF), expected_mag, atol=1e-10)


class TestSpectralEfficiency:

    def setup_method(self):
        self.rng = np.random.default_rng(42)
        self.tx = UniformLinearArray(32, 0.5)
        self.rx = UniformLinearArray(16, 0.5)
        self.H, _ = generate_channel_matrix(
            self.tx, self.rx, 28.0, 80.0, 78.0, 1.5,
            los=True, aod_los=np.radians(15), aoa_los=np.radians(-20),
            rng=self.rng,
        )

    def test_se_nonnegative(self):
        """Spectral efficiency should be >= 0."""
        F, W = optimal_digital_precoder(self.H, 2)
        for snr_db in [-20, -10, 0, 10, 20]:
            noise_power = 10.0 ** (-snr_db / 10.0)
            se = compute_spectral_efficiency(self.H, F, W, noise_power, 2)
            assert se >= 0

    def test_se_monotone_in_snr(self):
        """SE should increase with SNR."""
        F, W = optimal_digital_precoder(self.H, 2)
        se_values = []
        for snr_db in [-10, 0, 10, 20]:
            noise_power = 10.0 ** (-snr_db / 10.0)
            se = compute_spectral_efficiency(self.H, F, W, noise_power, 2)
            se_values.append(se)
        # Check monotonicity (allow small numerical tolerance)
        for i in range(len(se_values) - 1):
            assert se_values[i + 1] >= se_values[i] - 0.01

    def test_optimal_beats_hybrid(self):
        """Optimal digital SE >= OMP hybrid SE at moderate SNR."""
        noise_power = 10.0 ** (-10.0 / 10.0)  # 10 dB SNR

        F_opt, W_opt = optimal_digital_precoder(self.H, 2)
        se_opt = compute_spectral_efficiency(self.H, F_opt, W_opt, noise_power, 2)

        F_RF, F_BB = omp_hybrid_precoder(self.H, self.tx, 4, 2)
        W_RF, W_BB = omp_hybrid_combiner(self.H, F_RF, F_BB, self.rx, 4, 2)
        F_total = F_RF @ F_BB
        W_total = W_RF @ W_BB
        se_omp = compute_spectral_efficiency(self.H, F_total, W_total, noise_power, 2)

        assert se_opt >= se_omp - 0.1  # small tolerance

    def test_spectral_efficiency_vs_snr_keys(self):
        """spectral_efficiency_vs_snr should return correct keys."""
        snr_range = np.array([-10, 0, 10])
        results = spectral_efficiency_vs_snr(
            self.H, self.tx, self.rx, snr_range, 4, 2,
        )
        expected_keys = {'snr_db', 'optimal_digital', 'omp_hybrid',
                         'alt_min_hybrid', 'analog_only'}
        assert set(results.keys()) == expected_keys
        for key in expected_keys:
            assert len(results[key]) == 3
