"""Tests for 3GPP TR 38.901 channel model."""

import numpy as np
import pytest
from src.antenna_array import UniformLinearArray
from src.channel_model import (
    compute_path_loss, determine_los_probability,
    generate_large_scale_params, generate_cluster_delays,
    generate_cluster_powers, generate_channel_matrix,
    UMI_LOS_PARAMS, UMI_NLOS_PARAMS,
)


class TestPathLoss:

    def test_los_known_value(self):
        """LOS path loss at d=100m, fc=28GHz should be ~103.3 dB."""
        pl = compute_path_loss(100.0, 28.0, h_ut=1.5, los=True)
        # 32.4 + 21.0*log10(100) + 20.0*log10(28) = 32.4 + 42.0 + 28.94 = 103.34
        assert abs(pl - 103.34) < 0.5

    def test_nlos_greater_than_los(self):
        """NLOS path loss should exceed LOS at same distance."""
        pl_los = compute_path_loss(80.0, 28.0, los=True)
        pl_nlos = compute_path_loss(80.0, 28.0, los=False)
        assert pl_nlos > pl_los

    def test_path_loss_increases_with_distance(self):
        """Path loss should increase with distance."""
        pl_near = compute_path_loss(50.0, 28.0, los=True)
        pl_far = compute_path_loss(200.0, 28.0, los=True)
        assert pl_far > pl_near

    def test_path_loss_increases_with_frequency(self):
        """Path loss should increase with carrier frequency."""
        pl_low = compute_path_loss(100.0, 28.0, los=True)
        pl_high = compute_path_loss(100.0, 39.0, los=True)
        assert pl_high > pl_low

    def test_minimum_distance(self):
        """Path loss should handle d < 1m gracefully."""
        pl = compute_path_loss(0.1, 28.0, los=True)
        assert np.isfinite(pl)


class TestLOSProbability:

    def test_close_range_is_los(self):
        """Very close distance should have ~1.0 LOS probability."""
        p = determine_los_probability(5.0)
        assert p > 0.9

    def test_far_range_low_probability(self):
        """Far distance should have lower LOS probability."""
        p_near = determine_los_probability(10.0)
        p_far = determine_los_probability(200.0)
        assert p_far < p_near

    def test_zero_distance(self):
        """Zero distance should return 1.0."""
        assert determine_los_probability(0.0) == 1.0


class TestChannelGeneration:

    def setup_method(self):
        self.tx = UniformLinearArray(32, 0.5)
        self.rx = UniformLinearArray(16, 0.5)
        self.rng = np.random.default_rng(42)

    def test_channel_matrix_shape(self):
        """H should have shape (N_r, N_t)."""
        H, _ = generate_channel_matrix(
            self.tx, self.rx, 28.0, 80.0, 78.0, 1.5,
            los=True, aod_los=np.radians(15), aoa_los=np.radians(-20),
            rng=self.rng,
        )
        assert H.shape == (16, 32)

    def test_channel_is_complex(self):
        """H should be complex-valued."""
        H, _ = generate_channel_matrix(
            self.tx, self.rx, 28.0, 80.0, 78.0, 1.5,
            los=True, aod_los=0.0, aoa_los=0.0, rng=self.rng,
        )
        assert H.dtype == complex

    def test_channel_not_zero(self):
        """H should not be all zeros."""
        H, _ = generate_channel_matrix(
            self.tx, self.rx, 28.0, 80.0, 78.0, 1.5,
            los=True, aod_los=0.0, aoa_los=0.0, rng=self.rng,
        )
        assert np.linalg.norm(H) > 0

    def test_los_num_clusters(self):
        """LOS should produce 12 clusters."""
        _, info = generate_channel_matrix(
            self.tx, self.rx, 28.0, 80.0, 78.0, 1.5,
            los=True, aod_los=0.0, aoa_los=0.0, rng=self.rng,
        )
        assert info['num_clusters'] == 12

    def test_nlos_num_clusters(self):
        """NLOS should produce 19 clusters."""
        _, info = generate_channel_matrix(
            self.tx, self.rx, 28.0, 80.0, 78.0, 1.5,
            los=False, aod_los=0.0, aoa_los=0.0, rng=self.rng,
        )
        assert info['num_clusters'] == 19

    def test_cluster_delays_nonnegative(self):
        """All cluster delays should be >= 0."""
        _, info = generate_channel_matrix(
            self.tx, self.rx, 28.0, 80.0, 78.0, 1.5,
            los=True, aod_los=0.0, aoa_los=0.0, rng=self.rng,
        )
        assert np.all(info['cluster_delays'] >= 0)

    def test_cluster_powers_sum(self):
        """Cluster powers (linear) should sum to approximately 1."""
        _, info = generate_channel_matrix(
            self.tx, self.rx, 28.0, 80.0, 78.0, 1.5,
            los=True, aod_los=0.0, aoa_los=0.0, rng=self.rng,
        )
        powers_lin = 10.0 ** (info['cluster_powers_db'] / 10.0)
        assert abs(np.sum(powers_lin) - 1.0) < 0.15  # allow for K-factor adjustment

    def test_reproducibility(self):
        """Same seed should produce identical channels."""
        rng1 = np.random.default_rng(123)
        rng2 = np.random.default_rng(123)
        H1, _ = generate_channel_matrix(
            self.tx, self.rx, 28.0, 80.0, 78.0, 1.5,
            los=True, aod_los=0.0, aoa_los=0.0, rng=rng1,
        )
        H2, _ = generate_channel_matrix(
            self.tx, self.rx, 28.0, 80.0, 78.0, 1.5,
            los=True, aod_los=0.0, aoa_los=0.0, rng=rng2,
        )
        np.testing.assert_array_equal(H1, H2)
