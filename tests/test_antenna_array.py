"""Tests for antenna array module."""

import numpy as np
import pytest
from src.antenna_array import UniformLinearArray, UniformPlanarArray


class TestUniformLinearArray:

    def setup_method(self):
        self.ula = UniformLinearArray(32, spacing=0.5)

    def test_steering_vector_norm(self):
        """Steering vector should have unit norm for any angle."""
        for theta in np.linspace(-np.pi / 2, np.pi / 2, 20):
            a = self.ula.steering_vector(theta)
            assert abs(np.linalg.norm(a) - 1.0) < 1e-10

    def test_steering_vector_shape(self):
        """Steering vector should have shape (N,)."""
        a = self.ula.steering_vector(0.0)
        assert a.shape == (32,)

    def test_steering_vector_broadside(self):
        """At broadside (theta=0), all elements have equal phase."""
        a = self.ula.steering_vector(0.0)
        expected = np.ones(32, dtype=complex) / np.sqrt(32)
        np.testing.assert_allclose(a, expected, atol=1e-12)

    def test_array_factor_peak(self):
        """Array factor should peak at the steered angle."""
        theta_grid = np.linspace(-np.pi / 2, np.pi / 2, 1000)
        for theta_steer in [0.0, np.radians(20), np.radians(-30)]:
            af_db = self.ula.array_factor(theta_grid, theta_steer)
            peak_idx = np.argmax(af_db)
            peak_angle = theta_grid[peak_idx]
            assert abs(peak_angle - theta_steer) < np.radians(2.0)

    def test_array_factor_broadside_symmetry(self):
        """For broadside steering, AF should be symmetric about theta=0."""
        theta_grid = np.linspace(-np.pi / 2, np.pi / 2, 1001)
        af_db = self.ula.array_factor(theta_grid, 0.0)
        # Compare left and right halves
        mid = len(theta_grid) // 2
        left = af_db[:mid]
        right = af_db[-mid:][::-1]
        np.testing.assert_allclose(left, right, atol=0.1)

    def test_dictionary_shape(self):
        """Dictionary should have shape (N, num_codewords)."""
        D = self.ula.generate_dictionary(128)
        assert D.shape == (32, 128)

    def test_dictionary_default_size(self):
        """Default dictionary size should be 4*N."""
        D = self.ula.generate_dictionary()
        assert D.shape == (32, 128)

    def test_dictionary_column_modulus(self):
        """Each entry of dictionary should have magnitude 1/sqrt(N)."""
        D = self.ula.generate_dictionary(64)
        expected_mag = 1.0 / np.sqrt(32)
        np.testing.assert_allclose(np.abs(D), expected_mag, atol=1e-12)

    def test_steering_vector_batch_matches_individual(self):
        """Batch computation should match individual steering vectors."""
        thetas = np.array([0.0, 0.3, -0.5])
        A = self.ula.steering_vector_batch(thetas)
        for i, theta in enumerate(thetas):
            a = self.ula.steering_vector(theta)
            np.testing.assert_allclose(A[:, i], a, atol=1e-12)


class TestUniformPlanarArray:

    def setup_method(self):
        self.upa = UniformPlanarArray(4, 4, spacing_h=0.5, spacing_v=0.5)

    def test_steering_vector_shape(self):
        """UPA steering vector should have shape (N_h*N_v,)."""
        a = self.upa.steering_vector(0.0, 0.0)
        assert a.shape == (16,)

    def test_steering_vector_norm(self):
        """UPA steering vector should have unit norm."""
        for phi in np.linspace(-np.pi / 4, np.pi / 4, 5):
            for theta in np.linspace(-np.pi / 4, np.pi / 4, 5):
                a = self.upa.steering_vector(phi, theta)
                assert abs(np.linalg.norm(a) - 1.0) < 1e-10

    def test_dictionary_shape(self):
        """UPA dictionary shape should be (N_h*N_v, num_az*num_el)."""
        D = self.upa.generate_dictionary(num_az=8, num_el=8)
        assert D.shape == (16, 64)
