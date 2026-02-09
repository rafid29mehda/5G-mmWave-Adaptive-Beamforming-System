"""Tests for EKF beam tracking module."""

import numpy as np
import pytest
from src.beam_tracking import UserMobilityModel, EKFBeamTracker, simulate_beam_tracking
from src.antenna_array import UniformLinearArray


class TestUserMobility:

    def test_trajectory_shape(self):
        """Trajectory should have correct shapes."""
        rng = np.random.default_rng(42)
        model = UserMobilityModel(
            initial_pos=np.array([50.0, 10.0]),
            initial_vel=np.array([1.0, 2.0]),
            dt=0.01, process_noise_std=0.5, rng=rng,
        )
        positions, aods = model.get_trajectory(100)
        assert positions.shape == (100, 2)
        assert aods.shape == (100,)

    def test_constant_velocity_no_noise(self):
        """With zero process noise, trajectory should be a straight line."""
        rng = np.random.default_rng(42)
        pos0 = np.array([50.0, 10.0])
        vel0 = np.array([3.0, 4.0])
        dt = 0.01

        model = UserMobilityModel(
            initial_pos=pos0.copy(), initial_vel=vel0.copy(),
            dt=dt, process_noise_std=0.0, rng=rng,
        )
        positions, _ = model.get_trajectory(50)

        # Expected positions: pos0 + vel0 * k * dt
        for k in range(50):
            expected_x = pos0[0] + vel0[0] * (k + 1) * dt
            expected_y = pos0[1] + vel0[1] * (k + 1) * dt
            assert abs(positions[k, 0] - expected_x) < 1e-8
            assert abs(positions[k, 1] - expected_y) < 1e-8

    def test_aod_correct(self):
        """AoD should be arctan2(y, x) of position."""
        rng = np.random.default_rng(42)
        model = UserMobilityModel(
            initial_pos=np.array([50.0, 10.0]),
            initial_vel=np.array([1.0, 2.0]),
            dt=0.01, process_noise_std=0.1, rng=rng,
        )
        positions, aods = model.get_trajectory(50)
        for k in range(50):
            expected_aod = np.arctan2(positions[k, 1], positions[k, 0])
            assert abs(aods[k] - expected_aod) < 1e-12


class TestEKFBeamTracker:

    def test_state_shape(self):
        """EKF state vector should have 4 elements."""
        ekf = EKFBeamTracker(
            initial_state=np.array([50.0, 10.0, 1.0, 2.0]),
            dt=0.01, process_noise_std=0.5, measurement_noise_std=np.radians(2.0),
        )
        assert ekf.x.shape == (4,)

    def test_jacobian_numerical(self):
        """Analytical Jacobian should match numerical differentiation."""
        ekf = EKFBeamTracker(
            initial_state=np.array([50.0, 10.0, 1.0, 2.0]),
            dt=0.01, process_noise_std=0.5, measurement_noise_std=np.radians(2.0),
        )
        state = np.array([30.0, 15.0, 2.0, 3.0])
        H_analytical = ekf._measurement_jacobian(state)

        # Numerical Jacobian
        eps = 1e-6
        H_numerical = np.zeros((1, 4))
        for i in range(4):
            s_plus = state.copy()
            s_minus = state.copy()
            s_plus[i] += eps
            s_minus[i] -= eps
            H_numerical[0, i] = (
                ekf._measurement_model(s_plus) - ekf._measurement_model(s_minus)
            ) / (2 * eps)

        np.testing.assert_allclose(H_analytical, H_numerical, atol=1e-5)

    def test_convergence_static_target(self):
        """EKF should converge to correct AoD for a stationary target."""
        true_pos = np.array([50.0, 20.0])
        true_aod = np.arctan2(true_pos[1], true_pos[0])

        # Initialize with offset
        ekf = EKFBeamTracker(
            initial_state=np.array([45.0, 25.0, 0.0, 0.0]),
            dt=0.01, process_noise_std=0.1,
            measurement_noise_std=np.radians(1.0),
        )

        rng = np.random.default_rng(42)
        measurements = true_aod + rng.standard_normal(50) * np.radians(1.0)
        estimated_aods, _ = ekf.track(measurements)

        # After 50 steps, should be close to true AoD
        final_error_deg = abs(np.degrees(estimated_aods[-1] - true_aod))
        assert final_error_deg < 2.0  # within 2 degrees

    def test_tracking_moving_target(self):
        """EKF should track a slowly moving target with bounded error."""
        rng = np.random.default_rng(42)
        dt = 0.01

        # Generate ground truth trajectory
        mobility = UserMobilityModel(
            initial_pos=np.array([50.0, 10.0]),
            initial_vel=np.array([1.0, 2.0]),
            dt=dt, process_noise_std=0.3, rng=rng,
        )
        positions, true_aods = mobility.get_trajectory(100)

        # Noisy measurements
        rng2 = np.random.default_rng(99)
        meas_noise_std = np.radians(2.0)
        measurements = true_aods + rng2.standard_normal(100) * meas_noise_std

        ekf = EKFBeamTracker(
            initial_state=np.array([50.0, 10.0, 1.0, 2.0]),
            dt=dt, process_noise_std=0.3, measurement_noise_std=meas_noise_std,
        )
        estimated_aods, _ = ekf.track(measurements)

        # RMSE should be bounded
        from src.utils import wrap_angle
        errors = np.array([wrap_angle(t - e) for t, e in zip(true_aods, estimated_aods)])
        rmse_deg = np.degrees(np.sqrt(np.mean(errors ** 2)))
        assert rmse_deg < 5.0  # within 5 degrees RMSE


class TestSimulateBeamTracking:

    def test_output_keys(self):
        """simulate_beam_tracking should return all expected keys."""
        rng = np.random.default_rng(42)
        tx = UniformLinearArray(32, 0.5)

        results = simulate_beam_tracking(
            tx_array=tx,
            channel_func=lambda aod: np.eye(32, dtype=complex),
            num_steps=50,
            dt=0.01,
            initial_pos=np.array([50.0, 10.0]),
            initial_vel=np.array([1.0, 2.0]),
            snr_db=10.0,
            process_noise_std=0.5,
            measurement_noise_std=np.radians(2.0),
            rng=rng,
        )

        expected_keys = {'true_aods', 'estimated_aods', 'positions',
                         'snr_tracking', 'snr_perfect', 'snr_fixed'}
        assert set(results.keys()) == expected_keys

    def test_tracking_beats_fixed(self):
        """Mean SNR with EKF tracking should beat fixed beam for moving user."""
        rng = np.random.default_rng(42)
        tx = UniformLinearArray(32, 0.5)

        results = simulate_beam_tracking(
            tx_array=tx,
            channel_func=lambda aod: np.eye(32, dtype=complex),
            num_steps=200,
            dt=0.01,
            initial_pos=np.array([50.0, 10.0]),
            initial_vel=np.array([2.0, 5.0]),
            snr_db=10.0,
            process_noise_std=0.5,
            measurement_noise_std=np.radians(2.0),
            rng=rng,
        )

        mean_snr_tracking = np.mean(results['snr_tracking'])
        mean_snr_fixed = np.mean(results['snr_fixed'])
        assert mean_snr_tracking > mean_snr_fixed
