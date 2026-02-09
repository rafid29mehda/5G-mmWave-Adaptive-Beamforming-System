"""Extended Kalman Filter (EKF) beam tracking for mobile users.

The EKF tracks a user's 2D position and velocity, with the measurement
being the angle of departure (AoD) — a nonlinear function of position
(arctan2), which is why EKF is needed instead of a standard KF.
"""

import numpy as np
from .utils import wrap_angle


class UserMobilityModel:
    """Simulates a mobile user moving in 2D space relative to the base station.

    Uses a constant-velocity model with random acceleration perturbations.
    """

    def __init__(self, initial_pos, initial_vel, dt, process_noise_std, rng):
        """
        Args:
            initial_pos: [x, y] position in meters relative to BS.
            initial_vel: [vx, vy] velocity in m/s.
            dt: time step in seconds.
            process_noise_std: std of acceleration noise in m/s^2.
            rng: numpy random Generator.
        """
        self.pos = np.array(initial_pos, dtype=float)
        self.vel = np.array(initial_vel, dtype=float)
        self.dt = dt
        self.q = process_noise_std
        self.rng = rng

    def step(self):
        """Advance one time step.

        Returns:
            position: [x, y] in meters.
            true_aod: arctan2(y, x) in radians.
        """
        # Random acceleration
        accel = self.rng.standard_normal(2) * self.q

        # Update velocity and position
        self.vel = self.vel + accel * self.dt
        self.pos = self.pos + self.vel * self.dt + 0.5 * accel * self.dt ** 2

        true_aod = np.arctan2(self.pos[1], self.pos[0])
        return self.pos.copy(), true_aod

    def get_trajectory(self, num_steps):
        """Generate full trajectory.

        Args:
            num_steps: number of time steps.

        Returns:
            positions: (num_steps, 2) array.
            true_aods: (num_steps,) array in radians.
        """
        positions = np.zeros((num_steps, 2))
        true_aods = np.zeros(num_steps)

        for k in range(num_steps):
            pos, aod = self.step()
            positions[k] = pos
            true_aods[k] = aod

        return positions, true_aods


class EKFBeamTracker:
    """Extended Kalman Filter for beam tracking via AoD estimation.

    State vector: x = [p_x, p_y, v_x, v_y]^T
    Measurement: z = arctan2(p_y, p_x)  (nonlinear -> EKF required)
    """

    def __init__(self, initial_state, dt, process_noise_std, measurement_noise_std):
        """
        Args:
            initial_state: [p_x, p_y, v_x, v_y] initial state estimate.
            dt: time step in seconds.
            process_noise_std: acceleration noise std in m/s^2.
            measurement_noise_std: AoD measurement noise std in radians.
        """
        self.x = np.array(initial_state, dtype=float)
        self.dt = dt

        # State transition matrix (constant velocity model)
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ])

        # Process noise covariance (discrete white-noise acceleration model)
        q = process_noise_std ** 2
        dt2 = dt ** 2
        dt3 = dt ** 3
        dt4 = dt ** 4
        self.Q = q * np.array([
            [dt4 / 4, 0, dt3 / 2, 0],
            [0, dt4 / 4, 0, dt3 / 2],
            [dt3 / 2, 0, dt2, 0],
            [0, dt3 / 2, 0, dt2],
        ])

        # Measurement noise covariance (scalar)
        self.R = np.array([[measurement_noise_std ** 2]])

        # Initial state covariance
        self.P = np.eye(4) * 10.0  # large initial uncertainty

    def _measurement_model(self, state):
        """Nonlinear measurement function h(x) = arctan2(p_y, p_x)."""
        return np.arctan2(state[1], state[0])

    def _measurement_jacobian(self, state):
        """Jacobian of h(x): H = [-p_y/r^2, p_x/r^2, 0, 0].

        Returns:
            (1, 4) Jacobian matrix.
        """
        px, py = state[0], state[1]
        r_sq = px ** 2 + py ** 2
        if r_sq < 1e-10:
            r_sq = 1e-10  # avoid division by zero
        H = np.array([[-py / r_sq, px / r_sq, 0.0, 0.0]])
        return H

    def predict(self):
        """EKF prediction step."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z_aod):
        """EKF update step with AoD measurement.

        Args:
            z_aod: measured AoD in radians.
        """
        # Predicted measurement
        z_hat = self._measurement_model(self.x)

        # Innovation with angle wrapping (critical for correctness)
        innovation = wrap_angle(z_aod - z_hat)

        # Jacobian at predicted state
        H_k = self._measurement_jacobian(self.x)

        # Innovation covariance
        S = H_k @ self.P @ H_k.T + self.R

        # Kalman gain
        K = self.P @ H_k.T @ np.linalg.inv(S)

        # State update
        self.x = self.x + (K @ np.array([[innovation]])).flatten()

        # Covariance update (Joseph form for numerical stability)
        I_KH = np.eye(4) - K @ H_k
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T

    def get_estimated_aod(self):
        """Extract estimated AoD from current state."""
        return np.arctan2(self.x[1], self.x[0])

    def track(self, measurements):
        """Run EKF over a sequence of AoD measurements.

        Args:
            measurements: 1D array of AoD measurements in radians, shape (T,).

        Returns:
            estimated_aods: (T,) array of estimated AoDs.
            estimated_states: (T, 4) array of full state estimates.
        """
        T = len(measurements)
        estimated_aods = np.zeros(T)
        estimated_states = np.zeros((T, 4))

        for k in range(T):
            self.predict()
            self.update(measurements[k])
            estimated_aods[k] = self.get_estimated_aod()
            estimated_states[k] = self.x.copy()

        return estimated_aods, estimated_states


def simulate_beam_tracking(tx_array, channel_func, num_steps, dt,
                           initial_pos, initial_vel, snr_db,
                           process_noise_std, measurement_noise_std, rng):
    """End-to-end beam tracking simulation.

    Simulates a mobile user, runs the EKF tracker, and computes SNR
    under three strategies: EKF-tracked beam, oracle (perfect) beam,
    and fixed beam (no tracking).

    Args:
        tx_array: transmit antenna array.
        channel_func: callable(aod) -> H matrix for a given AoD.
        num_steps: number of time steps.
        dt: time step in seconds.
        initial_pos: [x, y] initial position in meters.
        initial_vel: [vx, vy] initial velocity in m/s.
        snr_db: operating SNR in dB.
        process_noise_std: acceleration noise std for mobility model.
        measurement_noise_std: AoD measurement noise std in radians.
        rng: numpy random Generator.

    Returns:
        Dict with keys: 'true_aods', 'estimated_aods', 'positions',
                        'snr_tracking', 'snr_perfect', 'snr_fixed'.
    """
    from .utils import db2lin

    # Create mobility model
    mobility = UserMobilityModel(initial_pos.copy(), initial_vel.copy(),
                                 dt, process_noise_std, rng)

    # Generate trajectory
    positions, true_aods = mobility.get_trajectory(num_steps)

    # Generate noisy measurements
    noise = rng.standard_normal(num_steps) * measurement_noise_std
    measurements = true_aods + noise

    # Initialize EKF
    init_aod = true_aods[0] + rng.standard_normal() * measurement_noise_std * 2
    init_r = np.sqrt(initial_pos[0] ** 2 + initial_pos[1] ** 2)
    init_state = np.array([
        init_r * np.cos(init_aod),
        init_r * np.sin(init_aod),
        initial_vel[0],
        initial_vel[1],
    ])

    ekf = EKFBeamTracker(init_state, dt, process_noise_std, measurement_noise_std)
    estimated_aods, _ = ekf.track(measurements)

    # Compute SNR for three strategies
    noise_power = 1.0 / db2lin(snr_db)
    snr_tracking = np.zeros(num_steps)
    snr_perfect = np.zeros(num_steps)
    snr_fixed = np.zeros(num_steps)

    # Fixed beam direction (initial AoD)
    fixed_aod = true_aods[0]
    w_fixed = tx_array.steering_vector(fixed_aod)

    for k in range(num_steps):
        # Steering vectors for each strategy
        w_track = tx_array.steering_vector(estimated_aods[k])
        w_perfect = tx_array.steering_vector(true_aods[k])

        # Effective channel gain = |w^H @ a(true_aod)|^2
        # Using array response directly (simplified single-path model for tracking)
        a_true = tx_array.steering_vector(true_aods[k])

        gain_track = np.abs(w_track.conj() @ a_true) ** 2
        gain_perfect = np.abs(w_perfect.conj() @ a_true) ** 2
        gain_fixed = np.abs(w_fixed.conj() @ a_true) ** 2

        # SNR = gain * N_t * SNR_0 (array gain)
        snr_tracking[k] = 10.0 * np.log10(gain_track * tx_array.N / noise_power)
        snr_perfect[k] = 10.0 * np.log10(gain_perfect * tx_array.N / noise_power)
        snr_fixed[k] = 10.0 * np.log10(gain_fixed * tx_array.N / noise_power)

    return {
        'true_aods': true_aods,
        'estimated_aods': estimated_aods,
        'positions': positions,
        'snr_tracking': snr_tracking,
        'snr_perfect': snr_perfect,
        'snr_fixed': snr_fixed,
    }
