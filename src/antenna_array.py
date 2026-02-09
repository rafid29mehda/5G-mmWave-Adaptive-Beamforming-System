"""Antenna array models: Uniform Linear Array (ULA) and Uniform Planar Array (UPA)."""

import numpy as np


class UniformLinearArray:
    """Uniform Linear Array with N elements and half-wavelength spacing.

    All steering vectors are normalized so that ||a||^2 = 1,
    i.e. each element has magnitude 1/sqrt(N). This matches the
    El Ayach convention for phase-only analog beamforming constraints.
    """

    def __init__(self, num_elements, spacing=0.5):
        """
        Args:
            num_elements: number of antenna elements N.
            spacing: element spacing in wavelengths (default 0.5).
        """
        self.N = num_elements
        self.d = spacing
        self._indices = np.arange(num_elements)

    def steering_vector(self, theta):
        """Compute steering vector for angle theta (radians from broadside).

        a(theta) = (1/sqrt(N)) * [1, e^{j*2*pi*d*sin(theta)}, ...,
                                    e^{j*2*pi*d*(N-1)*sin(theta)}]

        Args:
            theta: angle in radians from broadside (scalar).

        Returns:
            Complex ndarray of shape (N,).
        """
        phase = 2.0 * np.pi * self.d * self._indices * np.sin(theta)
        return np.exp(1j * phase) / np.sqrt(self.N)

    def steering_vector_batch(self, thetas):
        """Compute steering vectors for multiple angles at once.

        Args:
            thetas: 1D array of angles in radians, shape (K,).

        Returns:
            Complex ndarray of shape (N, K).
        """
        # (N, 1) * (1, K) -> (N, K)
        phase = 2.0 * np.pi * self.d * self._indices[:, None] * np.sin(thetas[None, :])
        return np.exp(1j * phase) / np.sqrt(self.N)

    def array_factor(self, theta_grid, theta_steer):
        """Compute array factor in dB for a beam steered to theta_steer.

        AF(theta) = |a^H(theta_steer) @ a(theta)|^2

        Args:
            theta_grid: 1D array of scan angles in radians.
            theta_steer: steering direction in radians.

        Returns:
            Array factor in dB (normalized to 0 dB peak), shape (len(theta_grid),).
        """
        w = self.steering_vector(theta_steer)  # (N,)
        A = self.steering_vector_batch(theta_grid)  # (N, K)
        af = np.abs(w.conj() @ A) ** 2  # (K,)
        af_db = 10.0 * np.log10(np.maximum(af / af.max(), 1e-10))
        return af_db

    def generate_dictionary(self, num_codewords=None):
        """Generate a dictionary of steering vectors for OMP precoding.

        Uniformly samples angles in [-pi/2, pi/2] and stacks the
        corresponding steering vectors as columns.

        Args:
            num_codewords: dictionary size G (default: 4*N).

        Returns:
            Complex ndarray of shape (N, G).
        """
        if num_codewords is None:
            num_codewords = 4 * self.N
        angles = np.linspace(-np.pi / 2, np.pi / 2, num_codewords, endpoint=False)
        return self.steering_vector_batch(angles)


class UniformPlanarArray:
    """Uniform Planar Array with N_h x N_v elements (Kronecker structure).

    The steering vector is a(phi, theta) = a_h(phi, theta) kron a_v(theta),
    where phi is azimuth and theta is elevation.
    """

    def __init__(self, num_h, num_v, spacing_h=0.5, spacing_v=0.5):
        """
        Args:
            num_h: number of horizontal elements.
            num_v: number of vertical elements.
            spacing_h: horizontal spacing in wavelengths.
            spacing_v: vertical spacing in wavelengths.
        """
        self.N_h = num_h
        self.N_v = num_v
        self.N = num_h * num_v
        self.d_h = spacing_h
        self.d_v = spacing_v
        self._idx_h = np.arange(num_h)
        self._idx_v = np.arange(num_v)

    def steering_vector(self, phi, theta):
        """Compute 2D steering vector for azimuth phi and elevation theta.

        Args:
            phi: azimuth angle in radians.
            theta: elevation angle in radians.

        Returns:
            Complex ndarray of shape (N_h * N_v,).
        """
        a_h = np.exp(1j * 2 * np.pi * self.d_h * self._idx_h * np.sin(theta) * np.cos(phi))
        a_v = np.exp(1j * 2 * np.pi * self.d_v * self._idx_v * np.cos(theta))
        return np.kron(a_h, a_v) / np.sqrt(self.N)

    def generate_dictionary(self, num_az=None, num_el=None):
        """Generate 2D dictionary of steering vectors.

        Args:
            num_az: number of azimuth samples (default: 4*N_h).
            num_el: number of elevation samples (default: 4*N_v).

        Returns:
            Complex ndarray of shape (N_h*N_v, num_az*num_el).
        """
        if num_az is None:
            num_az = 4 * self.N_h
        if num_el is None:
            num_el = 4 * self.N_v
        az_angles = np.linspace(-np.pi / 2, np.pi / 2, num_az, endpoint=False)
        el_angles = np.linspace(-np.pi / 2, np.pi / 2, num_el, endpoint=False)
        cols = []
        for phi in az_angles:
            for theta in el_angles:
                cols.append(self.steering_vector(phi, theta))
        return np.column_stack(cols)
