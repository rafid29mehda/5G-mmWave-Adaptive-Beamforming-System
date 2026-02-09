"""3GPP TR 38.901 UMi-Street Canyon channel model for mmWave.

Implements a simplified but faithful version of the cluster-based
stochastic channel model described in 3GPP TR 38.901 V17.0.0,
Section 7.5 (Steps 1-12) for the UMi-Street Canyon scenario.

Single-polarization simplification is used (no XPR / polarization matrix),
which is standard practice in hybrid beamforming literature.
"""

import numpy as np
from .utils import db2lin

# ---------------------------------------------------------------------------
# 3GPP parameter tables (TR 38.901 Table 7.5-6, UMi-Street Canyon, >6 GHz)
# ---------------------------------------------------------------------------

UMI_LOS_PARAMS = {
    'num_clusters': 12,
    'num_rays_per_cluster': 20,
    'ds_mu': -0.24 * np.log10(1 + 28) - 7.14,  # log10(DS/1s) at 28 GHz
    'ds_sigma': 0.38,
    'asd_mu': -0.05 * np.log10(1 + 28) + 1.21,
    'asd_sigma': 0.41,
    'asa_mu': -0.08 * np.log10(1 + 28) + 1.73,
    'asa_sigma': 0.014 * np.log10(1 + 28) + 0.28,
    'zsa_mu': -0.1 * np.log10(1 + 28) + 0.73,
    'zsa_sigma': -0.04 * np.log10(1 + 28) + 0.34,
    'zsd_mu': np.maximum(-0.21, -14.8 * 80 / 1000 + 0.01 * np.abs(1.5 - 10) + 0.83),
    'zsd_sigma': 0.35,
    'k_mu': 9.0,
    'k_sigma': 5.0,
    'sf_sigma': 4.0,
    'rt': 3.2,         # delay scaling parameter r_tau
    'xi': 3.0,         # per-cluster shadowing std (dB)
    'c_ds': 5e-9,      # cluster delay spread (seconds)
    'c_asd': 3.0,      # cluster ASD (degrees)
    'c_asa': 17.0,     # cluster ASA (degrees)
    'c_zsa': 7.0,      # cluster ZSA (degrees)
}

UMI_NLOS_PARAMS = {
    'num_clusters': 19,
    'num_rays_per_cluster': 20,
    'ds_mu': -0.24 * np.log10(1 + 28) - 6.83,
    'ds_sigma': 0.16 * np.log10(1 + 28) + 0.28,
    'asd_mu': -0.23 * np.log10(1 + 28) + 1.53,
    'asd_sigma': 0.11 * np.log10(1 + 28) + 0.33,
    'asa_mu': -0.08 * np.log10(1 + 28) + 1.81,
    'asa_sigma': 0.05 * np.log10(1 + 28) + 0.15,
    'zsa_mu': -0.04 * np.log10(1 + 28) + 0.92,
    'zsa_sigma': -0.07 * np.log10(1 + 28) + 0.41,
    'zsd_mu': np.maximum(-0.5, -3.1 * 80 / 1000 + 0.01 * max(1.5 - 10, 0) + 0.2),
    'zsd_sigma': 0.35,
    'k_mu': 0.0,       # no K-factor for NLOS
    'k_sigma': 0.0,
    'sf_sigma': 7.82,
    'rt': 2.1,
    'xi': 3.0,
    'c_ds': 11e-9,
    'c_asd': 10.0,
    'c_asa': 22.0,
    'c_zsa': 7.0,
}

# Scaling factor C_phi from Table 7.5-2 (number of clusters -> C_phi)
C_PHI_TABLE = {
    4: 0.779, 5: 0.860, 8: 1.018, 10: 1.090,
    11: 1.123, 12: 1.146, 14: 1.190, 15: 1.211,
    16: 1.226, 19: 1.273, 20: 1.289, 25: 1.358,
}

# Fixed ray offsets within each cluster (Table 7.5-3, 20 rays)
# Offsets in degrees, to be multiplied by cluster angular spread
RAY_OFFSETS_DEG = np.array([
    0.0447, -0.0447, 0.1413, -0.1413, 0.2492, -0.2492,
    0.3715, -0.3715, 0.5129, -0.5129, 0.6797, -0.6797,
    0.8844, -0.8844, 1.1481, -1.1481, 1.5195, -1.5195,
    2.1551, -2.1551,
])


def compute_path_loss(d_3d, fc_ghz, h_ut=1.5, los=True):
    """Compute 3GPP UMi-Street Canyon path loss in dB.

    Args:
        d_3d: 3D distance in meters (must be >= 1 m).
        fc_ghz: carrier frequency in GHz.
        h_ut: UE height in meters.
        los: True for LOS, False for NLOS.

    Returns:
        Path loss in dB (positive value).
    """
    d_3d = max(d_3d, 1.0)
    if los:
        pl = 32.4 + 21.0 * np.log10(d_3d) + 20.0 * np.log10(fc_ghz)
    else:
        pl = 35.3 * np.log10(d_3d) + 22.4 + 21.3 * np.log10(fc_ghz) - 0.3 * (h_ut - 1.5)
    return pl


def determine_los_probability(d_2d):
    """LOS probability for UMi-Street Canyon (Table 7.4.2-1).

    Args:
        d_2d: 2D horizontal distance in meters.

    Returns:
        Probability of LOS (0 to 1).
    """
    if d_2d <= 0:
        return 1.0
    return min(18.0 / d_2d, 1.0) * (1.0 - np.exp(-d_2d / 36.0)) + np.exp(-d_2d / 36.0)


def _get_params(los):
    """Return the appropriate parameter dictionary."""
    return UMI_LOS_PARAMS if los else UMI_NLOS_PARAMS


def generate_large_scale_params(los, rng):
    """Generate large-scale parameters (Step 4 of 3GPP procedure).

    Generates delay spread, angular spreads, K-factor, and shadow fading
    as correlated log-normal random variables.

    Args:
        los: True for LOS, False for NLOS.
        rng: numpy random Generator.

    Returns:
        Dict with keys: 'ds', 'asd', 'asa', 'zsa', 'zsd', 'k_db', 'sf_db'.
    """
    p = _get_params(los)

    # Draw independent standard normals then scale
    ds = 10.0 ** (p['ds_mu'] + p['ds_sigma'] * rng.standard_normal())
    asd = min(10.0 ** (p['asd_mu'] + p['asd_sigma'] * rng.standard_normal()), 104.0)
    asa = min(10.0 ** (p['asa_mu'] + p['asa_sigma'] * rng.standard_normal()), 104.0)
    zsa = min(10.0 ** (p['zsa_mu'] + p['zsa_sigma'] * rng.standard_normal()), 52.0)
    zsd = min(10.0 ** (p['zsd_mu'] + p['zsd_sigma'] * rng.standard_normal()), 52.0)
    k_db = p['k_mu'] + p['k_sigma'] * rng.standard_normal() if los else 0.0
    sf_db = p['sf_sigma'] * rng.standard_normal()

    return {
        'ds': ds, 'asd': asd, 'asa': asa, 'zsa': zsa, 'zsd': zsd,
        'k_db': k_db, 'sf_db': sf_db,
    }


def generate_cluster_delays(num_clusters, ds, rt, k_db, los, rng):
    """Generate cluster delays (Step 5).

    Args:
        num_clusters: number of clusters.
        ds: delay spread in seconds.
        rt: delay scaling parameter r_tau.
        k_db: Ricean K-factor in dB (for LOS).
        los: True for LOS.
        rng: numpy random Generator.

    Returns:
        Sorted cluster delays in seconds, shape (num_clusters,).
    """
    X = rng.uniform(0.0, 1.0, size=num_clusters)
    tau_prime = -rt * ds * np.log(X)
    tau = np.sort(tau_prime) - np.min(tau_prime)

    if los:
        # Scale delays by K-factor for LOS
        k_lin = db2lin(k_db)
        C_tau = 0.7705 - 0.0433 * k_lin + 0.0002 * k_lin ** 2 + 0.000017 * k_lin ** 3
        tau = tau / C_tau

    return tau


def generate_cluster_powers(num_clusters, delays, ds, rt, xi, k_db, los, rng):
    """Generate cluster powers (Step 6).

    Args:
        num_clusters: number of clusters.
        delays: cluster delays in seconds.
        ds: delay spread in seconds.
        rt: delay scaling parameter r_tau.
        xi: per-cluster shadowing std in dB.
        k_db: Ricean K-factor in dB.
        los: True for LOS.
        rng: numpy random Generator.

    Returns:
        Normalized cluster powers, shape (num_clusters,), summing to ~1.
    """
    Z = rng.standard_normal(num_clusters) * xi  # per-cluster shadowing
    P_prime = np.exp(-delays * (rt - 1.0) / (rt * ds)) * db2lin(-Z)
    P = P_prime / np.sum(P_prime)

    if los:
        k_lin = db2lin(k_db)
        # First cluster gets K/(K+1) of power, rest get 1/(K+1)
        P = P / (k_lin + 1.0)
        P[0] += k_lin / (k_lin + 1.0)

    return P


def generate_cluster_angles(num_clusters, powers, spread, c_phi, los,
                            k_db, los_angle, rng):
    """Generate cluster angles for one angular dimension (Steps 7-8).

    Args:
        num_clusters: number of clusters.
        powers: normalized cluster powers.
        spread: angular spread in degrees (ASD, ASA, ZSA, or ZSD).
        c_phi: scaling factor from C_PHI_TABLE.
        los: True for LOS.
        k_db: Ricean K-factor in dB.
        los_angle: LOS direction in degrees for this dimension.
        rng: numpy random Generator.

    Returns:
        Cluster angles in degrees, shape (num_clusters,).
    """
    # Compute angle offsets from power profile
    P_max = np.max(powers)
    ratio = np.clip(powers / P_max, 1e-10, 1.0)
    theta_prime = 2.0 * (spread / 1.4) * np.sqrt(-np.log(ratio)) / c_phi

    # Apply random sign and offset
    X = rng.choice([-1.0, 1.0], size=num_clusters)
    Y = rng.standard_normal(num_clusters) * (spread / 7.0)
    angles = X * theta_prime + Y + los_angle

    if los:
        # Adjust so first cluster aligns with LOS direction
        angles = angles - angles[0] + los_angle

    return angles


def _generate_ray_angles(cluster_angles, cluster_spread):
    """Expand cluster angles to per-ray angles using fixed offsets.

    Args:
        cluster_angles: cluster center angles in degrees, shape (N_c,).
        cluster_spread: cluster angular spread in degrees.

    Returns:
        Per-ray angles in degrees, shape (N_c, 20).
    """
    return cluster_angles[:, None] + RAY_OFFSETS_DEG[None, :] * cluster_spread


def generate_channel_matrix(tx_array, rx_array, fc_ghz, d_3d, d_2d, h_ut,
                            los, aod_los, aoa_los, rng):
    """Generate a full 3GPP TR 38.901 channel matrix.

    Follows the simplified 12-step procedure for single-polarization.

    Args:
        tx_array: antenna array object with steering_vector() method.
        rx_array: antenna array object with steering_vector() method.
        fc_ghz: carrier frequency in GHz.
        d_3d: 3D BS-UE distance in meters.
        d_2d: 2D horizontal distance in meters.
        h_ut: UE height in meters.
        los: True for LOS, False for NLOS.
        aod_los: LOS angle of departure in radians.
        aoa_los: LOS angle of arrival in radians.
        rng: numpy random Generator.

    Returns:
        H: complex channel matrix, shape (N_r, N_t).
        info: dict with cluster delays, powers, angles for visualization.
    """
    p = _get_params(los)
    N_c = p['num_clusters']
    M = p['num_rays_per_cluster']

    # Step 3: path loss
    pl_db = compute_path_loss(d_3d, fc_ghz, h_ut, los)

    # Step 4: large-scale parameters
    lsp = generate_large_scale_params(los, rng)

    # Step 5: cluster delays
    delays = generate_cluster_delays(N_c, lsp['ds'], p['rt'], lsp['k_db'], los, rng)

    # Step 6: cluster powers
    powers = generate_cluster_powers(N_c, delays, lsp['ds'], p['rt'], p['xi'],
                                     lsp['k_db'], los, rng)

    # Step 7: cluster angles
    c_phi = C_PHI_TABLE.get(N_c, 1.2)  # fallback 1.2 if not in table

    aod_los_deg = np.degrees(aod_los)
    aoa_los_deg = np.degrees(aoa_los)

    cluster_aods = generate_cluster_angles(
        N_c, powers, lsp['asd'], c_phi, los, lsp['k_db'], aod_los_deg, rng)
    cluster_aoas = generate_cluster_angles(
        N_c, powers, lsp['asa'], c_phi, los, lsp['k_db'], aoa_los_deg, rng)

    # Step 8: per-ray angles (fixed offsets within each cluster)
    ray_aods = _generate_ray_angles(cluster_aods, p['c_asd'])   # (N_c, M) degrees
    ray_aoas = _generate_ray_angles(cluster_aoas, p['c_asa'])   # (N_c, M) degrees

    # Steps 9-10: skip XPR for single-polarization

    # Step 11: assemble channel coefficients
    # H = sum_n sum_m sqrt(P_n/M) * a_rx(aoa_{n,m}) * a_tx(aod_{n,m})^H
    N_t = tx_array.N
    N_r = rx_array.N
    H = np.zeros((N_r, N_t), dtype=complex)

    # Random initial phases per ray
    phases = rng.uniform(0, 2 * np.pi, size=(N_c, M))

    for n in range(N_c):
        amp = np.sqrt(powers[n] / M)
        for m in range(M):
            aod_rad = np.radians(ray_aods[n, m])
            aoa_rad = np.radians(ray_aoas[n, m])
            a_tx = tx_array.steering_vector(aod_rad)  # (N_t,)
            a_rx = rx_array.steering_vector(aoa_rad)  # (N_r,)
            H += amp * np.exp(1j * phases[n, m]) * np.outer(a_rx, a_tx.conj())

    # Step 12: normalize channel matrix
    # Standard practice in beamforming literature: normalize so that
    # E[||H||_F^2] = N_r * N_t, then sweep SNR independently.
    # Path loss is reported in info dict for link budget analysis.
    norm_H = np.linalg.norm(H, 'fro')
    if norm_H > 1e-15:
        H *= np.sqrt(N_r * N_t) / norm_H

    # Gather info for visualization
    info = {
        'cluster_delays': delays * 1e9,  # convert to nanoseconds
        'cluster_powers_db': 10.0 * np.log10(np.maximum(powers, 1e-20)),
        'cluster_aods': cluster_aods,
        'cluster_aoas': cluster_aoas,
        'path_loss_db': pl_db,
        'shadow_fading_db': lsp['sf_db'],
        'k_factor_db': lsp['k_db'],
        'delay_spread_ns': lsp['ds'] * 1e9,
        'num_clusters': N_c,
    }

    return H, info
