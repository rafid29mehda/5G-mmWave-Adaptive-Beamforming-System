"""Hybrid analog-digital beamforming algorithms.

Implements:
- Optimal digital precoding (SVD upper bound)
- OMP-based spatially sparse precoding (El Ayach et al. 2014)
- Alternating minimization hybrid precoding
- Analog-only beam steering (baseline)
- Spectral efficiency computation
"""

import numpy as np
from .utils import db2lin


def optimal_digital_precoder(H, num_streams):
    """SVD-based optimal unconstrained precoder (upper bound).

    Args:
        H: channel matrix, shape (N_r, N_t).
        num_streams: number of data streams N_s.

    Returns:
        F_opt: optimal precoder, shape (N_t, N_s).
        W_opt: optimal combiner, shape (N_r, N_s).
    """
    U, s, Vh = np.linalg.svd(H, full_matrices=False)
    F_opt = Vh.conj().T[:, :num_streams]
    W_opt = U[:, :num_streams]
    return F_opt, W_opt


def analog_beam_steering(tx_array, rx_array, H):
    """Analog-only beamforming via exhaustive angle search.

    Searches over a grid of TX and RX angles to find the pair
    that maximizes |w^H @ H @ f|^2.

    Args:
        tx_array: transmit antenna array.
        rx_array: receive antenna array.
        H: channel matrix, shape (N_r, N_t).

    Returns:
        f_rf: analog precoder, shape (N_t, 1).
        w_rf: analog combiner, shape (N_r, 1).
    """
    num_angles = 4 * max(tx_array.N, rx_array.N)
    tx_angles = np.linspace(-np.pi / 2, np.pi / 2, num_angles, endpoint=False)
    rx_angles = np.linspace(-np.pi / 2, np.pi / 2, num_angles, endpoint=False)

    A_tx = tx_array.steering_vector_batch(tx_angles)  # (N_t, G)
    A_rx = rx_array.steering_vector_batch(rx_angles)  # (N_r, G)

    # Compute all gains: (G_rx, G_tx) matrix of |w^H H f|^2
    gains = np.abs(A_rx.conj().T @ H @ A_tx) ** 2
    idx = np.unravel_index(np.argmax(gains), gains.shape)

    f_rf = A_tx[:, idx[1]:idx[1] + 1]
    w_rf = A_rx[:, idx[0]:idx[0] + 1]
    return f_rf, w_rf


def omp_hybrid_precoder(H, tx_array, num_rf_chains, num_streams, dict_size=None):
    """OMP-based Spatially Sparse Precoding (El Ayach et al. 2014, Algorithm 1).

    Approximates the optimal digital precoder F_opt as F_RF @ F_BB,
    where F_RF has unit-modulus entries (phase-only analog constraint).

    Args:
        H: channel matrix, shape (N_r, N_t).
        tx_array: transmit antenna array with generate_dictionary().
        num_rf_chains: number of RF chains N_RF.
        num_streams: number of data streams N_s.
        dict_size: dictionary size (default: 4*N_t).

    Returns:
        F_RF: analog precoder, shape (N_t, N_RF), unit-modulus entries.
        F_BB: digital precoder, shape (N_RF, N_s).
    """
    N_t = tx_array.N
    F_opt, _ = optimal_digital_precoder(H, num_streams)

    # Generate dictionary of steering vectors
    A_dict = tx_array.generate_dictionary(dict_size)  # (N_t, G)

    F_RF = np.empty((N_t, 0), dtype=complex)
    F_res = F_opt.copy()

    for _ in range(num_rf_chains):
        # Correlate dictionary with residual
        Psi = A_dict.conj().T @ F_res  # (G, N_s)
        # Select best matching column
        col_norms = np.linalg.norm(Psi, axis=1)
        k = np.argmax(col_norms)
        # Append selected steering vector to F_RF
        F_RF = np.column_stack([F_RF, A_dict[:, k]])
        # Solve for digital precoder (least-squares, numerically stable)
        F_BB, _, _, _ = np.linalg.lstsq(F_RF, F_opt, rcond=None)
        # Update residual
        F_res = F_opt - F_RF @ F_BB
        norm_res = np.linalg.norm(F_res, 'fro')
        if norm_res > 1e-10:
            F_res = F_res / norm_res

    # Power normalization: ||F_RF @ F_BB||_F^2 = N_s
    norm_total = np.linalg.norm(F_RF @ F_BB, 'fro')
    if norm_total > 1e-10:
        F_BB = np.sqrt(num_streams) * F_BB / norm_total

    return F_RF, F_BB


def omp_hybrid_combiner(H, F_RF, F_BB, rx_array, num_rf_chains, num_streams,
                        dict_size=None):
    """OMP-based hybrid combiner (mirror of precoder applied at RX side).

    Args:
        H: channel matrix, shape (N_r, N_t).
        F_RF: analog precoder, shape (N_t, N_RF_t).
        F_BB: digital precoder, shape (N_RF_t, N_s).
        rx_array: receive antenna array with generate_dictionary().
        num_rf_chains: number of RX RF chains.
        num_streams: number of data streams N_s.
        dict_size: dictionary size (default: 4*N_r).

    Returns:
        W_RF: analog combiner, shape (N_r, N_RF_r).
        W_BB: digital combiner, shape (N_RF_r, N_s).
    """
    N_r = rx_array.N
    # Effective channel
    H_eff = H @ F_RF @ F_BB  # (N_r, N_s)

    # Optimal combiner from SVD of effective channel
    U, _, _ = np.linalg.svd(H_eff, full_matrices=False)
    W_opt = U[:, :num_streams]

    # Run OMP on receiver side
    A_dict = rx_array.generate_dictionary(dict_size)
    W_RF = np.empty((N_r, 0), dtype=complex)
    W_res = W_opt.copy()

    for _ in range(num_rf_chains):
        Psi = A_dict.conj().T @ W_res
        col_norms = np.linalg.norm(Psi, axis=1)
        k = np.argmax(col_norms)
        W_RF = np.column_stack([W_RF, A_dict[:, k]])
        W_BB, _, _, _ = np.linalg.lstsq(W_RF, W_opt, rcond=None)
        W_res = W_opt - W_RF @ W_BB
        norm_res = np.linalg.norm(W_res, 'fro')
        if norm_res > 1e-10:
            W_res = W_res / norm_res

    # Final digital combiner (no power normalization for combiner)
    W_BB, _, _, _ = np.linalg.lstsq(W_RF, W_opt, rcond=None)
    return W_RF, W_BB


def alternating_minimization_precoder(H, tx_array, num_rf_chains, num_streams,
                                      num_iterations=20):
    """Alternating Minimization for hybrid precoding.

    Minimizes ||F_opt - F_RF @ F_BB||_F by alternating between
    F_RF (phase extraction) and F_BB (least-squares).

    Args:
        H: channel matrix, shape (N_r, N_t).
        tx_array: transmit antenna array.
        num_rf_chains: number of RF chains N_RF.
        num_streams: number of data streams N_s.
        num_iterations: maximum iterations.

    Returns:
        F_RF: analog precoder, shape (N_t, N_RF), unit-modulus entries.
        F_BB: digital precoder, shape (N_RF, N_s).
    """
    N_t = tx_array.N
    F_opt, _ = optimal_digital_precoder(H, num_streams)

    # Initialize F_RF with random unit-modulus entries
    F_RF = np.exp(1j * np.random.uniform(0, 2 * np.pi, (N_t, num_rf_chains)))
    F_RF /= np.sqrt(N_t)

    for _ in range(num_iterations):
        # Fix F_RF, solve for F_BB
        F_BB, _, _, _ = np.linalg.lstsq(F_RF, F_opt, rcond=None)

        # Fix F_BB, optimize F_RF (phase extraction)
        # F_RF = (1/sqrt(N_t)) * exp(j * angle(F_opt @ F_BB^H))
        F_RF = np.exp(1j * np.angle(F_opt @ F_BB.conj().T)) / np.sqrt(N_t)

    # Final F_BB
    F_BB, _, _, _ = np.linalg.lstsq(F_RF, F_opt, rcond=None)

    # Power normalization
    norm_total = np.linalg.norm(F_RF @ F_BB, 'fro')
    if norm_total > 1e-10:
        F_BB = np.sqrt(num_streams) * F_BB / norm_total

    return F_RF, F_BB


def compute_spectral_efficiency(H, F, W, noise_power, num_streams):
    """Compute spectral efficiency in bits/s/Hz.

    Uses eigenvalue decomposition for numerical stability:
        R = sum_i log2(1 + lambda_i)

    Args:
        H: channel matrix, shape (N_r, N_t).
        F: total precoder, shape (N_t, N_s) or (N_t, N_RF) @ (N_RF, N_s).
        W: total combiner, shape (N_r, N_s) or (N_r, N_RF) @ (N_RF, N_s).
        noise_power: noise power (linear scale, sigma^2).
        num_streams: number of data streams.

    Returns:
        Spectral efficiency in bits/s/Hz.
    """
    # Noise after combining
    Rn = noise_power * (W.conj().T @ W)  # (N_s, N_s)

    # Signal term
    signal = W.conj().T @ H @ F  # (N_s, N_s)

    # SINR matrix: R_n^{-1} @ signal @ signal^H / N_s
    try:
        Rn_inv = np.linalg.inv(Rn)
    except np.linalg.LinAlgError:
        Rn_inv = np.linalg.pinv(Rn)

    M = Rn_inv @ signal @ signal.conj().T / num_streams
    eigenvalues = np.real(np.linalg.eigvalsh(M))
    se = np.sum(np.log2(1.0 + np.maximum(eigenvalues, 0.0)))
    return float(se)


def spectral_efficiency_vs_snr(H, tx_array, rx_array, snr_db_range,
                               num_rf_chains, num_streams):
    """Compute spectral efficiency across SNR range for all algorithms.

    Args:
        H: channel matrix, shape (N_r, N_t).
        tx_array: transmit antenna array.
        rx_array: receive antenna array.
        snr_db_range: 1D array of SNR values in dB.
        num_rf_chains: number of RF chains.
        num_streams: number of data streams.

    Returns:
        Dict with keys: 'snr_db', 'optimal_digital', 'omp_hybrid',
                        'alt_min_hybrid', 'analog_only'.
    """
    # Pre-compute precoders/combiners (independent of SNR)
    F_opt, W_opt = optimal_digital_precoder(H, num_streams)

    F_RF_omp, F_BB_omp = omp_hybrid_precoder(H, tx_array, num_rf_chains, num_streams)
    W_RF_omp, W_BB_omp = omp_hybrid_combiner(H, F_RF_omp, F_BB_omp, rx_array,
                                              num_rf_chains, num_streams)

    F_RF_am, F_BB_am = alternating_minimization_precoder(H, tx_array,
                                                         num_rf_chains, num_streams)
    W_RF_am, W_BB_am = omp_hybrid_combiner(H, F_RF_am, F_BB_am, rx_array,
                                           num_rf_chains, num_streams)

    f_analog, w_analog = analog_beam_steering(tx_array, rx_array, H)

    # Compute SE for each SNR
    n_snr = len(snr_db_range)
    se_opt = np.zeros(n_snr)
    se_omp = np.zeros(n_snr)
    se_am = np.zeros(n_snr)
    se_analog = np.zeros(n_snr)

    for i, snr_db in enumerate(snr_db_range):
        noise_power = 1.0 / db2lin(snr_db)

        se_opt[i] = compute_spectral_efficiency(H, F_opt, W_opt, noise_power, num_streams)

        F_total_omp = F_RF_omp @ F_BB_omp
        W_total_omp = W_RF_omp @ W_BB_omp
        se_omp[i] = compute_spectral_efficiency(H, F_total_omp, W_total_omp,
                                                noise_power, num_streams)

        F_total_am = F_RF_am @ F_BB_am
        W_total_am = W_RF_am @ W_BB_am
        se_am[i] = compute_spectral_efficiency(H, F_total_am, W_total_am,
                                               noise_power, num_streams)

        se_analog[i] = compute_spectral_efficiency(H, f_analog, w_analog,
                                                   noise_power, 1)

    return {
        'snr_db': np.array(snr_db_range),
        'optimal_digital': se_opt,
        'omp_hybrid': se_omp,
        'alt_min_hybrid': se_am,
        'analog_only': se_analog,
    }
