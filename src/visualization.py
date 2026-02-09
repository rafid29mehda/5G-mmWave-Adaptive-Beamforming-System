"""Visualization functions for beamforming system outputs.

All plot functions accept a save_path parameter. If provided, the figure
is saved to that path; otherwise plt.show() is called for interactive display.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt


def _save_or_show(fig, save_path):
    """Save figure to file or show interactively."""
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()


def plot_beam_pattern_polar(theta_grid, patterns, title, save_path=None):
    """Polar plot of beam pattern(s).

    Args:
        theta_grid: angle values in radians, shape (K,).
        patterns: dict mapping label -> array factor in dB, shape (K,).
        title: plot title.
        save_path: if provided, saves figure to this path.
    """
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(8, 8))

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    for i, (label, af_db) in enumerate(patterns.items()):
        # Clip to dynamic range
        af_clipped = np.maximum(af_db, -40.0)
        ax.plot(theta_grid, af_clipped, color=colors[i % len(colors)],
                linewidth=1.5, label=label)

    ax.set_theta_zero_location('N')  # 0 degrees at top (broadside)
    ax.set_theta_direction(-1)       # clockwise
    ax.set_thetamin(-90)
    ax.set_thetamax(90)
    ax.set_rlim(-40, 0)
    ax.set_rticks([-40, -30, -20, -10, 0])
    ax.set_rlabel_position(135)
    ax.set_xlabel('Angle from Broadside')
    ax.set_title(title, pad=20, fontsize=14)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    ax.grid(True, alpha=0.3)

    _save_or_show(fig, save_path)


def plot_spectral_efficiency_vs_snr(results, save_path=None):
    """Line plot of spectral efficiency vs SNR for all algorithms.

    Args:
        results: dict with 'snr_db', 'optimal_digital', 'omp_hybrid',
                 'alt_min_hybrid', 'analog_only'.
        save_path: if provided, saves figure.
    """
    fig, ax = plt.subplots(figsize=(10, 7))

    snr = results['snr_db']
    ax.plot(snr, results['optimal_digital'], 'k-o', linewidth=2,
            markersize=6, label='Optimal Digital (SVD)')
    ax.plot(snr, results['omp_hybrid'], 'b-s', linewidth=2,
            markersize=6, label='OMP Hybrid')
    ax.plot(snr, results['alt_min_hybrid'], 'r-^', linewidth=2,
            markersize=6, label='Alt. Min. Hybrid')
    ax.plot(snr, results['analog_only'], 'g--d', linewidth=2,
            markersize=6, label='Analog Only')

    ax.set_xlabel('SNR (dB)', fontsize=12)
    ax.set_ylabel('Spectral Efficiency (bits/s/Hz)', fontsize=12)
    ax.set_title('Spectral Efficiency Comparison: Hybrid Beamforming', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(snr[0], snr[-1])
    ax.set_ylim(bottom=0)

    _save_or_show(fig, save_path)


def plot_beam_tracking_trajectory(true_aods, estimated_aods, time_axis,
                                  save_path=None):
    """Two-panel plot: AoD tracking and tracking error over time.

    Args:
        true_aods: true AoD in radians, shape (T,).
        estimated_aods: estimated AoD in radians, shape (T,).
        time_axis: time in seconds, shape (T,).
        save_path: if provided, saves figure.
    """
    true_deg = np.degrees(true_aods)
    est_deg = np.degrees(estimated_aods)
    error_deg = np.degrees(np.array([wrap_angle(t - e)
                                     for t, e in zip(true_aods, estimated_aods)]))

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Top panel: AoD trajectory
    axes[0].plot(time_axis, true_deg, 'b-', linewidth=1.5, label='True AoD')
    axes[0].plot(time_axis, est_deg, 'r--', linewidth=1.5, label='EKF Estimate')
    axes[0].set_ylabel('AoD (degrees)', fontsize=12)
    axes[0].set_title('EKF Beam Tracking Performance', fontsize=14)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # Bottom panel: tracking error
    axes[1].plot(time_axis, error_deg, 'k-', linewidth=1.0)
    axes[1].axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    rmse = np.sqrt(np.mean(error_deg ** 2))
    axes[1].axhline(y=rmse, color='r', linestyle='--', alpha=0.7,
                    label=f'RMSE = {rmse:.2f} deg')
    axes[1].axhline(y=-rmse, color='r', linestyle='--', alpha=0.7)
    axes[1].set_xlabel('Time (s)', fontsize=12)
    axes[1].set_ylabel('Tracking Error (degrees)', fontsize=12)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    _save_or_show(fig, save_path)


def plot_snr_over_time(time_axis, snr_tracking, snr_perfect, snr_fixed,
                       save_path=None):
    """SNR comparison over time: EKF tracking vs oracle vs fixed beam.

    Args:
        time_axis: time in seconds, shape (T,).
        snr_tracking: SNR with EKF-steered beam in dB, shape (T,).
        snr_perfect: SNR with oracle beam in dB, shape (T,).
        snr_fixed: SNR with fixed beam in dB, shape (T,).
        save_path: if provided, saves figure.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(time_axis, snr_perfect, 'g-', linewidth=1.5, alpha=0.8,
            label='Oracle (Perfect Beam)')
    ax.plot(time_axis, snr_tracking, 'b-', linewidth=1.5,
            label='EKF Tracking')
    ax.plot(time_axis, snr_fixed, 'r--', linewidth=1.5,
            label='Fixed Beam (No Tracking)')

    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_ylabel('Received SNR (dB)', fontsize=12)
    ax.set_title('SNR Over Time: Beam Tracking Comparison', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    _save_or_show(fig, save_path)


def plot_user_trajectory(positions, bs_position, save_path=None):
    """Bird's-eye view of user trajectory with BS location.

    Args:
        positions: user positions, shape (T, 2) in meters.
        bs_position: BS position [x, y] in meters.
        save_path: if provided, saves figure.
    """
    fig, ax = plt.subplots(figsize=(8, 8))

    # User trajectory
    ax.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=1.5,
            label='UE Trajectory')
    ax.plot(positions[0, 0], positions[0, 1], 'go', markersize=10,
            label='Start', zorder=5)
    ax.plot(positions[-1, 0], positions[-1, 1], 'rs', markersize=10,
            label='End', zorder=5)

    # Base station
    ax.plot(bs_position[0], bs_position[1], 'k^', markersize=15,
            label='Base Station', zorder=5)

    # Draw line from BS to start and end positions
    ax.plot([bs_position[0], positions[0, 0]],
            [bs_position[1], positions[0, 1]], 'g:', alpha=0.5)
    ax.plot([bs_position[0], positions[-1, 0]],
            [bs_position[1], positions[-1, 1]], 'r:', alpha=0.5)

    ax.set_xlabel('X (meters)', fontsize=12)
    ax.set_ylabel('Y (meters)', fontsize=12)
    ax.set_title('User Trajectory (Top View)', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')

    _save_or_show(fig, save_path)


def plot_channel_power_delay_angle(cluster_delays, cluster_powers_db,
                                   cluster_aods, save_path=None):
    """Scatter plot of channel power-delay-angle profile.

    Args:
        cluster_delays: delays in nanoseconds, shape (N_c,).
        cluster_powers_db: powers in dB, shape (N_c,).
        cluster_aods: AoD in degrees, shape (N_c,).
        save_path: if provided, saves figure.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Scale marker sizes by power (linear scale, relative to max)
    powers_lin = 10.0 ** (cluster_powers_db / 10.0)
    sizes = 200 * powers_lin / np.max(powers_lin) + 20

    scatter = ax.scatter(cluster_delays, cluster_aods, s=sizes,
                         c=cluster_powers_db, cmap='hot_r',
                         edgecolors='black', linewidths=0.5, alpha=0.8)

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Cluster Power (dB)', fontsize=11)

    ax.set_xlabel('Delay (ns)', fontsize=12)
    ax.set_ylabel('AoD (degrees)', fontsize=12)
    ax.set_title('Channel Power-Delay-Angle Profile', fontsize=14)
    ax.grid(True, alpha=0.3)

    _save_or_show(fig, save_path)


# Import wrap_angle here to avoid circular import issues at module level
from .utils import wrap_angle
