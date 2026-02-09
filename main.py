"""
5G mmWave Adaptive Beamforming System -- End-to-End Demo

"""

import os
import numpy as np

from src.antenna_array import UniformLinearArray
from src.channel_model import generate_channel_matrix, compute_path_loss
from src.hybrid_beamforming import spectral_efficiency_vs_snr
from src.beam_tracking import simulate_beam_tracking
from src import visualization as viz


def main():
    SEED = 42
    rng = np.random.default_rng(SEED)

    # System parameters
    fc_ghz = 28.0             
    N_t = 32                  
    N_r = 16                  
    N_RF = 4                  
    N_s = 2                   
    d = 0.5                   

    # Channel parameters
    d_3d = 80.0               
    d_2d = 78.0               
    h_ut = 1.5                
    los = True                

    # Tracking parameters
    dt = 0.01                 
    num_tracking_steps = 200  

    # Output directory
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("  5G mmWave Adaptive Beamforming System")
    print("  Carrier: 28 GHz | TX: 32 ant | RX: 16 ant | RF: 4")
    print("=" * 60)

    # Step 1: Create Antenna Arrays 
    print("\n[1/6] Creating antenna arrays...")
    tx_array = UniformLinearArray(N_t, d)
    rx_array = UniformLinearArray(N_r, d)
    print(f"  TX: {N_t}-element ULA, RX: {N_r}-element ULA")
    print(f"  Element spacing: {d} wavelengths")

    # Step 2: Beam Pattern Visualization 
    print("\n[2/6] Computing beam patterns...")
    theta_grid = np.linspace(-np.pi / 2, np.pi / 2, 1000)

    af_broadside = tx_array.array_factor(theta_grid, 0.0)
    af_steered_30 = tx_array.array_factor(theta_grid, np.radians(30))
    af_steered_neg15 = tx_array.array_factor(theta_grid, np.radians(-15))

    viz.plot_beam_pattern_polar(
        theta_grid,
        {
            'Broadside (0 deg)': af_broadside,
            'Steered +30 deg': af_steered_30,
            'Steered -15 deg': af_steered_neg15,
        },
        title=f'Beam Pattern ({N_t}-Element ULA)',
        save_path=os.path.join(output_dir, 'beam_pattern.png'),
    )
    print("  Saved beam_pattern.png")

    # Step 3: Generate 3GPP Channel 
    print("\n[3/6] Generating 3GPP TR 38.901 channel...")
    H, channel_info = generate_channel_matrix(
        tx_array, rx_array, fc_ghz, d_3d, d_2d, h_ut,
        los=los, aod_los=np.radians(15), aoa_los=np.radians(-20),
        rng=rng,
    )
    pl = compute_path_loss(d_3d, fc_ghz, h_ut, los)
    print(f"  Channel matrix: {H.shape[0]}x{H.shape[1]} complex")
    print(f"  Frobenius norm: {np.linalg.norm(H):.4f}")
    print(f"  Path loss: {pl:.1f} dB")
    print(f"  Clusters: {channel_info['num_clusters']} "
          f"(K={channel_info['k_factor_db']:.1f} dB)")

    viz.plot_channel_power_delay_angle(
        channel_info['cluster_delays'],
        channel_info['cluster_powers_db'],
        channel_info['cluster_aods'],
        save_path=os.path.join(output_dir, 'channel_profile.png'),
    )
    print("  Saved channel_profile.png")

    # Step 4: Hybrid Beamforming Comparison 
    print("\n[4/6] Running hybrid beamforming algorithms...")
    snr_range = np.arange(-20, 21, 5)
    print(f"  SNR range: {snr_range[0]} to {snr_range[-1]} dB "
          f"({len(snr_range)} points)")
    print(f"  RF chains: {N_RF}, Data streams: {N_s}")

    se_results = spectral_efficiency_vs_snr(
        H, tx_array, rx_array, snr_range, N_RF, N_s,
    )

    # Print comparison at 0 dB
    idx_0db = np.argmin(np.abs(snr_range))
    print(f"\n  Spectral Efficiency at {snr_range[idx_0db]} dB SNR:")
    print(f"    Optimal Digital:  {se_results['optimal_digital'][idx_0db]:.2f} bits/s/Hz")
    print(f"    OMP Hybrid:       {se_results['omp_hybrid'][idx_0db]:.2f} bits/s/Hz")
    print(f"    Alt. Min. Hybrid: {se_results['alt_min_hybrid'][idx_0db]:.2f} bits/s/Hz")
    print(f"    Analog Only:      {se_results['analog_only'][idx_0db]:.2f} bits/s/Hz")

    viz.plot_spectral_efficiency_vs_snr(
        se_results,
        save_path=os.path.join(output_dir, 'spectral_efficiency.png'),
    )
    print("  Saved spectral_efficiency.png")

    # Step 5: EKF Beam Tracking 
    print("\n[5/6] Running EKF beam tracking simulation...")
    initial_pos = np.array([60.0, 20.0])
    initial_vel = np.array([2.0, 5.0])
    speed = np.linalg.norm(initial_vel)
    print(f"  Initial position: ({initial_pos[0]:.0f}, {initial_pos[1]:.0f}) m")
    print(f"  Speed: {speed:.1f} m/s ({speed * 3.6:.1f} km/h)")
    print(f"  Duration: {num_tracking_steps * dt:.1f} s "
          f"({num_tracking_steps} steps @ {dt * 1000:.0f} ms)")

    tracking_results = simulate_beam_tracking(
        tx_array=tx_array,
        channel_func=lambda aod: generate_channel_matrix(
            tx_array, rx_array, fc_ghz, d_3d, d_2d, h_ut,
            los=True, aod_los=aod, aoa_los=0.0, rng=rng,
        )[0],
        num_steps=num_tracking_steps,
        dt=dt,
        initial_pos=initial_pos,
        initial_vel=initial_vel,
        snr_db=10.0,
        process_noise_std=0.5,
        measurement_noise_std=np.radians(2.0),
        rng=rng,
    )

    # Compute tracking RMSE
    from src.utils import wrap_angle
    aod_errors = np.degrees(np.array([
        wrap_angle(t - e) for t, e
        in zip(tracking_results['true_aods'], tracking_results['estimated_aods'])
    ]))
    rmse = np.sqrt(np.mean(aod_errors ** 2))
    print(f"  Tracking RMSE: {rmse:.2f} degrees")
    print(f"  Mean SNR (tracking): {np.mean(tracking_results['snr_tracking']):.1f} dB")
    print(f"  Mean SNR (fixed):    {np.mean(tracking_results['snr_fixed']):.1f} dB")

    time_axis = np.arange(num_tracking_steps) * dt

    viz.plot_beam_tracking_trajectory(
        tracking_results['true_aods'],
        tracking_results['estimated_aods'],
        time_axis,
        save_path=os.path.join(output_dir, 'tracking_trajectory.png'),
    )
    print("  Saved tracking_trajectory.png")

    viz.plot_snr_over_time(
        time_axis,
        tracking_results['snr_tracking'],
        tracking_results['snr_perfect'],
        tracking_results['snr_fixed'],
        save_path=os.path.join(output_dir, 'tracking_snr.png'),
    )
    print("  Saved tracking_snr.png")

    viz.plot_user_trajectory(
        tracking_results['positions'],
        bs_position=np.array([0.0, 0.0]),
        save_path=os.path.join(output_dir, 'user_trajectory.png'),
    )
    print("  Saved user_trajectory.png")

    # Step 6: Summary 
    print("\n" + "=" * 60)
    print("  Simulation Complete!")
    print("=" * 60)
    print(f"\n  Output directory: {output_dir}/")
    print("  Generated files:")
    for fname in sorted(os.listdir(output_dir)):
        fpath = os.path.join(output_dir, fname)
        size_kb = os.path.getsize(fpath) / 1024
        print(f"    {fname} ({size_kb:.0f} KB)")


if __name__ == '__main__':
    main()
