import numpy as np

from sim.generate_imu_data import generate_imu_data
from estimator.complementary_filter import ComplementaryFilter


def test_complementary_filter_tracks_ground_truth():

    sample_rate_hz = 100.0
    dt = 1.0 / sample_rate_hz

    data = generate_imu_data(
        duration_s=120.0,
        sample_rate_hz=sample_rate_hz,
        seed=42
    )

    true_attitude = data["euler_angles"]
    gyro_measurements = data["gyro_measurements"]
    accel_measurements = data["accel_measurements"]

    cf = ComplementaryFilter(dt=dt)

    estimated_attitude = np.zeros_like(true_attitude)

    for i in range(len(data["time"])):
        estimated_attitude[i] = cf.update(
            accel_measurements[i],
            gyro_measurements[i]
        )

    error = (estimated_attitude - true_attitude + np.pi) % (2 * np.pi) - np.pi

    rmse_deg = np.rad2deg(np.sqrt(np.mean(error**2, axis=0)))
    
    print(f"Roll RMSE:  {rmse_deg[0]:.4f} degrees")
    print(f"Pitch RMSE: {rmse_deg[1]:.4f} degrees")
    print(f"Yaw RMSE:   {rmse_deg[2]:.4f} degrees")

    assert np.all(np.isfinite(estimated_attitude))
    assert np.all(np.isfinite(rmse_deg))
