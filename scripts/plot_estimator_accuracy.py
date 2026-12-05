import os
import matplotlib.pyplot as plt
import numpy as np
from sim.generate_imu_data import generate_imu_data
from estimator.complementary_filter import ComplementaryFilter

imu_data = generate_imu_data(duration_s=120.0, sample_rate_hz=100.0, seed=42)
cf = ComplementaryFilter(dt=1.0 / 100.0)
time = imu_data["time"]
true_attitude = imu_data["euler_angles"]
gyro_measurements = imu_data["gyro_measurements"]
accel_measurements = imu_data["accel_measurements"]
estimated_attitude = np.zeros_like(true_attitude)

for i in range(len(time)):
    estimated_attitude[i] = cf.update(accel_measurements[i], gyro_measurements[i])

print("True attitude shape:", true_attitude.shape)
print("Estimated attitude shape:", estimated_attitude.shape)
print("All estimates finite:", np.all(np.isfinite(estimated_attitude)))

error = (estimated_attitude - true_attitude + np.pi) % (2 * np.pi) - np.pi
error_deg = np.rad2deg(error)

rmse_deg = np.sqrt(np.mean(error_deg**2, axis=0))
print(f"Roll RMSE:  {rmse_deg[0]:.4f} degrees")
print(f"Pitch RMSE: {rmse_deg[1]:.4f} degrees")
print(f"Yaw RMSE:   {rmse_deg[2]:.4f} degrees")


axis_names = ["Roll", "Pitch", "Yaw"]
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

for i in range(3):
    axes[i].plot(time, np.rad2deg(true_attitude[:, i]), label="Ground Truth")

    axes[i].plot(time, np.rad2deg(estimated_attitude[:, i]), label="Estimated", alpha=0.8)

    axes[i].set_ylabel(f"{axis_names[i]} (deg)")
    axes[i].set_title(f"{axis_names[i]} — RMSE: {rmse_deg[i]:.4f} deg")
    axes[i].legend()
    axes[i].grid(True)

axes[2].set_xlabel("Time (seconds)")
fig.suptitle("Complementary Filter: Estimated vs Ground Truth")
fig.tight_layout()
os.makedirs("reports", exist_ok=True)
fig.savefig("reports/complementary_filter_estimation.png", dpi=300, bbox_inches="tight")

plt.show()