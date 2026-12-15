
import numpy as np
import matplotlib.pyplot as plt
import os

from sim.generate_imu_data import generate_imu_data
from estimator.complementary_filter import ComplementaryFilter
from estimator.attitude_ekf import AttitudeEKF


sample_rate_hz = 100.0
dt = 1.0 / sample_rate_hz

data = generate_imu_data(
    duration_s=120.0,
    sample_rate_hz=sample_rate_hz,
    seed=42
)

time = data["time"]
truth = data["euler_angles"]
gyro = data["gyro_measurements"]
accel = data["accel_measurements"]

complementary = ComplementaryFilter(dt)
ekf = AttitudeEKF(dt)

complementary_estimate = np.zeros_like(truth)
ekf_estimate = np.zeros_like(truth)

for i in range(len(time)):
    complementary_estimate[i] = complementary.update(
        accel[i], gyro[i]
    )

    ekf_estimate[i] = ekf.update(
        accel[i], gyro[i]
    )


def calculate_rmse(estimate, reference):
    error = (estimate - reference + np.pi) % (2*np.pi) - np.pi

    return np.rad2deg(
        np.sqrt(np.mean(error**2, axis=0))
    )


cf_rmse = calculate_rmse(complementary_estimate, truth)
ekf_rmse = calculate_rmse(ekf_estimate, truth)

print("\n--- Estimator Comparison ---")

for i, axis in enumerate(["Roll", "Pitch", "Yaw"]):
    print(
        f"{axis}: Complementary={cf_rmse[i]:.4f} deg | "
        f"EKF={ekf_rmse[i]:.4f} deg"
    )


# Plot estimates
fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)

for i, axis in enumerate(["Roll", "Pitch", "Yaw"]):
    axes[i].plot(
        time,
        np.rad2deg(truth[:, i]),
        label="Ground truth"
    )

    axes[i].plot(
        time,
        np.rad2deg(complementary_estimate[:, i]),
        label="Complementary filter",
        alpha=0.8
    )

    axes[i].plot(
        time,
        np.rad2deg(ekf_estimate[:, i]),
        label="EKF",
        alpha=0.8
    )

    axes[i].set_ylabel(f"{axis} (deg)")
    axes[i].grid(True)
    axes[i].legend()

axes[-1].set_xlabel("Time (seconds)")

fig.suptitle("Complementary Filter vs Quaternion Attitude EKF")
fig.tight_layout()

os.makedirs("reports", exist_ok=True)

fig.savefig(
    "reports/estimator_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
