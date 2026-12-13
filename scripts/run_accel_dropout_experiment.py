
import numpy as np
import matplotlib.pyplot as plt

from sim.generate_imu_data import generate_imu_data
from estimator.complementary_filter import ComplementaryFilter
from faults.accel_dropout import inject_accel_dropout


# Simulation configuration
sample_rate_hz = 100.0
dt = 1.0 / sample_rate_hz

imu_data = generate_imu_data(
    duration_s=120.0,
    sample_rate_hz=sample_rate_hz,
    seed=42
)

time = imu_data["time"]
true_attitude = imu_data["euler_angles"]
gyro = imu_data["gyro_measurements"]
accel = imu_data["accel_measurements"]


# Inject accelerometer dropout
faulty_accel = inject_accel_dropout(
    accel,
    time,
    start_s=40.0,
    duration_s=5.0
)


# Run nominal and faulty estimators
nominal_filter = ComplementaryFilter(dt)
faulty_filter = ComplementaryFilter(dt)

nominal_attitude = np.zeros_like(true_attitude)
faulty_attitude = np.zeros_like(true_attitude)

for i in range(len(time)):
    nominal_attitude[i] = nominal_filter.update(
        accel[i], gyro[i]
    )

    faulty_attitude[i] = faulty_filter.update(
        faulty_accel[i], gyro[i]
    )


# Calculate wrapped angular errors
nominal_error = (
    nominal_attitude - true_attitude + np.pi
) % (2 * np.pi) - np.pi

faulty_error = (
    faulty_attitude - true_attitude + np.pi
) % (2 * np.pi) - np.pi


# Calculate RMSE in degrees
nominal_rmse = np.rad2deg(
    np.sqrt(np.mean(nominal_error**2, axis=0))
)

faulty_rmse = np.rad2deg(
    np.sqrt(np.mean(faulty_error**2, axis=0))
)


# Calculate RMSE during dropout only
dropout_mask = (time >= 40.0) & (time < 45.0)

dropout_rmse = np.rad2deg(
    np.sqrt(
        np.mean(faulty_error[dropout_mask]**2, axis=0)
    )
)


print("\n--- Accelerometer Dropout Experiment ---")
print("Fault start: 40 seconds")
print("Fault duration: 5 seconds")
print("Fault behavior: accelerometer output set to zero")

print("\n--- Full-run RMSE ---")

for i, axis in enumerate(["Roll", "Pitch", "Yaw"]):
    print(
        f"{axis}: Nominal={nominal_rmse[i]:.4f} deg | "
        f"Faulty={faulty_rmse[i]:.4f} deg"
    )

print("\n--- RMSE During Dropout ---")

for i, axis in enumerate(["Roll", "Pitch", "Yaw"]):
    print(f"{axis}: {dropout_rmse[i]:.4f} deg")


# Plot attitude errors
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

for i, axis in enumerate(["Roll", "Pitch", "Yaw"]):
    axes[i].plot(
        time,
        np.rad2deg(nominal_error[:, i]),
        label="Nominal error"
    )

    axes[i].plot(
        time,
        np.rad2deg(faulty_error[:, i]),
        label="Dropout error"
    )

    axes[i].axvspan(40, 45, alpha=0.2, color="red",
                    label="Dropout interval")

    axes[i].set_ylabel(f"{axis} error (deg)")
    axes[i].grid(True)
    axes[i].legend()

axes[-1].set_xlabel("Time (seconds)")
fig.suptitle("Complementary Filter: Accelerometer Dropout Response")
fig.tight_layout()

import os
os.makedirs("reports", exist_ok=True)

fig.savefig(
    "reports/accel_dropout_experiment.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
