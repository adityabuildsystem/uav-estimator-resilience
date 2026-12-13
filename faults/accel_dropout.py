
import numpy as np


def inject_accel_dropout(accel_measurements, time, start_s, duration_s):
    accel_measurements = np.asarray(accel_measurements, dtype=float)
    time = np.asarray(time, dtype=float)

    if accel_measurements.ndim != 2 or accel_measurements.shape[1] != 3:
        raise ValueError("accel_measurements must have shape (N, 3)")

    if time.ndim != 1 or len(time) != len(accel_measurements):
        raise ValueError("time must have shape (N,) matching measurements")

    if not np.all(np.isfinite(accel_measurements)):
        raise ValueError("Accelerometer measurements must be finite")

    if not np.all(np.isfinite(time)):
        raise ValueError("Time must contain finite values")

    if not np.isfinite(start_s) or not np.isfinite(duration_s):
        raise ValueError("start_s and duration_s must be finite")

    if start_s < 0 or duration_s <= 0:
        raise ValueError("start_s must be nonnegative and duration_s positive")

    if np.any(np.diff(time) < 0):
        raise ValueError("Time must be monotonically increasing")

    faulty_accel = accel_measurements.copy()

    dropout_mask = (
        (time >= start_s) &
        (time < start_s + duration_s)
    )

    faulty_accel[dropout_mask] = 0.0

    return faulty_accel