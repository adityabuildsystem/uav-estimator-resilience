import numpy as np

def inject_gyro_bias(gyro_measurements, time, start_s, magnitude, axis='z'):
    gyro_measurements = np.asarray(gyro_measurements, dtype=float)
    time = np.asarray(time, dtype=float)

    if gyro_measurements.ndim != 2 or gyro_measurements.shape[1] != 3:
        raise ValueError("gyro_measurements must be a 2D array with shape (N, 3)")
    if time.ndim != 1 or len(time) != len(gyro_measurements):
        raise ValueError("time must be a 1D array with the same length as gyro_measurements")
    if not np.all(np.isfinite(gyro_measurements)):
        raise ValueError("gyro_measurements contains non-finite values")
    if not np.all(np.isfinite(time)):
        raise ValueError("time contains non-finite values")
    if not np.isfinite(start_s) or not np.isfinite(magnitude):
        raise ValueError("start_s and magnitude must be finite")
    if axis not in ['x', 'y', 'z']:
        raise ValueError("axis must be one of 'x', 'y', or 'z'")
    if np.any(np.diff(time) <= 0):
        raise ValueError("time must be strictly increasing")

    axis_index = {'x': 0, 'y': 1, 'z': 2}[axis]
    faulty_measurements = gyro_measurements.copy()
    fault_active = time >= start_s
    faulty_measurements[fault_active, axis_index] += magnitude
    return faulty_measurements
