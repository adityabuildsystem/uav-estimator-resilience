import numpy as np
import pytest

from estimator.attitude_ekf import AttitudeEKF


def test_initialization_level():
    ekf = AttitudeEKF(dt=0.01)
    result = ekf.update(
        np.array([0.0, 0.0, 9.81]),
        np.zeros(3)
    )
    assert ekf.initialized
    assert np.allclose(result, np.zeros(3), atol=1e-8)


def test_initialization_with_roll():
    ekf = AttitudeEKF(dt=0.01)
    roll = np.deg2rad(10)
    accel = np.array([
        0.0,
        9.81 * np.sin(roll),
        9.81 * np.cos(roll)
    ])

    result = ekf.update(accel, np.zeros(3))
    assert np.isclose(result[0], roll)
    assert np.isclose(result[1], 0.0)
    assert np.isclose(result[2], 0.0)


def test_quaternion_remains_normalized():
    ekf = AttitudeEKF(dt=0.01)

    accel = np.array([0.0, 0.0, 9.81])
    gyro = np.array([0.1, 0.2, 0.3])

    ekf.update(accel, gyro)

    for _ in range(1000):
        ekf.update(accel, gyro)

    assert np.isclose(np.linalg.norm(ekf.q), 1.0)


def test_yaw_integration():
    ekf = AttitudeEKF(dt=0.01)

    accel = np.array([0.0, 0.0, 9.81])
    gyro = np.array([0.0, 0.0, 0.1])

    ekf.update(accel, gyro)
    result = ekf.update(accel, gyro)

    assert np.isclose(result[2], 0.001, atol=1e-8)


def test_accelerometer_correction_reduces_roll_error():
    ekf = AttitudeEKF(dt=0.01)

    level_accel = np.array([0.0, 0.0, 9.81])

    ekf.update(level_accel, np.zeros(3))

    # Gyroscope predicts a small roll rotation.
    ekf.update(
        level_accel,
        np.array([0.1, 0.0, 0.0])
    )

    estimated_roll = ekf.quaternion_to_euler(ekf.q)[0]

    assert 0.0 < estimated_roll < 0.001


def test_dropout_rejects_accelerometer_update():
    ekf = AttitudeEKF(dt=0.01)

    level_accel = np.array([0.0, 0.0, 9.81])

    ekf.update(level_accel, np.zeros(3))

    ekf.update(
        np.zeros(3),
        np.array([0.0, 0.0, 0.1])
    )

    result = ekf.quaternion_to_euler(ekf.q)

    assert np.isclose(result[2], 0.001, atol=1e-8)


def test_covariance_symmetric_and_positive_semidefinite():
    ekf = AttitudeEKF(dt=0.01)

    accel = np.array([0.0, 0.0, 9.81])
    gyro = np.array([0.1, 0.2, 0.3])

    ekf.update(accel, gyro)

    for _ in range(100):
        ekf.update(accel, gyro)

    assert np.allclose(ekf.P, ekf.P.T, atol=1e-10)

    eigenvalues = np.linalg.eigvalsh(ekf.P)

    assert np.all(eigenvalues >= -1e-10)


def test_invalid_accel_shape():
    ekf = AttitudeEKF(dt=0.01)

    with pytest.raises(ValueError):
        ekf.update(np.array([0.0, 9.81]), np.zeros(3))


def test_invalid_gyro_values():
    ekf = AttitudeEKF(dt=0.01)

    with pytest.raises(ValueError):
        ekf.update(
            np.array([0.0, 0.0, 9.81]),
            np.array([0.0, np.nan, 0.0])
        )


def test_invalid_initial_acceleration():
    ekf = AttitudeEKF(dt=0.01)

    with pytest.raises(ValueError):
        ekf.update(
            np.array([0.0, 0.0, 15.0]),
            np.zeros(3)
        )
