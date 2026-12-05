import numpy as np
import pytest

from estimator.complementary_filter import ComplementaryFilter

def test_initial_state():
    cf = ComplementaryFilter(dt=0.01)
    assert cf.initialized is False
    assert np.array_equal(cf.attitude, np.zeros(3))


def test_stationary_level_initialization():
    cf = ComplementaryFilter(dt=0.01)
    accel = np.array([0.0, 0.0, 9.81])
    gyro = np.zeros(3)
    attitude = cf.update(accel, gyro)
    assert cf.initialized is True
    assert np.allclose(attitude, [0.0, 0.0, 0.0], atol=1e-8)


def test_tilted_initialization():
    cf = ComplementaryFilter(dt=0.01)
    roll = np.deg2rad(10)
    accel = np.array([0.0, 9.81 * np.sin(roll), 9.81 * np.cos(roll)])
    gyro = np.zeros(3)
    attitude = cf.update(accel, gyro)
    assert np.isclose(attitude[0], roll)
    assert np.isclose(attitude[1], 0.0)
    assert np.isclose(attitude[2], 0.0)


def test_gyro_yaw_integration():
    dt = 0.01
    cf = ComplementaryFilter(dt=dt)
    accel = np.array([0.0, 0.0, 9.81])
    gyro = np.array([0.0, 0.0, 0.1])
    cf.update(accel, gyro)
    attitude = cf.update(accel, gyro)
    expected_yaw = 0.1 * dt
    assert np.isclose(attitude[2], expected_yaw)


def test_accelerometer_correction_preserves_yaw():
    cf = ComplementaryFilter(dt=0.01)
    level_accel = np.array([0.0, 0.0, 9.81])
    gyro = np.array([0.0, 0.0, 0.1])
    cf.update(level_accel, gyro)
    cf.update(level_accel, gyro)
    yaw_before = cf.attitude[2]
    roll = np.deg2rad(10)
    tilted_accel = np.array([0.0, 9.81 * np.sin(roll), 9.81 * np.cos(roll)])
    attitude = cf.update(tilted_accel, np.zeros(3))
    assert np.isclose(attitude[2], yaw_before)


def test_accelerometer_gate_rejects_bad_measurement():
    cf = ComplementaryFilter(dt=0.01)
    level_accel = np.array([0.0, 0.0, 9.81])
    zero_gyro = np.zeros(3)
    cf.update(level_accel, zero_gyro)
    bad_accel = np.array([0.0, 0.0, 15.0])
    attitude = cf.update(bad_accel, np.array([0.0, 0.0, 0.1]))
    assert np.isclose(attitude[2], 0.001)


def test_invalid_accel_shape():
    cf = ComplementaryFilter(dt=0.01)
    with pytest.raises(ValueError):
        cf.update(np.array([9.81, 0.0]), np.zeros(3))


def test_invalid_gyro_shape():
    cf = ComplementaryFilter(dt=0.01)

    with pytest.raises(ValueError):
        cf.update(np.array([0.0, 0.0, 9.81]), np.array([0.1, 0.2]))


def test_non_finite_input():
    cf = ComplementaryFilter(dt=0.01)
    accel = np.array([0.0, 0.0, 9.81])
    gyro = np.array([0.0, np.nan, 0.0])

    with pytest.raises(ValueError):
        cf.update(accel, gyro)


def test_invalid_initial_acceleration():
    cf = ComplementaryFilter(dt=0.01)
    accel = np.array([0.0, 0.0, 15.0])
    gyro = np.zeros(3)

    with pytest.raises(ValueError):
        cf.update(accel, gyro)

    assert cf.initialized is False


@pytest.mark.parametrize(
    "dt,tau_filter",
    [
        (-0.01, 0.5),
        (0.01, -0.5),
        (0.0, 0.5),
        (0.01, 0.0),
    ]
)
def test_invalid_time_parameters(dt, tau_filter):
    with pytest.raises(ValueError):
        ComplementaryFilter(dt=dt, tau_filter=tau_filter)
