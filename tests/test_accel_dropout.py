
import numpy as np
import pytest

from faults.accel_dropout import inject_accel_dropout


def create_data():
    accel = np.full((7, 3), [0.0, 0.0, 9.81])
    time = np.array([0, 20, 39, 40, 42, 44.99, 45])
    return accel, time


def test_dropout_samples_are_zero():
    accel, time = create_data()

    faulty = inject_accel_dropout(accel, time, 40, 5)

    assert np.allclose(faulty[3:6], 0.0)


def test_samples_outside_dropout_unchanged():
    accel, time = create_data()

    faulty = inject_accel_dropout(accel, time, 40, 5)

    assert np.allclose(faulty[:3], accel[:3])
    assert np.allclose(faulty[6:], accel[6:])


def test_original_measurements_unchanged():
    accel, time = create_data()
    original = accel.copy()

    faulty = inject_accel_dropout(accel, time, 40, 5)

    assert np.array_equal(accel, original)
    assert not np.shares_memory(accel, faulty)


def test_invalid_measurement_shape():
    accel = np.zeros((10, 2))
    time = np.arange(10)

    with pytest.raises(ValueError):
        inject_accel_dropout(accel, time, 4, 2)


def test_invalid_duration():
    accel, time = create_data()

    with pytest.raises(ValueError):
        inject_accel_dropout(accel, time, 40, 0)


def test_invalid_time_shape():
    accel = np.zeros((5, 3))
    time = np.arange(4)

    with pytest.raises(ValueError):
        inject_accel_dropout(accel, time, 2, 1)
