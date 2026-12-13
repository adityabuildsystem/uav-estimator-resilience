from faults.gyro_bias_step import inject_gyro_bias
import numpy as np
import pytest

def test_samples_before_fault_injection():
    gyro = np.array([
        [1.0,2.0,3.0],
        [1.0,2.0,3.0],
        [1.0,2.0,3.0],
        [1.0,2.0,3.0]
    ])
    time = np.array([0,20,40,60])

    faulty = inject_gyro_bias(gyro, time, 40, 0.05, axis='z')
    assert np.allclose(faulty[:2], gyro[:2])

def test_samples_after_fault_injection():
    gyro = np.array([
            [1.0,2.0,3.0],
            [1.0,2.0,3.0],
            [1.0,2.0,3.0],
            [1.0,2.0,3.0]
        ])
    time = np.array([0,20,40,60])
    
    faulty = inject_gyro_bias(gyro, time, 40, 0.05, axis='z')
    assert np.allclose(faulty[2:, 2], [3.05,3.05])

def test_only_selected_axis_change():
    gyro = np.array([
            [1.0,2.0,3.0],
            [1.0,2.0,3.0],
            [1.0,2.0,3.0],
            [1.0,2.0,3.0]
        ])
    time = np.array([0,20,40,60])

    faulty = inject_gyro_bias(gyro, time, 40, 0.05, axis='z')

    assert np.allclose(faulty[2:,0], gyro[2:,0])
    assert np.allclose(faulty[2:,1], gyro[2:,1])
    assert np.allclose(faulty[2:,2], gyro[2:,2] + 0.05)

def test_original_measurements_unchanged():
    gyro = np.array([
            [1.0,2.0,3.0],
            [1.0,2.0,3.0],
            [1.0,2.0,3.0],
            [1.0,2.0,3.0]
        ])
    original_gyro = gyro.copy()
    time = np.array([0,20,40,60])
    
    faulty = inject_gyro_bias(gyro, time, 40, 0.05, axis='z')
    assert np.array_equal(gyro, original_gyro)
    assert not np.shares_memory(gyro, faulty)

def test_invalid_axis():
    gyro = np.array((4,3))
    time = np.array([0,20,40,60])
    with pytest.raises(ValueError):
        inject_gyro_bias(gyro, time, 40, 0.05, axis='a')

def test_invalid_gyro_shape():
    gyro = np.zeros((4,2))
    time = np.array([0,20,40,60])
    with pytest.raises(ValueError):
        inject_gyro_bias(gyro, time, 40, 0.05, axis='z')