import numpy as np

from sim.generate_imu_data import generate_imu_data
from estimator.complementary_filter import ComplementaryFilter
from faults.gyro_bias_step import inject_gyro_bias

sample_rate_hz = 100
dt = 1/sample_rate_hz

imu_data = generate_imu_data(120, sample_rate_hz, seed=42)

time = imu_data['time']
true_attitude = imu_data['euler_angles']
gyro_measurements = imu_data['gyro_measurements']
accel_measurements = imu_data['accel_measurements']

faulty_gyro = inject_gyro_bias(gyro_measurements, time, 40, 0.05, axis='z')

print('Original gyro shape', gyro_measurements.shape)
print('Faulty gyro shape', faulty_gyro.shape)

fault_index = np.searchsorted(time,40)

print("Original before fault:", gyro_measurements[fault_index - 1, 2])
print("Original at fault:", gyro_measurements[fault_index, 2])
print("Faulty at fault:", faulty_gyro[fault_index, 2])

print(
    "Injected difference:",
    faulty_gyro[fault_index, 2] - gyro_measurements[fault_index, 2]
)

nominal_filter = ComplementaryFilter(dt)
faulty_filter = ComplementaryFilter(dt)

nominal_attitude = np.zeros_like(true_attitude)
faulty_attitude = np.zeros_like(true_attitude)

for i in range(len(time)):
    nominal_attitude[i]= nominal_filter.update(accel_measurements[i], gyro_measurements[i])
    faulty_attitude[i]= faulty_filter.update(accel_measurements[i], faulty_gyro[i])

print ("Nominal attitude at fault:", np.all(np.isfinite(nominal_attitude)))
print ("Faulty attitude at fault:", np.all(np.isfinite(faulty_attitude)))

nominal_error = (nominal_attitude - true_attitude +np.pi) % (2*np.pi) - np.pi
faulty_error = (faulty_attitude - true_attitude +np.pi) % (2*np.pi) - np.pi

nominal_rmse = np.rad2deg(
    np.sqrt(np.mean(nominal_error**2, axis=0))
)

faulty_rmse = np.rad2deg(
    np.sqrt(np.mean(faulty_error**2, axis=0))
)

print('Nominal vs Faulty RMSE')
for i, axis in enumerate(['roll', 'pitch', 'yaw']):
    print(f"{axis}: {nominal_rmse[i]:.4f} deg|" f"Faulty = {faulty_rmse[i]:.4f} deg|")

print('FAULT EXPERIMENT CONFIGURATION')
print('Fault: Gyro z axis step')
print('Start time: 40s')
print('Magnitude: 0.05 rad/s')

print('\n RMSE (root mean square error) degradation')
for i, axis in enumerate(['roll', 'pitch', 'yaw']):
    increase = faulty_rmse[i] - nominal_rmse[i]
    print(f"{axis}: {increase:.4f} X error increase")