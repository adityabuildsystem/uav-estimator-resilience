# UAV Estimator Resilience Test Harness

A Python-based engineering verification tool for evaluating UAV attitude-estimator performance under simulated IMU noise and sensor faults.

The project generates repeatable IMU data, estimates attitude using complementary and quaternion-based EKF approaches, injects sensor faults, and evaluates estimation performance against simulated ground truth.

> **Status:** Engineering prototype. Not certified for flight or safety-critical use.

## Features

- Synthetic UAV attitude trajectory generation.
- Three-axis gyroscope and accelerometer simulation.
- White measurement noise and Gauss-Markov bias models.
- Complementary-filter attitude estimation.
- Quaternion-based attitude EKF.
- Sensor fault injection, including gyro bias steps and accelerometer dropout.
- Estimator accuracy comparisons against simulated ground truth.
- Automated test suite using pytest.

## Estimator comparison

The following results were obtained using the current 120-second simulated trajectory.

| Axis | Complementary filter RMSE | EKF RMSE |
|---|---:|---:|
| Roll | 0.1296° | 0.1271° |
| Pitch | 0.1320° | 0.1325° |
| Yaw | 3.2269° | 3.4257° |

The two estimators produce comparable roll and pitch accuracy. Neither provides absolute yaw correction because the simulation does not include a magnetometer or another absolute heading reference.

See `reports/estimator_comparison.png`.

Additional experiments:
- `reports/complementary_filter_estimation.png`
- `reports/accel_dropout_experiment.png`

## Validation

The project includes automated tests for simulation components, sensor models, estimators, and fault injection.

Current test result:

`77 passed`

The estimator comparison uses simulated ground truth. The results demonstrate behavior under the configured simulation assumptions; they do not establish real-world sensor fidelity or flight performance.

## Project structure

```text
sim/          Trajectory and IMU simulation
estimator/    Complementary filter and attitude EKF
faults/       Sensor fault injection
scripts/      Experiments and diagnostic scripts
tests/        Automated pytest suite
reports/      Generated experiment plots
config.yaml   Simulation and estimator configuration
```

## Running the project

Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run the tests:

```powershell
pytest -q
```

Run the estimator comparison:

```powershell
python -m scripts.compare_estimators
```

## Limitations

- The trajectory is a simplified attitude simulation, not a full six-degree-of-freedom aircraft dynamics model.
- IMU noise parameters are illustrative assumptions, not measured sensor characteristics.
- Simulated fault models approximate selected sensor failure behaviors.
- The attitude EKF does not estimate gyro bias.
- Absolute yaw is unobservable from accelerometer gravity measurements alone.
- No real flight-log validation or hardware-in-the-loop testing is claimed.
- This project is an engineering analysis and verification prototype, not a certified safety-critical product.

## Future extensions

- Statistical innovation-based fault detection.
- Detection-delay and false-alarm metrics.
- Additional fault models.
- Real IMU log replay.
- HTML resilience report generation.
- PX4 SITL integration.
- C++ estimator implementation.

## License

MIT License.