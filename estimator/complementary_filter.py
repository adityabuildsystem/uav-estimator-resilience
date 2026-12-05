
import numpy as np


class ComplementaryFilter:
    def __init__(self, dt, tau_filter=0.5, gravity=9.81, accel_gate=1.5):
        parameters = [dt, tau_filter, gravity, accel_gate]
        if not np.all(np.isfinite(parameters)):
            raise ValueError("All parameters must be finite")
        if dt <= 0:
            raise ValueError("dt must be greater than 0")
        if tau_filter <= 0:
            raise ValueError("tau_filter must be greater than 0")
        if gravity <= 0:
            raise ValueError("gravity must be greater than 0")
        if accel_gate <= 0:
            raise ValueError("accel_gate must be greater than 0")

        self.dt = dt
        self.tau_filter = tau_filter
        self.gravity = gravity
        self.accel_gate = accel_gate
        self.alpha = tau_filter / (tau_filter + dt)

        self.attitude = np.zeros(3)
        self.initialized = False

    def validate_vector(self, vector, name):
        vector = np.asarray(vector, dtype=float)

        if vector.shape != (3,):
            raise ValueError(f"{name} must have shape (3,)")

        if not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} must contain finite values")

        return vector

    def body_rates_to_euler_rates(self, gyro):
        phi, theta, psi = self.attitude
        p, q, r = gyro

        if abs(np.cos(theta)) < 1e-6:
            raise ValueError("Pitch too close to +/- 90 degrees")

        phi_dot = (p + np.sin(phi) * np.tan(theta) * q + np.cos(phi) * np.tan(theta) * r)
        theta_dot = (np.cos(phi) * q - np.sin(phi) * r)
        psi_dot = (np.sin(phi) / np.cos(theta) * q + np.cos(phi) / np.cos(theta) * r)

        return np.array([phi_dot, theta_dot, psi_dot])

    def wrap_angle(self, angle):
        return (angle + np.pi) % (2 * np.pi) - np.pi

    def accelerometer_angles(self, accel):
        phi_accel = np.arctan2(accel[1], accel[2])
        theta_accel = np.arctan2(-accel[0], np.sqrt(accel[1]**2 + accel[2]**2))

        return phi_accel, theta_accel

    def update(self, accel, gyro):
        accel = self.validate_vector(accel, "accel")
        gyro = self.validate_vector(gyro, "gyro")

        if not self.initialized:
            accel_magnitude = np.linalg.norm(accel)
            if abs(accel_magnitude - self.gravity) >= self.accel_gate:
                raise ValueError("Cannot initialize: accelerometer magnitude is outside the gravity gate.")
            phi_accel, theta_accel = self.accelerometer_angles(accel)
            self.attitude = np.array([phi_accel, theta_accel, 0.0])
            self.initialized = True
            return self.attitude.copy()

        euler_rates = self.body_rates_to_euler_rates(gyro)
        gyro_attitude = self.attitude + euler_rates * self.dt

        accel_magnitude = np.linalg.norm(accel)
        if abs(accel_magnitude - self.gravity) < self.accel_gate:

            phi_accel, theta_accel = self.accelerometer_angles(accel)

            roll_error = self.wrap_angle(phi_accel - gyro_attitude[0])
            pitch_error = self.wrap_angle(theta_accel - gyro_attitude[1])

            gyro_attitude[0] += (1 - self.alpha) * roll_error
            gyro_attitude[1] += (1 - self.alpha) * pitch_error

        self.attitude = gyro_attitude

        return self.attitude.copy()