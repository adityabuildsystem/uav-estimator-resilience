
import numpy as np


class AttitudeEKF:

    def __init__(
        self,
        dt,
        gravity=9.81,
        gyro_noise_std=0.03536,
        accel_direction_std=0.015,
        accel_gate=1.5,
        initial_attitude_std=0.1
    ):

        parameters = [
            dt,
            gravity,
            gyro_noise_std,
            accel_direction_std,
            accel_gate,
            initial_attitude_std
        ]

        if not np.all(np.isfinite(parameters)):
            raise ValueError("Parameters must be finite")

        if dt <= 0 or gravity <= 0:
            raise ValueError("dt and gravity must be positive")

        if min(
            gyro_noise_std,
            accel_direction_std,
            accel_gate,
            initial_attitude_std
        ) <= 0:
            raise ValueError("Noise and gate parameters must be positive")

        self.dt = dt
        self.gravity = gravity
        self.gyro_noise_std = gyro_noise_std
        self.accel_direction_std = accel_direction_std
        self.accel_gate = accel_gate

        # Quaternion: [w, x, y, z]
        self.q = np.array([1.0, 0.0, 0.0, 0.0])

        # Covariance of the 3D attitude error state
        self.P = np.eye(3) * initial_attitude_std**2

        self.initialized = False

    @staticmethod
    def normalize_quaternion(q):
        norm = np.linalg.norm(q)

        if norm < 1e-12:
            raise ValueError("Invalid zero quaternion")

        return q / norm

    @staticmethod
    def quaternion_multiply(q1, q2):
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2

        return np.array([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2
        ])

    @staticmethod
    def skew(v):
        x, y, z = v

        return np.array([
            [0, -z, y],
            [z, 0, -x],
            [-y, x, 0]
        ])

    @staticmethod
    def quaternion_from_euler(roll, pitch, yaw):
        cr = np.cos(roll / 2)
        sr = np.sin(roll / 2)

        cp = np.cos(pitch / 2)
        sp = np.sin(pitch / 2)

        cy = np.cos(yaw / 2)
        sy = np.sin(yaw / 2)

        return np.array([
            cr*cp*cy + sr*sp*sy,
            sr*cp*cy - cr*sp*sy,
            cr*sp*cy + sr*cp*sy,
            cr*cp*sy - sr*sp*cy
        ])

    @staticmethod
    def quaternion_to_euler(q):
        w, x, y, z = q

        roll = np.arctan2(
            2*(w*x + y*z),
            1 - 2*(x*x + y*y)
        )

        sin_pitch = 2*(w*y - z*x)
        pitch = np.arcsin(np.clip(sin_pitch, -1.0, 1.0))

        yaw = np.arctan2(
            2*(w*z + x*y),
            1 - 2*(y*y + z*z)
        )

        return np.array([roll, pitch, yaw])

    def rotation_matrix(self):
        w, x, y, z = self.q

        return np.array([
            [
                1 - 2*(y*y + z*z),
                2*(x*y - w*z),
                2*(x*z + w*y)
            ],
            [
                2*(x*y + w*z),
                1 - 2*(x*x + z*z),
                2*(y*z - w*x)
            ],
            [
                2*(x*z - w*y),
                2*(y*z + w*x),
                1 - 2*(x*x + y*y)
            ]
        ])

    def validate_vector(self, vector, name):
        vector = np.asarray(vector, dtype=float)

        if vector.shape != (3,):
            raise ValueError(f"{name} must have shape (3,)")

        if not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} must contain finite values")

        return vector

    def initialize(self, accel):

        magnitude = np.linalg.norm(accel)

        if abs(magnitude - self.gravity) >= self.accel_gate:
            raise ValueError(
                "Cannot initialize: accelerometer magnitude outside gravity gate"
            )

        roll = np.arctan2(accel[1], accel[2])

        pitch = np.arctan2(
            -accel[0],
            np.sqrt(accel[1]**2 + accel[2]**2)
        )

        # Gravity provides no absolute yaw.
        yaw = 0.0

        self.q = self.quaternion_from_euler(
            roll, pitch, yaw
        )

        self.q = self.normalize_quaternion(self.q)
        self.initialized = True

    def predict(self, gyro):

        # Gyroscope measurement is in rad/s.
        omega = gyro

        angle = np.linalg.norm(omega) * self.dt

        if angle > 1e-12:
            axis = omega / np.linalg.norm(omega)

            dq = np.concatenate((
                [np.cos(angle / 2)],
                axis * np.sin(angle / 2)
            ))

            self.q = self.quaternion_multiply(self.q, dq)
            self.q = self.normalize_quaternion(self.q)

        # First-order attitude error covariance propagation.
        F = np.eye(3) - self.skew(omega) * self.dt

        # Gyro noise contributes uncertainty to attitude.
        Q = (
            self.gyro_noise_std**2
            * self.dt**2
            * np.eye(3)
        )

        self.P = F @ self.P @ F.T + Q

        self.P = 0.5 * (self.P + self.P.T)

    def update_accelerometer(self, accel):

        magnitude = np.linalg.norm(accel)

        # Reject acceleration measurements that do not resemble gravity.
        if abs(magnitude - self.gravity) >= self.accel_gate:
            return

        z = accel / magnitude

        # Predicted gravity direction in body coordinates.
        h = self.rotation_matrix().T @ np.array([0.0, 0.0, 1.0])

        # Measurement innovation.
        innovation = z - h

        # Measurement Jacobian for right-multiplicative
        # small-angle attitude error.
        H = self.skew(h)

        R = self.accel_direction_std**2 * np.eye(3)

        S = H @ self.P @ H.T + R

        K = self.P @ H.T @ np.linalg.inv(S)

        delta_theta = K @ innovation

        # Convert small-angle correction into a quaternion.
        dq = np.concatenate((
            [1.0],
            0.5 * delta_theta
        ))

        dq = self.normalize_quaternion(dq)

        self.q = self.quaternion_multiply(self.q, dq)
        self.q = self.normalize_quaternion(self.q)

        # Joseph covariance update for numerical stability.
        I = np.eye(3)

        A = I - K @ H

        self.P = (
            A @ self.P @ A.T
            + K @ R @ K.T
        )

        self.P = 0.5 * (self.P + self.P.T)

    def update(self, accel, gyro):

        accel = self.validate_vector(accel, "accel")
        gyro = self.validate_vector(gyro, "gyro")

        if not self.initialized:
            self.initialize(accel)
            return self.quaternion_to_euler(self.q)

        self.predict(gyro)
        self.update_accelerometer(accel)

        return self.quaternion_to_euler(self.q).copy()
