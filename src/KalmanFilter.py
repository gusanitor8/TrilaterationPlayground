import numpy as np


# class KalmanFilter:
#     def __init__(self, x: np.ndarray, F: np.matrix, G: np.matrix, u: np.ndarray, w: np.ndarray):
#         self.x = x
#         self.F = F
#         self.G = G
#         self.u = u
#         self.w = w
#         self.x1 = np.ndarray([0 * len(x)])

#     def start(self):        
#         x1 = self.F @ self.x + self.G @ self.u + self.w


class KalmanFilter:
    def __init__(
        self,        
        P: np.ndarray,           # Initial estimate covariance                        
        Q: np.ndarray,           # Process noise covariance
        H: np.ndarray,           # Measurement matrix
        R: np.ndarray,           # Measurement noise covariance
        x: np.ndarray = None,    # Initial state
        G: np.ndarray = None,    # Control matrix
        u: np.ndarray = None,    # Control input
        F: np.ndarray = None     # State transition matrix
    ):
        self.x = x              # Current state estimate
        self.P = P              # Current covariance estimate
        self.F = F
        self.G = G
        self.u = u
        self.Q = Q
        self.H = H
        self.R = R
    
    def predict(self):
        """Predicts the next state and covariance."""
        self.x = self.F @ self.x + self.G @ self.u  # State prediction
        self.P = self.F @ self.P @ self.F.T + self.Q  # Covariance prediction
        print(end="")

    def update(self, z: np.ndarray):
        """Updates the state estimate with measurement z."""
        y = z - self.H @ self.x                         # Innovation / residual
        S = self.H @ self.P @ self.H.T + self.R         # Innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)        # Kalman gain

        self.x = self.x + K @ y                         # Updated state estimate
        I = np.eye(self.P.shape[0])
        self.P = (I - K @ self.H) @ self.P              # Updated covariance

    def get_x(self):
        return self.x
    
    def update_x(self, x):
        self.x = x
    
    def update_F(self, F):
        self.F = F

    def update_G(self, G):
        self.G = G

    def update_u(self, u):
        self.u = u
