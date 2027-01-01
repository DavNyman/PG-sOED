import numpy as np
import torch
import torch.nn as nn

# Based on the sOED framework developed by Shen and Huan.
# Original source: https://github.com/wgshen/sOED
#
# Modified by David Nyman (2026) as part of a master's
# thesis at Åbo Akademi University.
#
# See LICENSE for licensing information.

# Construct neural network
class Net(nn.Module):
    def __init__(self, dimns, activate, bounds):
        super().__init__()
        layers = []
        for i in range(len(dimns) - 1):
            layers.append(nn.Linear(dimns[i], dimns[i + 1]))
            if i < len(dimns) - 2:
                layers.append(activate)
        self.net = nn.Sequential(*layers)
        self.bounds = torch.from_numpy(bounds)
        self.has_inf = torch.isinf(self.bounds).sum()

    def forward(self, x):
        x = self.net(x)
        if self.has_inf:
            x = torch.maximum(x, self.bounds[:, 0])
            x = torch.minimum(x, self.bounds[:, 1])
        else:
            x = (torch.sigmoid(x) * (self.bounds[:, 1] - 
                                     self.bounds[:, 0]) + self.bounds[:, 0])
        return x

class CVGaussianBelief:
    def __init__(self, mu, Sigma, mu_hist=None, Sigma_hist=None):
        """
        mu : (n_param,)
        R  : (n_param, n_param)   precision matrix
        """
        self.mu = mu
        self.Sigma = Sigma
        self.mu_hist = mu_hist
        self.Sigma_hist = Sigma_hist
    @property
    def R(self):
        """convert precision matrix"""

        return np.linalg.inv(self.Sigma)


# Bayesian update as formulated in Equation (1.4)
# For examples 1 and 2

def update_linear_belief_precision(mu_k, Sigma_k, d, y):
    d = np.atleast_1d(d)
    m = np.array([1, d[0], d[1]]).reshape(1, -1)

    R_k = np.linalg.inv(Sigma_k)

    Sigma_next = np.linalg.inv(R_k + m.T @ m)

    rhs = R_k @ mu_k + m.T.flatten() * np.asarray(y).item()

    mu_next = Sigma_next @ rhs

    return mu_next, Sigma_next

# Equivalent Bayesian update using less compute
# For examples 1 and 2
def update_linear_belief(mu_k, Sigma_k, d, y):

    d = np.asarray(d)

    m = np.array([1.0, d[0], d[1]])

    # v = Sigma m^T
    v = Sigma_k @ m                   # shape (3,)

    # scalar: 1 + m Sigma m^T
    denom = 1.0 + m @ v

    # Kalman gain
    K = v / denom                     # shape (3,)

    # prediction error
    innovation = np.asarray(y).item() - m @ mu_k
    # posterior mean
    mu_next = mu_k + K * innovation

    # posterior covariance
    Sigma_next = Sigma_k - np.outer(v, v) / denom

    return mu_next, Sigma_next

# Bayesian update for example 3
def update_quadratic_belief(mu_k, Sigma_k, d, y):

    d = np.asarray(d)

    m = np.array([
        1.0,
        d[0],
        d[1],
        d[2],
        d[0]**2,
        d[1]**2,
        d[2]**2,
        d[0]*d[1],
        d[0]*d[2],
        d[1]*d[2]
    ])

    # v = Sigma m^T
    v = Sigma_k @ m                   # shape (3,)

    # scalar: 1 + m Sigma m^T
    denom = 1.0 + m @ v

    # Kalman gain
    K = v / denom                     # shape (3,)

    # prediction error
    innovation = np.asarray(y).item() - m @ mu_k

    # posterior mean
    mu_next = mu_k + K * innovation

    # posterior covariance
    Sigma_next = Sigma_k - np.outer(v, v) / denom

    return mu_next, Sigma_next




