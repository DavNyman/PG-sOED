import numpy as np
from .utils import *

# Based on the sOED framework developed by Shen and Huan.
# Original source: https://github.com/wgshen/sOED
#
# Modified by David Nyman (2026) as part of a master's
# thesis at Åbo Akademi University.
#
# See LICENSE for licensing information.

class SOED(object):
    """Base class for sequential optimal experimental design with independent Gaussian priors.

    Prior entries are ("normal" or "gaussian", mean, standard deviation).
    Beliefs are updated analytically using the linear or quadratic model.
    Original framework reference: https://arxiv.org/abs/1604.08320.
    """

    def __init__(self, model_fun,
                 n_stage, n_param, n_design, n_obs,
                 prior_info, design_bounds, noise_info,
                 reward_fun=None, phys_state_info=None,
                 post_rvs_method="MCMC", random_state=None):
        NoneType = type(None)
        assert isinstance(random_state, (int, NoneType)), (
            "random_state should be an integer or None.")
        np.random.seed(random_state)

        assert callable(model_fun), (
            "model_fun should be a function.")
        self.m_f = model_fun
        self.model_fun = self.m_f

        self.prior_info = prior_info

        self.prior_mu = np.array([x[1] for x in self.prior_info])

        std0 = np.array([x[2] for x in self.prior_info])

        self.prior_Sigma = np.diag(std0 ** 2)

        self.prior_Sigma_norm = np.linalg.norm(
            self.prior_Sigma,
            2
        )

        self.init_xb = self.get_xb([], [])  # initializes belief from prior

        assert isinstance(n_stage, int) and n_stage > 0, (
            "n_stage should be an integer greater than 0.")
        self.n_stage = n_stage
        assert isinstance(n_param, int) and n_param > 0, (
            "n_param should be an integer greater than 0, ")
        self.n_param = n_param
        assert isinstance(n_design, int) and n_design > 0, (
            "n_design should be an integer greater than 0.")
        self.n_design = n_design
        assert isinstance(n_obs, int) and n_obs > 0, (
            "n_obs should be an integer greater than 0.")
        self.n_obs = n_obs

        assert isinstance(prior_info, (list, tuple, np.ndarray)), (
            "prior_info should be a list, tuple or numpy.ndarray of size "
            "(n_param, 3).")
        assert len(prior_info) == n_param, (
            "Length of prior_info should equal n_param.")
        for i, (prior_type, prior_loc, prior_scale) in enumerate(prior_info):
            assert prior_type in ("normal", "gaussian"), "Gaussian prior required."
            assert isinstance(prior_loc, (int, float))
            assert isinstance(prior_scale, (int, float)) and prior_scale > 0

        normal_locs = np.array([x[1] for x in prior_info])
        normal_scales = np.array([x[2] for x in prior_info])
        self.prior_rvs = lambda n: np.random.normal(
            normal_locs, normal_scales, (n, n_param))

        assert isinstance(design_bounds, (list, tuple, np.ndarray)), (
            "design_bounds should be a list, tuple or numpy.ndarray of "
            "size (n_design, 2).")
        assert len(design_bounds) == n_design, (
            "Length of design_bounds should equal n_design.")
        for i in range(n_design):
            assert len(design_bounds[i]) == 2, (
                "Each entry of prior_info is of size 2, including "
                "lower bound and upper bound.")
            l_b, u_b = design_bounds[i]
            assert isinstance(l_b, (int, float)), (
                "{}-th lower bound should be a number.".format(i))
            assert isinstance(u_b, (int, float)), (
                "{}-th upper_bound should be a number.".format(i))
        # size (n_design, 2)
        self.design_bounds = np.array(design_bounds)

        assert isinstance(noise_info, (list, tuple, np.ndarray)), (
            "noise_info should be a list, tuple or numpy.ndarray of "
            "size (n_obs, 3).")
        assert len(noise_info) == n_obs, (
            "Length of noise_info should equal n_obs.")
        for i in range(n_obs):
            assert len(noise_info[i]) == 3, (
                "Each entry of noise_info is of size 3, including "
                "noise_loc, noise_base_scale and noise_ratio_scale.")
            noise_loc, noise_b_s, noise_r_s = noise_info[i]
            assert isinstance(noise_loc, (int, float)), (
                "{}-th noise_loc should be a number.".format(i))
            assert isinstance(noise_b_s, (int, float)), (
                "{}-th noise_base_scale should be a number.".format(i))
            assert isinstance(noise_r_s, (int, float)), (
                "{}-th noise_ratio_scale should be a number.".format(i))
            assert noise_b_s ** 2 + noise_r_s ** 2 > 0, (
                "Either {}-th noise_base_scale or noise_ratio_scale "
                "should be greater than 0.".format(i))
        # size (n_obs, 3)
        self.noise_info = np.array(noise_info)
        self.noise_loc = self.noise_info[:, 0]
        self.noise_b_s = self.noise_info[:, 1]
        self.noise_r_s = self.noise_info[:, 2]

        # Non-KL-divergence based reward function
        if reward_fun is None:
            self.nkld_rw_f = lambda *args, **kws: 0
        else:
            assert callable(reward_fun), (
                "reward_fun should be a function.")
            self.nkld_rw_f = reward_fun

        if phys_state_info is None:
            self.n_xp = 0
            self.init_xp = ()
            self.xp_f = lambda *args, **kws: np.array([])
        else:
            assert (isinstance(phys_state_info, (list, tuple, np.ndarray))
                    and len(phys_state_info) == 3), (
                "phys_state_info should be a list, tuple or numpy.ndarray of "
                "length 3, including n_phys_state, init_phys_state and "
                "phys_state_fun.")
            n_xp, init_xp, xp_f = phys_state_info
            assert isinstance(n_xp, int) and n_xp >= 0, (
                "n_phys_state should be a non-negative interger.")
            self.n_xp = n_xp
            assert (isinstance(init_xp, (list, tuple, np.ndarray))
                    and len(init_xp) == n_xp), (
                "init_phys_state should be a list, tuple or numpy.ndarray "
                "of size n_phys_state.")
            self.init_xp = tuple(init_xp)
            assert callable(xp_f), (
                "phys_state_fun should be a function.")
            self.xp_f = xp_f
        self.n_phys_state = self.n_xp
        self.init_phys_state = self.init_xp
        self.phys_state_fun = self.xp_f

        # Retain the legacy keyword for compatibility with existing examples.
        self.init_xb = self.get_xb(d_hist=[], y_hist=[])

    def get_xb(self, d_hist, y_hist):
        """
        Construct terminal belief using exact
        Bayesian updates
        """
        # initialize prior
        mu = np.array([x[1] for x in self.prior_info])  # extract prior means
        std0 = np.array([x[2] for x in self.prior_info])  # extract prior standard deviation
        Sigma = np.diag(std0 ** 2)

        mu_hist = [mu.copy()]
        Sigma_hist = [Sigma.copy()]

        # sequential update
        for k in range(len(d_hist)):
            mu, Sigma = (update_quadratic_belief if self.n_param == 10 else update_linear_belief)(mu, Sigma, d_hist[k], y_hist[k])
            mu_hist.append(mu.copy())
            Sigma_hist.append(Sigma.copy())

        return CVGaussianBelief(mu, Sigma, mu_hist, Sigma_hist)

    def terminal_information_reward(self, d_hist, y_hist):
        """
        Compute only the terminal KL reward without
        constructing CVGaussianBelief or storing histories.
        """

        mu = self.prior_mu.copy()
        Sigma = self.prior_Sigma.copy()

        for k in range(len(d_hist)):
            mu, Sigma = (update_quadratic_belief if self.n_param == 10 else update_linear_belief)(
                mu,
                Sigma,
                d_hist[k],
                y_hist[k]
            )

        return 0.5 * np.log(
            self.prior_Sigma_norm /
            np.linalg.norm(Sigma, 2)
        )

    def get_reward(self, stage=0, xb=None, xp=None, d=None, y=None):
        """
        A function to compute the reward at given "stage", with belief state
        "xb", physical state "xp", design 'd' and observation 'y'.

        Parameters
        ----------
        stage : int, optional(default=0)
            The stage index. 0 <= stage <= n_stage.
        xb : CVGaussianBelief,
             optional(default=None)
            The belief state at stage "stage".
        xp : numpy.ndarray of size (n_phys_state), optional(default=None)
            The physical state at stage "stage".
        d : numpy.ndarray of size (n_design), optional(default=None)
            The design variable at stage "stage".
        y : numpy.ndarray of size (n_obs), optional(default=None)
            The observation at stage "stage".

        Returns
        -------
        A float value which is the reward.
        """
        assert stage >= 0 and stage <= self.n_stage
        nkld_reward = self.nkld_rw_f(stage, xb, xp, d, y)
        return nkld_reward

