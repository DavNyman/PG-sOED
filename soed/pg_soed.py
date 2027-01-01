import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from .soed import SOED
from .utils import *

# Based on the sOED framework developed by Shen and Huan.
# Original source: https://github.com/wgshen/sOED
#
# Modified by David Nyman (2026) as part of a master's
# thesis at Åbo Akademi University.
#
# See LICENSE for licensing information.

class PGsOED(SOED):
    """Policy gradient solver with Monte Carlo critic targets and Gaussian beliefs.

    See SOED for model, prior, noise and physical-state inputs.
    Actor and critic dimensions specify their hidden layers.
    """
    def __init__(self, model_fun, 
                 n_stage, n_param, n_design, n_obs, 
                 prior_info, design_bounds, noise_info, 
                 reward_fun=None, phys_state_info=None,
                 post_rvs_method="MCMC", random_state=None,
                 actor_dimns=None, critic_dimns=None,
                 double_precision=False):

        self.prior_info = prior_info
        super().__init__(model_fun, n_stage, n_param, n_design, n_obs, 
                         prior_info, design_bounds, noise_info, 
                         reward_fun, phys_state_info,
                         post_rvs_method, random_state)
        self.learning_history = []
        if random_state is None:
            random_state = np.random.randint(1e6)
        torch.manual_seed(random_state)

        assert isinstance(double_precision, bool), (
            "double_precision should either be True or False.")
        if double_precision:
            self.dtype = torch.float64
        else:
            self.dtype = torch.float32

        # Initialize the actor (policy) network and critic network.
        self.actor_input_dimn = (self.n_stage + 
                                 (self.n_stage - 1) * (self.n_obs + 
                                                       self.n_design))
        self.critic_input_dimn = self.actor_input_dimn + self.n_design
        self.actor_dimns = actor_dimns
        self.critic_dimns = critic_dimns
        self.initialize()


        self.init_xb = self.get_xb([], [])

    def initialize(self):
        self.initialize_actor(self.actor_dimns)
        self.initialize_critic(self.critic_dimns)
        self.design_noise_scale = None

    def initialize_actor(self, actor_dimns=None):
        """
        Initialize the actor (policy) network.

        Parameters
        ----------
        actor_dimns : list, tuple or numpy.ndarray, optional(default=None)
            The dimensions of hidden layers of actor (policy) network.
        """
        NoneType = type(None)
        assert isinstance(actor_dimns, (list, tuple, np.ndarray, NoneType)), (
               "actor_dimns should be a list, tuple or numpy.ndarray of "
               "integers.")
        output_dimn = self.n_design
        if actor_dimns is None:
            actor_dimns = (self.actor_input_dimn * 10, 
                           self.actor_input_dimn * 10)
        self.actor_dimns = np.copy(actor_dimns)
        actor_dimns = np.append(np.append(self.actor_input_dimn, 
                                          actor_dimns), 
                                output_dimn)
        self.actor_net = Net(actor_dimns, 
                             nn.ReLU(), 
                             self.design_bounds).to(self.dtype)
        self.update = 0
        self.actor_optimizer = None
        self.actor_lr_scheduler = None

    def initialize_critic(self, critic_dimns=None):
        """
        Initialize the critic (actor-value function).

        Parameters
        ----------
        critic_dimns : list, tuple or numpy.ndarray, optional(default=None)
            The dimensions of hidden layers of critic (actor value function) 
            network.
        """
        NoneType = type(None)
        assert isinstance(critic_dimns, (list, tuple, np.ndarray, NoneType)), (
               "critic_dimns should be a list, tuple or numpy.ndarray of ",
               "integers.")
        output_dimn = 1
        if critic_dimns is None:
            critic_dimns = (self.critic_input_dimn * 10, 
                            self.critic_input_dimn * 10)
        self.critic_dimns = np.copy(critic_dimns)
        critic_dimns = np.append(np.append(self.critic_input_dimn, 
                                           critic_dimns), 
                                 output_dimn)
        self.critic_net = Net(critic_dimns, 
                              nn.ReLU(), 
                              np.array([[-np.inf, np.inf]])).to(self.dtype)
        self.update = 0
        self.critic_optimizer = None  
        self.critic_lr_scheduler = None   





    def form_actor_input(self, stage, ds_hist, ys_hist):
        """
        A function to form the inputs of actor network.

        Parameters
        ----------
        stage : int
            The stage index. 0 <= stage <= n_stage - 1.
        ds_hist : numpy.ndarray of size (n_traj or 1, stage, n_design)
            n_traj sequences of designs before stage "stage".
        ys_hist : numpy.ndarray of size (n_traj or 1, stage, n_obs)
            n_traj sequences of observations before stage "stage". 

        Returns
        -------
        A torch.Tensor of size (n_traj, dimn_actor_input).
        """
        n_traj = max(len(ds_hist), len(ys_hist))
        # Inputs.
        X = np.zeros((n_traj, self.actor_input_dimn))
        # Index of experiments.
        X[:, stage] = 1
        # Historical designs.
        begin = self.n_stage
        end = begin + np.prod(ds_hist.shape[1:])
        X[:, begin:end] = ds_hist.reshape(len(ds_hist), end - begin)
        # Historical observations.
        begin = self.n_stage + (self.n_stage - 1) * self.n_design
        end = begin + np.prod(ys_hist.shape[1:])

        y_scale = 1
        X[:, begin:end] = (
                ys_hist.reshape(len(ys_hist), end - begin) * y_scale
        )
        X = torch.from_numpy(X).to(self.dtype)
        return X

    def form_critic_input(self, stage, ds_hist, ys_hist, ds):
        """
        A function to form the inputs of critic network.

        Parameters
        ----------
        stage : int
            The stage index. 0 <= stage <= n_stage - 1.
        ds_hist : numpy.ndarray of size (n_traj or 1, stage, n_design)
            n_traj sequences of designs before stage "stage".
        ys_hist : numpy.ndarray of size (n_traj or 1, stage, n_obs)
            n_traj sequences of observations before stage "stage". 
        ds : numpy.ndarray of size(n_traj or 1, n_design)
            Designs on which we want to get the Q value.

        Returns
        -------
        A torch.Tensor of size (n_traj, critic_input_dimn).
        """
        n_traj = max(len(ds_hist), len(ys_hist))
        X = torch.zeros(n_traj, self.critic_input_dimn).to(self.dtype)
        X[:, :self.actor_input_dimn] = self.form_actor_input(stage, 
                                                             ds_hist, 
                                                             ys_hist)
        X[:, -self.n_design:] = torch.from_numpy(ds).to(self.dtype)
        return X

    def get_designs(self, stage=0, ds_hist=None, ys_hist=None):
        """
        A function to get designs by running the policy network.

        Parameters
        ----------
        stage : int, optional(default=0)
            The stage index. 0 <= stage <= n_stage - 1.
        ds_hist : numpy.ndarray of size (n_traj or 1, stage, n_design),
                  optional(default=None)
            n_traj sequences of designs before stage "stage".
        ys_hist : numpy.ndarray of size (n_traj or 1, stage, n_obs),
                  optional(default=None)
            n_traj sequences of observations before stage "stage". 

        Returns
        -------
        A numpy.ndarry of size (n_traj, n_design) which are designs.
        """
        if ds_hist is None:
            ds_hist = np.empty((1, 0, self.n_design))
        if ys_hist is None:
            ys_hist = np.empty((1, 0, self.n_obs))
        assert ds_hist.shape[1] == stage and ys_hist.shape[1] == stage
        X = self.form_actor_input(stage, ds_hist, ys_hist)
        designs = self.actor_net(X).detach().double().numpy()
        return designs



    def train_policy(self, n_update=100, n_traj=1000,
                     actor_optimizer=None, actor_lr_scheduler=None,
                     n_critic_update=30, critic_optimizer=None,
                     critic_lr_scheduler=None, design_noise_scale=None,
                     design_noise_decay=0.99):
        """Train the policy using Monte Carlo critic targets and
        deterministic policy gradient actor updates.
        """

        # Actor optimizer and learning rate scheduler
        if actor_optimizer is None:
            if self.actor_optimizer is None:
                self.actor_optimizer = optim.SGD(
                    self.actor_net.parameters(), lr=0.1)
        else:
            self.actor_optimizer = actor_optimizer

        if actor_lr_scheduler is None:
            if self.actor_lr_scheduler is None:
                self.actor_lr_scheduler = optim.lr_scheduler.ExponentialLR(
                    self.actor_optimizer, gamma=0.98)
        else:
            self.actor_lr_scheduler = actor_lr_scheduler

        # Critic optimizer and learning rate scheduler
        if critic_optimizer is None:
            if self.critic_optimizer is None:
                self.critic_optimizer = optim.Adam(
                    self.critic_net.parameters(), lr=0.01)
        else:
            self.critic_optimizer = critic_optimizer

        if critic_lr_scheduler is None:
            if self.critic_lr_scheduler is None:
                self.critic_lr_scheduler = optim.lr_scheduler.ExponentialLR(
                    self.critic_optimizer, gamma=0.98)
        else:
            self.critic_lr_scheduler = critic_lr_scheduler

        # Exploration noise
        if design_noise_scale is None:
            if self.design_noise_scale is None:
                self.design_noise_scale = (
                                                  self.design_bounds[:, 1] - self.design_bounds[:, 0]
                                          ) / 20
                self.design_noise_scale[self.design_noise_scale == np.inf] = 5
        elif isinstance(design_noise_scale, (list, tuple)):
            self.design_noise_scale = np.array(design_noise_scale)
        else:
            self.design_noise_scale = design_noise_scale

        assert 0 < design_noise_decay <= 1

        # Policy updates
        for l in range(n_update):
            print("Update Level", self.update)

            if not hasattr(self, "learning_history"):
                self.learning_history = []

            # Generate training trajectories
            self.simulate_training_trajectories(
                n_traj,
                self.design_noise_scale,
                vectorized_reward_fun=getattr(self, "vectorized_reward_fun", None),
                store_belief_state=False,
                fast_terminal_reward=False
            )

            # Store learning history
            self.learning_history.append({
                "update": self.update,
                "mean_seq": self.dcs_hist.mean(axis=0).copy(),
                "dcs_hist": self.dcs_hist.copy(),
                "mean_reward": self.averaged_reward
            })

            # Store final training trajectories
            if l == n_update - 1:
                self.train_ds_hist = self.ds_hist.copy()
                self.train_dcs_hist = self.dcs_hist.copy()
                self.train_ys_hist = self.ys_hist.copy()
                self.train_rewards_hist = self.rewards_hist.copy()

            # Allocate network inputs and critic targets
            X_critic = torch.zeros(
                self.n_stage * n_traj, self.critic_input_dimn
            ).to(self.dtype)

            X_actor = torch.zeros(
                self.n_stage * n_traj, self.actor_input_dimn
            ).to(self.dtype)

            g_critic = torch.zeros(
                self.n_stage * n_traj, 1
            ).to(self.dtype)

            # Construct training data for each experiment stage
            for k in range(self.n_stage):
                begin = k * n_traj
                end = (k + 1) * n_traj

                # Critic input: state and experimental design
                X_critic[begin:end] = self.form_critic_input(
                    k,
                    self.ds_hist[:, :k],
                    self.ys_hist[:, :k],
                    self.ds_hist[:, k]
                )

                # Actor input: state
                X_actor[begin:end] = self.form_actor_input(
                    k,
                    self.ds_hist[:, :k],
                    self.ys_hist[:, :k]
                )

                # Monte Carlo target: sum of all remaining rewards
                g_critic[begin:end, 0] = torch.from_numpy(
                    self.rewards_hist[:, k:].sum(-1)
                ).to(self.dtype)

            # Train critic using mean squared error
            for _ in range(n_critic_update):
                y_critic = self.critic_net(X_critic)
                loss = torch.mean((g_critic - y_critic) ** 2)

                self.critic_optimizer.zero_grad()
                loss.backward()
                self.critic_optimizer.step()

            self.critic_lr_scheduler.step()

            # Compute the gradient of the critic with respect to the design
            X_critic_back = X_critic
            X_critic_back.requires_grad = True
            X_critic_back.grad = None

            output = self.critic_net(X_critic_back).sum()
            output.backward()

            critic_grad = X_critic_back.grad[:, -self.n_design:]

            # Actor surrogate loss
            output = -(self.actor_net(X_actor) * critic_grad).sum(-1).mean()

            # Update actor
            self.actor_optimizer.zero_grad()
            output.backward()
            self.actor_optimizer.step()
            self.actor_lr_scheduler.step()

            # Update counter and decay exploration noise
            self.update += 1
            self.design_noise_scale *= design_noise_decay

    def assess_policy(self, n_traj=10000, design_noise_scale=None,
              return_all=False, store_belief_state=True):
        """
        A function to assess the performance of current policy.

        Parameters
        ----------
        n_traj : int, optional(default=10000)
            Number of trajectories to sample during the assessment.
        design_noise_scale : int, list, tuple or numpy.ndarray of size 
                             (n_design), optional(default=None)
            The scale of additive exploration Gaussian noise on each dimension 
            of design variable. When it is None, design_noise_scale will be
            set to 0.
        return_all : bool, optional(default=False)
            Return all information or not.
            If False, only return the averaged total reward.
            If True, return a tuple of all information generated during the 
            assessment, including
            * averaged_reward (averaged total reward), float
            * thetas (parameters), numpy.ndarray of size (n_traj, n_param).
            * dcs_hist (clean designs), numpy.ndarray of size (n_traj,
                                                               n_stage,
                                                               n_design)
            * ds_hist (noisy designs), numpy.ndarray of size (n_traj, 
                                                              n_stage, 
                                                              n_design).
            * ys_hist (observations), numpy.ndarray of size (n_traj,
                                                             n_stage,
                                                             n_obs) .
            * xbs (terminal belief states), could either be None or
                list of Gaussian belief objects,
                controlled by store_belief_state.
            * xps_hist (physical states), numpy.ndarray of size (n_traj,
                                                                 n_stage + 1,
                                                                 n_phys_state).
            * rewards_hist (rewards), numpy.ndarray of size (n_traj,
                                                             n_stage + 1).
        store_belief_state : bool, optional(default=False)
            Whether store the belief states.

        Returns
        -------
        A float which is the averaged total reward.
        (optionally) other assessment results.
        """

        # Ensure design_noise_scale is of length n_design
        if design_noise_scale is None:
            design_noise_scale = np.zeros(self.n_design)
        elif isinstance(design_noise_scale, (int, float)):
            design_noise_scale = np.ones(self.n_design) * design_noise_scale
        elif isinstance(design_noise_scale, (list, tuple, np.ndarray)):
            assert (isinstance(design_noise_scale, (list, tuple, np.ndarray))
                    and len(design_noise_scale) == self.n_design)

        # Sample n_traj amount of thetas from prior distribution
        thetas = self.prior_rvs(n_traj)
        self.thetas = thetas.copy()

        # Allocate space for clean (dcs), noisy (ds) designs and observations (ys)
        dcs_hist = np.zeros((n_traj, self.n_stage, self.n_design))
        ds_hist = np.zeros((n_traj, self.n_stage, self.n_design))
        ys_hist = np.zeros((n_traj, self.n_stage, self.n_obs))
        Gs_hist = np.zeros(
            (n_traj, self.n_stage, self.n_obs)
        )

        # Allocate a list for storing terminal belief states
        if store_belief_state:
            # Store CVGaussianBelief objects per trajectory
            xbs = [None] * n_traj
        else:
            xbs = None


        # Store n_stage + 1 physical states, from state 0 to state n_stage
        xps_hist = np.zeros((n_traj, self.n_stage + 1, self.n_xp))

        # Set initial physical state for each trajectory
        xps_hist[:, 0] = self.init_xp

        # Store rewards from every stage
        rewards_hist = np.zeros((n_traj, self.n_stage + 1))

        # Creates 30 evenly spaced trajectory indices to track progress
        progress_points = np.rint(np.linspace(0, n_traj - 1, 30))

        # Loop over experiment stages and terminal stage
        for k in range(self.n_stage + 1):
            if k < self.n_stage:

                # Get clean designs using stage, past designs and observations
                dcs = self.get_designs(stage=k,
                                       ds_hist=ds_hist[:, :k],
                                       ys_hist=ys_hist[:, :k])

                # Store clean designs
                dcs_hist[:, k, :] = dcs

                # Add design noise (Gaussian) for exploration.
                ds = np.random.normal(loc=dcs,
                                      scale=design_noise_scale)

                # Ensure designs stay within design_bounds
                ds = np.maximum(ds, self.design_bounds[:, 0])
                ds = np.minimum(ds, self.design_bounds[:, 1])

                # Store noisy designs
                ds_hist[:, k, :] = ds

                # Run the forward model to get observations. G = (stage, theta, design, physical state)
                Gs = self.m_f(k, 
                              thetas,
                              ds,
                              xps_hist[:, k, :])

                Gs_hist[:, k, :] = Gs

                # Add noise to observations based on noise_info and signal magnitude (np.abs(Gs))
                ys = np.random.normal(Gs + self.noise_loc,
                                      self.noise_b_s 
                                      + self.noise_r_s * np.abs(Gs))

                # Store noisy observations
                ys_hist[:, k, :] = ys


                # Get rewards.
                # Loop over each trajectory to calculate each reward
                for i in range(n_traj):
                    rewards_hist[i, k] = self.get_reward(k, 
                                                         None, 
                                                         xps_hist[i, k],
                                                         ds[i],
                                                         ys[i])

                # Update physical state. Next_state = f(Current_state, design, observation)
                xps = self.xp_f(xps_hist[:, k],
                                k,
                                ds, ys)

                # Store physical states
                xps_hist[:, k + 1] = xps

            # Calculate terminal reward
            else:
                for i in range(n_traj):
                    # Update belief state
                    xb = self.get_xb(d_hist=ds_hist[i],
                                     y_hist=ys_hist[i])
                    if store_belief_state:
                        xbs[i] = xb
                    # Get reward.
                    rewards_hist[i, k] = self.get_reward(k, 
                                                         xb, 
                                                         xps_hist[i, k],
                                                         None,
                                                         None)
                    print('*' * (progress_points == i).sum(), end='')

        # Calculates average reward of all trajectories
        averaged_reward = rewards_hist.sum(-1).mean()
        print("\nAveraged total reward:  {:.4}".format(averaged_reward))

        #Stores all results so they can easily be returned
        self.averaged_reward = averaged_reward
        self.thetas = thetas
        self.dcs_hist = dcs_hist
        self.ds_hist = ds_hist
        self.ys_hist = ys_hist
        self.Gs_hist = Gs_hist.copy()
        if store_belief_state:
            self.xbs = xbs
        else:
            self.xbs = None
        self.xps_hist = xps_hist
        self.rewards_hist = rewards_hist

        # Either return all results or just return average reward
        if return_all:
            return (averaged_reward, thetas, 
                    dcs_hist, ds_hist, ys_hist, 
                    xbs, xps_hist, 
                    rewards_hist)
        else:
            return averaged_reward

    def simulate_training_trajectories(self, n_traj=10000, design_noise_scale=None,
              return_all=False, store_belief_state=True, vectorized_reward_fun=None, fast_terminal_reward=False):
        """
        A function to assess_policy the performance of current policy.

        Parameters
        ----------
        n_traj : int, optional(default=10000)
            Number of trajectories to sample during the assessment.
        design_noise_scale : int, list, tuple or numpy.ndarray of size
                             (n_design), optional(default=None)
            The scale of additive exploration Gaussian noise on each dimension
            of design variable. When it is None, design_noise_scale will be
            set to 0.
        return_all : bool, optional(default=False)
            Return all information or not.
            If False, only return the averaged total reward.
            If True, return a tuple of all information generated during the
            assessment, including
            * averaged_reward (averaged total reward), float
            * thetas (parameters), numpy.ndarray of size (n_traj, n_param).
            * dcs_hist (clean designs), numpy.ndarray of size (n_traj,
                                                               n_stage,
                                                               n_design)
            * ds_hist (noisy designs), numpy.ndarray of size (n_traj,
                                                              n_stage,
                                                              n_design).
            * ys_hist (observations), numpy.ndarray of size (n_traj,
                                                             n_stage,
                                                             n_obs) .
            * xbs (terminal belief states), could either be None or
                list of Gaussian belief objects,
                controlled by store_belief_state.
            * xps_hist (physical states), numpy.ndarray of size (n_traj,
                                                                 n_stage + 1,
                                                                 n_phys_state).
            * rewards_hist (rewards), numpy.ndarray of size (n_traj,
                                                             n_stage + 1).
        store_belief_state : bool, optional(default=False)
            Whether store the belief states.

        Returns
        -------
        A float which is the averaged total reward.
        (optionally) other assessment results.
        """

        # Ensure design_noise_scale is of length n_design
        if design_noise_scale is None:
            design_noise_scale = np.zeros(self.n_design)
        elif isinstance(design_noise_scale, (int, float)):
            design_noise_scale = np.ones(self.n_design) * design_noise_scale
        elif isinstance(design_noise_scale, (list, tuple, np.ndarray)):
            assert (isinstance(design_noise_scale, (list, tuple, np.ndarray))
                    and len(design_noise_scale) == self.n_design)

        # Sample n_traj amount of thetas from prior distribution
        thetas = self.prior_rvs(n_traj)

        # Allocate space for clean (dcs), noisy (ds) designs and observations (ys)
        dcs_hist = np.zeros((n_traj, self.n_stage, self.n_design))
        ds_hist = np.zeros((n_traj, self.n_stage, self.n_design))
        ys_hist = np.zeros((n_traj, self.n_stage, self.n_obs))

        # Allocate a list for storing terminal belief states
        if store_belief_state:
            # Store CVGaussianBelief objects per trajectory
            xbs = [None] * n_traj
        else:
            xbs = None

        # Store n_stage + 1 physical states, from state 0 to state n_stage
        xps_hist = np.zeros((n_traj, self.n_stage + 1, self.n_xp))

        # Set initial physical state for each trajectory
        xps_hist[:, 0] = self.init_xp

        # Store rewards from every stage
        rewards_hist = np.zeros((n_traj, self.n_stage + 1))

        # Creates 30 evenly spaced trajectory indices to track progress
        progress_points = np.rint(np.linspace(0, n_traj - 1, 30))

        # Loop over experiment stages and terminal stage
        for k in range(self.n_stage + 1):
            if k < self.n_stage:

                # Get clean designs using stage, past designs and observations
                dcs = self.get_designs(stage=k,
                                       ds_hist=ds_hist[:, :k],
                                       ys_hist=ys_hist[:, :k])

                # Store clean designs
                dcs_hist[:, k, :] = dcs

                # Add design noise (Gaussian) for exploration.
                ds = np.random.normal(loc=dcs,
                                      scale=design_noise_scale)

                # Ensure designs stay within design_bounds
                ds = np.maximum(ds, self.design_bounds[:, 0])
                ds = np.minimum(ds, self.design_bounds[:, 1])

                # Store noisy designs
                ds_hist[:, k, :] = ds

                # Run the forward model to get observations. G = (stage, theta, design, physical state)
                Gs = self.m_f(k,
                              thetas,
                              ds,
                              xps_hist[:, k, :])

                # Add noise to observations based on noise_info and signal magnitude (np.abs(Gs))
                ys = np.random.normal(Gs + self.noise_loc,
                                      self.noise_b_s
                                      + self.noise_r_s * np.abs(Gs))

                # Store noisy observations
                ys_hist[:, k, :] = ys

                # Get rewards.
                # Loop over each trajectory to calculate each reward
                if vectorized_reward_fun is not None:
                    rewards_hist[:, k] = vectorized_reward_fun(
                        stage=k,
                        xb=None,
                        xp=xps_hist[:, k],
                        d=ds,
                        y=ys,
                    )
                else:
                    for i in range(n_traj):
                        rewards_hist[i, k] = self.get_reward(k,
                                                             None,
                                                             xps_hist[i, k],
                                                             ds[i],
                                                             ys[i])

                # Update physical state. Next_state = f(Current_state, design, observation)
                xps = self.xp_f(xps_hist[:, k],
                                k,
                                ds, ys)

                # Store physical states
                xps_hist[:, k + 1] = xps

            # Calculate terminal reward
            else:
                for i in range(n_traj):

                    if fast_terminal_reward and not store_belief_state:
                        rewards_hist[i, k] = self.terminal_information_reward(
                            ds_hist[i],
                            ys_hist[i]
                        )

                    else:
                        xb = self.get_xb(
                            d_hist=ds_hist[i],
                            y_hist=ys_hist[i]
                        )

                        if store_belief_state:
                            xbs[i] = xb

                        rewards_hist[i, k] = self.get_reward(
                            k,
                            xb,
                            xps_hist[i, k],
                            None,
                            None
                        )
                    print('*' * (progress_points == i).sum(), end='')

        # Calculates average reward of all trajectories
        averaged_reward = rewards_hist.sum(-1).mean()
        print("\nAveraged total reward:  {:.4}".format(averaged_reward))

        # Stores all results so they can easily be returned
        self.averaged_reward = averaged_reward
        self.thetas = thetas
        self.dcs_hist = dcs_hist
        self.ds_hist = ds_hist
        self.ys_hist = ys_hist
        self.xbs = xbs
        self.xps_hist = xps_hist
        self.rewards_hist = rewards_hist


        # Either return all results or just return average reward
        if return_all:
            return (averaged_reward, thetas,
                    dcs_hist, ds_hist, ys_hist,
                    xbs, xps_hist,
                    rewards_hist)
        else:
            return averaged_reward
