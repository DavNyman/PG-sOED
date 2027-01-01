import numpy as np
import torch.optim as optim
import matplotlib.pyplot as plt
import time

from soed.pg_soed import PGsOED

"""Use y_scale=0.12 in pg_soed.py"""
# -------------------------------
# Global counter for forward model evaluations
# -------------------------------
count = 0
# -------------------------------
# 2D linear forward model
# -------------------------------
def linear_model(stage, theta, d, xp=None):
    """Return noise-free responses from the linear observation model."""
    global count
    count += max(len(theta), len(d))

    a = theta[:, [0]]
    b = theta[:, [1]]
    c = theta[:, [2]]

    d1 = d[:, [0]]
    d2 = d[:, [1]]

    y = a + b * d1 + c * d2

    return y


# -------------------------------
# Reward function
# -------------------------------
def reward_function(stage, xb, xp, d, y):
    """Evaluate the logarithmic E-optimality-based information gain."""

    # No intermediate rewards
    if stage != n_stage:
        return 0.0

    # Terminal reward
    Sigma0 = xb.Sigma_hist[0]
    Sigma = xb.Sigma

    return 0.5 * np.log(
        np.linalg.norm(Sigma0, 2) / np.linalg.norm(Sigma, 2)
    )


def vectorized_reward_fun(stage, d, **kwargs):
    """Return zero intermediate rewards for all trajectories."""

    if stage != n_stage:
        return np.zeros(len(d))

    raise NotImplementedError(
        "Terminal reward still handled by get_xb loop"
    )


# -------------------------------
# Physical state
# -------------------------------
def update_physical_state(xp, stage, d, y):
    """Track the previous experimental design."""
    return d.copy()


# -------------------------------
# Full factorial reference design
# -------------------------------
def evaluate_batch_design(prior_info):
    """Evaluate the full factorial reference design."""

    # Prior covariance
    variances = [p[2] ** 2 for p in prior_info]
    Sigma0 = np.diag(variances)

    # Full factorial design
    design_seq = np.array([
        [-2.0, -2.0],
        [-2.0,  2.0],
        [ 2.0, -2.0],
        [ 2.0,  2.0]
    ])

    # Regression matrix
    X = np.array([
        [1.0, d[0], d[1]] for d in design_seq
    ])

    # Posterior covariance
    Sigma0_inv = np.linalg.inv(Sigma0)
    SigmaN_inv = Sigma0_inv + X.T @ X
    SigmaN = np.linalg.inv(SigmaN_inv)

    # Expected reward
    reward = 0.5 * np.log(
        np.linalg.norm(Sigma0, 2) /
        np.linalg.norm(SigmaN, 2)
    )

    return reward, Sigma0, SigmaN, design_seq


# -------------------------------
# Experiment configuration
# -------------------------------
n_stage = 4
n_param = 3
n_design = 2
n_obs = 1

# Training parameters
n_update = 100
n_critic_update = 100
n_traj = 10000
n_trajectory = 10000

design_noise_scale = 0.4
design_noise_decay = 0.98

# Gaussian prior distributions
prior_info = [
    ("normal", 1, 3),
    ("normal", 0, 3),
    ("normal", 2, 3)
]

# Design space
design_bounds = np.array([
    [-2.0, 2.0],
    [-2.0, 2.0]
])

# Additive Gaussian observation noise
noise_info = [(0, 1, 0)]

# Network architectures
actor_dimensions = [200, 200, 200]
critic_dimensions = [100, 100]

# Physical state
init_d = np.mean(design_bounds, axis=1)
phys_state_info = (2, init_d, update_physical_state)

# Random seed
random_state = 100


# -------------------------------
# Build PG-sOED instance
# -------------------------------
def create_experiment(seed=random_state):
    """Initialize the PG-sOED problem."""

    soed = PGsOED(
        model_fun=linear_model,
        n_stage=n_stage,
        n_param=n_param,
        n_design=n_design,
        n_obs=n_obs,
        prior_info=prior_info,
        design_bounds=design_bounds,
        noise_info=noise_info,
        reward_fun=reward_function,
        phys_state_info=phys_state_info,
        random_state=seed,
        actor_dimns=actor_dimensions,
        critic_dimns=critic_dimensions,
        double_precision=False
    )

    soed.vectorized_reward_fun = vectorized_reward_fun

    return soed


# -------------------------------
# Optimizers
# -------------------------------
def setup_optimizers(soed):
    actor_optimizer = optim.AdamW(
        soed.actor_net.parameters(),
        lr=0.005,
        weight_decay=0.005
    )

    critic_optimizer = optim.AdamW(
        soed.critic_net.parameters(),
        lr=0.005,
        weight_decay=0.005
    )

    return actor_optimizer, critic_optimizer


# -------------------------------
# Training
# -------------------------------
def train_experiment(soed, actor_optimizer, critic_optimizer):
    soed.train_policy(
        n_update=n_update,
        n_traj=n_traj,
        actor_optimizer=actor_optimizer,
        n_critic_update=n_critic_update,
        critic_optimizer=critic_optimizer,
        design_noise_scale=design_noise_scale,
        design_noise_decay=design_noise_decay
    )


# -------------------------------
# Assessment
# -------------------------------
def assess_experiment(soed):
    """Calculate the average reward of the trained policy."""

    avg_reward = soed.assess_policy(n_trajectory)

    print(f"Average reward: {avg_reward:.6f}")

    return avg_reward


# -------------------------------
# Plot experimental design sequence
# -------------------------------
def plot_design_sequence(soed, trajectory=0):
    """Plot an experimental design sequence produced by the policy."""

    designs = soed.dcs_hist[trajectory]

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.plot(
        designs[:, 0],
        designs[:, 1],
        color="steelblue",
        linestyle="--",
        alpha=0.7
    )

    ax.scatter(
        designs[:, 0],
        designs[:, 1],
        c=np.arange(1, n_stage + 1),
        cmap="viridis",
        s=100,
        edgecolors="black",
        zorder=3
    )

    for k, (d1, d2) in enumerate(designs):
        ax.annotate(
            str(k + 1),
            (d1, d2),
            xytext=(8, 8),
            textcoords="offset points"
        )

    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.set_xticks(np.arange(-2, 3))
    ax.set_yticks(np.arange(-2, 3))

    ax.set_xlabel(r"$d_1$")
    ax.set_ylabel(r"$d_2$")
    ax.set_title("Experimental Design Sequence")

    ax.set_aspect("equal")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        "Example1DesignSequence.png",
        dpi=300,
        bbox_inches="tight"
    )


# -------------------------------
# Plot reward distribution
# -------------------------------
def plot_reward_histogram(soed, batch_reward):
    """Plot the reward distribution of assessment trajectories."""

    rewards = soed.rewards_hist.sum(axis=1)
    mean_reward = rewards.mean()

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        rewards,
        bins=50,
        color="steelblue",
        edgecolor="black",
        alpha=0.8
    )

    ax.axvline(
        mean_reward,
        color="steelblue",
        linestyle="--",
        linewidth=2,
        label=f"PG-sOED mean = {mean_reward:.6f}"
    )

    ax.axvline(
        batch_reward,
        color="red",
        linestyle=":",
        linewidth=2,
        label=f"Factorial design = {batch_reward:.6f}"
    )

    ax.set_xlabel("Total reward")
    ax.set_ylabel("Number of trajectories")
    ax.set_title("Distribution of Assessment Rewards")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(
        "Example1RewardHistogram.png",
        dpi=300,
        bbox_inches="tight"
    )


# -------------------------------
# Run experiment
# -------------------------------
def run():
    global count
    count = 0

    start = time.time()

    # Reference design
    batch_reward, Sigma0, SigmaN, design_seq = (
        evaluate_batch_design(prior_info)
    )

    # Initialize experiment
    soed = create_experiment()
    actor_optimizer, critic_optimizer = setup_optimizers(soed)

    # Train and assess policy
    train_experiment(soed, actor_optimizer, critic_optimizer)
    avg_reward = assess_experiment(soed)

    # Select representative trajectory
    total_rewards = soed.rewards_hist.sum(axis=1)

    representative_idx = np.argmin(
        np.abs(total_rewards - total_rewards.mean())
    )

    # Numerical results
    print("\nNumerical results")
    print(f"PG-sOED reward:       {avg_reward:.6f}")
    print(f"Factorial reward:     {batch_reward:.6f}")
    print(f"Reward difference:    {avg_reward - batch_reward:.6f}")
    print(f"Model evaluations:    {count}")
    print(f"Runtime:              {time.time() - start:.2f} s")

    print("\nFactorial design sequence:")
    print(design_seq)

    print("\nRepresentative PG-sOED design sequence:")
    print(soed.dcs_hist[representative_idx])

    # Plot results
    plot_design_sequence(soed, trajectory=representative_idx)
    plot_reward_histogram(soed, batch_reward)

    plt.show()

    return avg_reward


if __name__ == "__main__":
    run()
