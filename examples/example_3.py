import numpy as np
import torch.optim as optim
import time
from soed.pg_soed import PGsOED

""" Use y_scale=0.05 in pg_soed.py"""

count = 0


def quadratic_basis(d):
    """
    Fully quadratic basis for 3 design variables.

    m(d) = [
        1,
        d1, d2, d3,
        d1^2, d2^2, d3^2,
        d1*d2, d1*d3, d2*d3
    ]
    """

    d = np.asarray(d)

    d1 = d[..., 0]
    d2 = d[..., 1]
    d3 = d[..., 2]

    return np.stack([
        np.ones_like(d1),

        d1,
        d2,
        d3,

        d1**2,
        d2**2,
        d3**2,

        d1*d2,
        d1*d3,
        d2*d3

    ], axis=-1)


def quadratic_model(stage, theta, d, xp=None):

    global count
    count += max(len(theta), len(d))

    M = quadratic_basis(d)

    y = np.sum(
        theta * M,
        axis=1,
        keepdims=True
    )

    return y


def make_reward_function(cost_weight=0):
    def reward_fun(stage, xb, xp, d, y):
        if stage != n_stage:
            return 0.0


        Sigma0 = xb.Sigma_hist[0]
        Sigma = xb.Sigma

        klds = 0.5 * np.log(
            np.linalg.norm(Sigma0, 2) / np.linalg.norm(Sigma, 2))

        return klds
    return reward_fun


def update_physical_state(xp, stage, d, y):
    """
    Track previous design only.
    xp: (n_traj, 2)
    d : (n_traj, 2)
    """
    return d.copy()


def posterior_covariance_from_design(designs, prior_info):
    """
    Compute posterior covariance for a complete design sequence.

    designs:
        shape (n_stage, 3)
    """

    designs = np.asarray(designs)

    # Prior covariance
    variances = np.array([
        p[2]**2
        for p in prior_info
    ])

    Sigma0 = np.diag(variances)

    # Prior precision
    P0 = np.linalg.inv(Sigma0)

    # Quadratic design matrix
    X = quadratic_basis(designs)

    # Noise variance = 1
    P = P0 + X.T @ X

    # Posterior covariance
    SigmaN = np.linalg.inv(P)

    return Sigma0, SigmaN


def evaluate_design_reward(designs, prior_info):

    designs = np.asarray(designs)

    variances = np.array([
        p[2]**2
        for p in prior_info
    ])

    Sigma0 = np.diag(variances)

    P0 = np.linalg.inv(Sigma0)

    X = quadratic_basis(designs)

    P = P0 + X.T @ X

    lambda_min_P = np.linalg.eigvalsh(P)[0]

    lambda_max_Sigma0 = np.linalg.norm(
        Sigma0,
        2
    )

    reward = 0.5 * np.log(
        lambda_max_Sigma0 * lambda_min_P
    )

    return reward


n_stage = 15     # Number of experiment stages
n_param = 10     # Number of unknown parameters θ
n_design = 3     # Number of design variables d
n_obs = 1        # Number of scalar observation

n_update = 200              # Number of actor updates
n_critic_update = 150       # Number of critic updates
n_traj = 5000               # Number of trajectories in training
n_trajectory = 10000        # Number of trajectories in assessment

design_noise_scale = 0.5    # Number of exploration noise
design_noise_decay = 0.995  # Exponential decay of exploration noise


prior_info = [
    ("normal", 0, 3),   # a

    ("normal", 0, 3),   # b1
    ("normal", 0, 3),   # b2
    ("normal", 0, 3),   # b3

    ("normal", 0, 3),   # c1
    ("normal", 0, 3),   # c2
    ("normal", 0, 3),   # c3

    ("normal", 0, 3),   # e12
    ("normal", 0, 3),   # e13
    ("normal", 0, 3)    # e23
]

design_bounds = [(-2, 2.0), (-2, 2.0), (-2, 2.0)]
noise_info = [(0, 1, 0)]  # (mean, base_std, ratio_std)

actor_dimensions=[200, 200, 200]
critic_dimensions=[200, 200, 200]

design_bounds = np.array(design_bounds)
init_d = np.mean(design_bounds, axis=1)
phys_state_info = (
    3,
    init_d,
    update_physical_state
)

post_rvs_method = "MCMC"

def create_experiment():

    reward_fun = make_reward_function(cost_weight=1.5)

    soed = PGsOED(
        model_fun=quadratic_model,
        n_stage=n_stage,
        n_param=n_param,
        n_design=n_design,
        n_obs=n_obs,
        prior_info=prior_info,
        design_bounds=design_bounds,
        noise_info=noise_info,
        reward_fun=reward_fun,
        phys_state_info=phys_state_info,
        post_rvs_method="MCMC",
        actor_dimns=actor_dimensions,
        critic_dimns=critic_dimensions,
        double_precision=False,
    )
    return soed

def setup_optimizers(soed):
    actor_optimizer = optim.AdamW(soed.actor_net.parameters(), lr=0.005, weight_decay=0.001)
    critic_optimizer = optim.AdamW(soed.critic_net.parameters(), lr=0.005, weight_decay=0.001)
    return actor_optimizer, critic_optimizer

def train_experiment(soed, actor_optimizer, critic_optimizer):
    soed.train_policy(
        n_update=n_update,
        n_traj=n_traj,
        actor_optimizer=actor_optimizer,
        n_critic_update=n_critic_update,
        critic_optimizer=critic_optimizer,
        design_noise_scale=design_noise_scale,
        design_noise_decay=design_noise_decay,
    )


def assess_experiment(soed):
    avg_reward = soed.assess_policy(n_trajectory)
    print("Average Reward:", avg_reward)
    return avg_reward


def vectorized_reward_fun(stage, d, **kwargs):
    """Return zero intermediate rewards for all trajectories."""

    if stage != n_stage:
        return np.zeros(len(d))

    raise NotImplementedError("Terminal reward still handled by get_xb loop")


def plot_quadratic_design(soed, trajectory=0):
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from itertools import product, combinations

    # Design sequence produced by the trained policy
    designs = np.asarray(soed.dcs_hist[trajectory])
    n_stage = len(designs)
    stages = np.arange(1, n_stage + 1)

    fig = plt.figure(figsize=(14, 6))

    # Left: Design variables across stages
    ax1 = fig.add_subplot(121)

    for j, marker in enumerate(["o", "s", "^"]):
        ax1.plot(stages, designs[:, j], marker=marker,
                 label=rf"$d_{j+1}$")

    ax1.set_xlabel("Experiment")
    ax1.set_ylabel("Design variable")
    ax1.set_title("Design variables across experiments")
    ax1.set_xticks(stages)
    ax1.set_ylim(-2.2, 2.2)
    ax1.axhline(0, color="gray", linewidth=0.8)
    ax1.grid(alpha=0.3)
    ax1.legend()

    # Right: Three-dimensional design sequence
    ax2 = fig.add_subplot(122, projection="3d")

    cmap = plt.cm.viridis
    norm = Normalize(vmin=1, vmax=n_stage)

    # Draw the edges of the design space
    corners = np.array(list(product([-2, 2], repeat=3)))

    for start, end in combinations(corners, 2):
        if np.sum(start != end) == 1:
            ax2.plot(*zip(start, end), color="gray",
                     linestyle="--", linewidth=0.8, alpha=0.5)

    # Connect consecutive experiments
    for k in range(n_stage - 1):
        ax2.plot(*designs[k:k+2].T, color=cmap(norm(k + 1)),
                 linewidth=1.5, alpha=0.8)

    # Plot experiment points
    scatter = ax2.scatter(
        *designs.T, c=stages, cmap=cmap, norm=norm,
        s=70, edgecolors="black", linewidths=0.5,
        depthshade=False
    )

    # Label each experiment
    for k, (d1, d2, d3) in enumerate(designs):
        ax2.text(d1 + 0.07, d2 + 0.07, d3 + 0.07,
                 str(k + 1), fontsize=9)

    ax2.set_xlabel(r"$d_1$")
    ax2.set_ylabel(r"$d_2$")
    ax2.set_zlabel(r"$d_3$")

    ax2.set_xlim(-2.2, 2.2)
    ax2.set_ylim(-2.2, 2.2)
    ax2.set_zlim(-2.2, 2.2)

    ax2.set_xticks([-2, -1, 0, 1, 2])
    ax2.set_yticks([-2, -1, 0, 1, 2])
    ax2.set_zticks([-2, -1, 0, 1, 2])

    ax2.set_box_aspect([1, 1, 1])
    ax2.view_init(elev=25, azim=45)
    ax2.set_title("Experimental design sequence")

    cbar = fig.colorbar(scatter, ax=ax2, shrink=0.7, pad=0.1)
    cbar.set_label("Experiment")
    cbar.set_ticks(stages)

    plt.tight_layout()
    plt.savefig("QuadraticDesignSequence.png", dpi=300,
                bbox_inches="tight")
    plt.show()

def evaluate_ccd_design(prior_info):
    """Evaluate the reward of a 15-point central composite design."""
    ccd_designs = np.array([
        # Factorial points
        [-2., -2., -2.],
        [-2., -2.,  2.],
        [-2.,  2., -2.],
        [-2.,  2.,  2.],
        [ 2., -2., -2.],
        [ 2., -2.,  2.],
        [ 2.,  2., -2.],
        [ 2.,  2.,  2.],

        # Axial points
        [-2.,  0.,  0.],
        [ 2.,  0.,  0.],
        [ 0., -2.,  0.],
        [ 0.,  2.,  0.],
        [ 0.,  0., -2.],
        [ 0.,  0.,  2.],

        # Center point
        [ 0.,  0.,  0.]
    ])

    return evaluate_design_reward(ccd_designs, prior_info)


def run():
    global count
    count = 0
    start = time.time()

    # Reference designs
    ccd_reward = evaluate_ccd_design(prior_info)

    # Training and assessment
    soed = create_experiment()
    actor, critic = setup_optimizers(soed)
    soed.vectorized_reward_fun = vectorized_reward_fun

    train_experiment(soed, actor, critic)
    avg_reward = float(assess_experiment(soed))

    # Select representative trajectory
    total_rewards = soed.rewards_hist.sum(axis=1)
    representative_idx = np.argmin(
        np.abs(total_rewards - total_rewards.mean())
    )

    # Numerical results
    improvement = 100 * (avg_reward / ccd_reward - 1)

    print(f"\nPG-sOED reward:       {avg_reward:.6f}")
    print(f"CCD reward:           {ccd_reward:.6f}")
    print(f"Improvement over CCD: {improvement:.2f}%")
    print(f"Runtime:              {time.time() - start:.2f} s")

    print("\nRepresentative design sequence:")
    print(soed.dcs_hist[representative_idx])

    # Plot learned experimental design
    plot_quadratic_design(soed, trajectory=representative_idx)

    return avg_reward


if __name__ == "__main__":
    run()
