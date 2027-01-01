import numpy as np
import torch.optim as optim
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import time
from pathlib import Path
from plotly.subplots import make_subplots

from soed.pg_soed import PGsOED
from scipy.stats import chi2
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

"""
To recreate the policy from Section 5.2.2, use y_scale=1 in pg_soed.py and random_state=100. 
For general policies for example 2 in Section 5.2, use y_scale=0.12, delete random_state and 
remove random_state/seed from create_experiment 
"""
# -------------------------------
# Global counter for forward model evaluations
# -------------------------------
count = 0

# -------------------------------
# 2D Linear forward model
# -------------------------------
def linear_model(stage, theta, d, xp=None):
    """Return noise-free responses, shape (N, 1) via observation model y_k = a + b*d1 + c*d2"""
    global count
    count += max(len(theta), len(d))

    # theta: (N, 3)
    a = theta[:, [0]]
    b = theta[:, [1]]
    c = theta[:, [2]]

    # Pick out design columns from design matrix
    d1 = d[:, [0]]
    d2 = d[:, [1]]

    y = a + b * d1 + c * d2

    return y

def make_reward_function(cost_weight=0):
    """Evaluate the logarithmic E-optimality-based information gain."""
    def reward_fun(stage, xb, xp, d, y):
        """Return the cost of each design; the boundary itself is cost-free."""
        if stage != n_stage:
            if d is None:
                return 0.0
            d = np.atleast_2d(d)
            d1 = d[:, [0]]
            d2 = d[:, [1]]
            cut = d2 > (d1 + 2.5)
            penalty = cost_weight * np.mean(cut)
            return -1.5 * penalty

        Sigma0 = xb.Sigma_hist[0]
        Sigma = xb.Sigma

        klds = 0.5 * np.log(np.linalg.norm(Sigma0, 2) / np.linalg.norm(Sigma, 2))
        return klds
    return reward_fun

# Function to track previous experiment point

def update_physical_state(xp, stage, d, y):
    """Track previous design point only. xp: (n_traj, 2) d : (n_traj, 2)"""
    return d.copy()

# -------------------------------
# Full factorial experimental design for comparison
# -------------------------------

def evaluate_batch_design(prior_info):
    """Evaluate the scaled factorial reference design in Section 5.2."""
    # Prior covariance
    variances = [p[2]**2 for p in prior_info]
    Sigma0 = np.diag(variances)

    design_seq = np.array([[-1.25, -2.00], [-1.25,  1.25], [ 2.00, -2.00], [ 2.00,  1.25]])

    # Build regression vector X
    X = np.array([[1.0, d[0], d[1]] for d in design_seq])

    # Posterior covariance
    Sigma0_inv = np.linalg.inv(Sigma0)
    SigmaN_inv = Sigma0_inv + X.T @ X
    SigmaN = np.linalg.inv(SigmaN_inv)

    # Expected Reward
    kl = 0.5 * np.log(
        np.linalg.norm(Sigma0, 2) / np.linalg.norm(SigmaN, 2))

    return kl, Sigma0, SigmaN, design_seq


# -------------------------------
# Experiment configuration
# -------------------------------
n_stage = 4      # Number of experiment stages
n_param = 3      # Number of unknown parameters θ
n_design = 2     # Number of design variables d
n_obs = 1        # Number of scalar observation

n_update = 100              # Number of actor updates
n_critic_update = 100       # Number of critic updates
n_traj = 10000              # Number of trajectories in training
n_trajectory = 10000        # Number of trajectories in assessment
design_noise_scale = 0.4    # Number of exploration noise
design_noise_decay = 0.98   # Exponential decay of exploration noise

# Priors for 00, θ1 and θ2
prior_info = [("normal", 1, 3), ("normal", 0, 3), ("normal", 2, 3)] # (distribution, mean, std)

# Bounds for design space
design_bounds = [(-2, 2.0), (-2, 2.0)]

# Noise model (simple additive Gaussian)
noise_info = [(0, 1, 0)]  # (mean, base_std, ratio_std)

# Dimensions for actor network, number of layers and nodes
actor_dimensions=[200, 200, 200]

# Dimensions for critic network, number of layers and nodes
critic_dimensions=[100, 100]

# Physical state
design_bounds = np.array(design_bounds)
init_d = np.mean(design_bounds, axis=1)
phys_state_info = (2, init_d, update_physical_state)

# Method for sampling from posterior distribution (legacy code)
post_rvs_method = "MCMC"

# Seed for random number generator for sampling, noise etc, seed 100 replicates the policy analyzed
# in Section 5.2.2
random_state = 100

# -------------------------------
# Build PG-sOED instance
# -------------------------------
def create_experiment(cost_weight=1.5, seed=random_state):
    reward_fun = make_reward_function(cost_weight=cost_weight)
    soed = PGsOED(
        model_fun=linear_model,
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
        random_state=seed,
        actor_dimns=actor_dimensions,
        critic_dimns=critic_dimensions,
        double_precision=False,
    )
    return soed


# -------------------------------
# Optimizers and training setup
# -------------------------------
def setup_optimizers(soed):
    actor_optimizer = optim.AdamW(soed.actor_net.parameters(), lr=0.005, weight_decay=0.005)
    critic_optimizer = optim.AdamW(soed.critic_net.parameters(), lr=0.005, weight_decay=0.005)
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

# -------------------------------
# Assessment and plotting
# -------------------------------
def assess_experiment(soed):
    """Calculates average reward of all trajectories"""
    avg_reward = soed.assess_policy(n_trajectory)
    print("Average Reward:", avg_reward)
    return avg_reward

def vectorized_reward_fun(stage, d):
    """Calculates intermediary rewards during training, reduces total amount of calculations"""
    if stage != n_stage:
        d1 = d[:, 0]
        d2 = d[:, 1]
        cut = d2 > (d1 + 2.5)
        return -1.5 * cut.astype(float)

    raise NotImplementedError("Terminal reward still handled by get_xb loop")

def plot_3d_confidence_ellipsoids(
    mu_hist,
    Sigma_hist,
    level=0.95,
    zoom=False,
    center_at_zero=False,
    save_path=None
):
    """
    Plot the evolution of 3D Gaussian confidence ellipsoids.

    Parameters
    ----------
    mu_hist : History of posterior means, including the prior.
    Sigma_hist : History of covariance matrices, including the prior.
    level : Confidence level.
    zoom : bool
        False: identical axis limits across all stages.
        True: individual axis limits for each stage.
    center_at_zero : bool
        True: center all ellipsoids at the origin.
    save_path : str or None
        Optional path for exporting the figure.
    """
    mu_hist = np.asarray(mu_hist, dtype=float)
    Sigma_hist = np.asarray(Sigma_hist, dtype=float)
    n_stages = len(Sigma_hist)
    if mu_hist.shape != (n_stages, 3):
        raise ValueError("mu_hist must have shape (n_stages, 3).")
    if Sigma_hist.shape != (n_stages, 3, 3):
        raise ValueError("Sigma_hist must have shape (n_stages, 3, 3).")
    if n_stages == 0:
        raise ValueError("The covariance history is empty.")

    # Confidence level
    r2 = chi2.ppf(level, df=3)

    # Unit sphere
    u = np.linspace(0, 2 * np.pi, 60)
    v = np.linspace(0, np.pi, 40)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))
    sphere = np.stack((x, y, z), axis=0).reshape(3, -1)

    # Construct ellipsoids
    ellipsoids = []
    titles = []
    for k, (mu, Sigma) in enumerate(zip(mu_hist, Sigma_hist)):

        # Eigen-decomposition
        vals, vecs = np.linalg.eigh(Sigma)

        # Sort eigenvalues in descending order
        order = np.argsort(vals)[::-1]
        vals = vals[order]
        vecs = vecs[:, order]

        # Principal semi-axis lengths
        radii = np.sqrt(r2 * vals)

        # Choose center
        center = np.zeros(3) if center_at_zero else mu

        # Transform sphere into ellipsoid
        ellipsoid = (vecs @ np.diag(radii) @ sphere).reshape(3, *x.shape)
        ellipsoid += center[:, None, None]
        ellipsoids.append({
            "surface": ellipsoid,
            "center": center,
            "eigenvalues": vals,
            "eigenvectors": vecs,
            "radii": radii
        })

        # Short subplot titles
        stage_name = ("Prior" if k == 0 else f"Experiment {k}")
        titles.append(f"<b>{stage_name}</b><br>" f"‖Σ‖₂ = {vals[0]:.3f}")

    # Common axis limits
    lower = np.min(
        [e["center"] - np.sqrt(r2 * np.diag(Sigma_hist[k])) for k, e in enumerate(ellipsoids)],
        axis=0
    )
    upper = np.max(
        [e["center"] + np.sqrt(r2 * np.diag(Sigma_hist[k])) for k, e in enumerate(ellipsoids)],
        axis=0
    )
    midpoint = (lower + upper) / 2
    half_range = 0.55 * np.max(upper - lower)
    common_ranges = [[midpoint[i] - half_range, midpoint[i] + half_range]  for i in range(3)]

    # Subplot arrangement
    if n_stages == 5:

        # Centered prior above four posterior ellipsoids
        positions = [(1, 2), (2, 1), (2, 3), (3, 1), (3, 3)]
        fig = make_subplots(
            rows=3,
            cols=4,
            specs=[
                [None, {"type": "scene", "colspan": 2}, None, None],
                [{"type": "scene", "colspan": 2}, None, {"type": "scene", "colspan": 2}, None],
                [{"type": "scene", "colspan": 2}, None, {"type": "scene", "colspan": 2}, None]
            ],
            subplot_titles=titles,
            horizontal_spacing=0.02,
            vertical_spacing=0.07
        )
        figure_width = 900
        figure_height = 1100
    else:

        # General layout for other numbers of stages
        n_cols = min(2, n_stages)
        n_rows = int(np.ceil(n_stages / n_cols))
        positions = [(k // n_cols + 1, k % n_cols + 1) for k in range(n_stages)]
        specs = [
            [{"type": "scene"} if row * n_cols + col < n_stages else None for col in range(n_cols)]
            for row in range(n_rows)
        ]
        fig = make_subplots(
            rows=n_rows,
            cols=n_cols,
            specs=specs,
            subplot_titles=titles,
            horizontal_spacing=0.02,
            vertical_spacing=0.07
        )
        figure_width = 900
        figure_height = 370 * n_rows

    # Plot each ellipsoid
    for k, e in enumerate(ellipsoids):
        row, col = positions[k]
        X, Y, Z = e["surface"]
        center = e["center"]
        vecs = e["eigenvectors"]
        radii = e["radii"]

        # Ellipsoid surface
        fig.add_trace(
            go.Surface(
                x=X,
                y=Y,
                z=Z,
                surfacecolor=np.zeros_like(X),
                colorscale=[[0, "steelblue"], [1, "steelblue"]],
                opacity=0.35,
                showscale=False,
                showlegend=False,
                hoverinfo="skip",
                lighting=dict(ambient=0.8, diffuse=0.7, specular=0.1)
            ),
            row=row,
            col=col
        )

        # Longitudinal wireframe lines
        for i in range(0, X.shape[0], 8):
            fig.add_trace(
                go.Scatter3d(
                    x=X[i, :],
                    y=Y[i, :],
                    z=Z[i, :],
                    mode="lines",
                    line=dict(color="steelblue", width=2),
                    opacity=0.7,
                    showlegend=False,
                    hoverinfo="skip"
                ),
                row=row,
                col=col
            )

        # Latitudinal wireframe lines
        for j in range(5, X.shape[1] - 1, 7):
            fig.add_trace(
                go.Scatter3d(
                    x=X[:, j],
                    y=Y[:, j],
                    z=Z[:, j],
                    mode="lines",
                    line=dict(color="steelblue", width=2),
                    opacity=0.7,
                    showlegend=False,
                    hoverinfo="skip"
                ),
                row=row,
                col=col
            )

        # Principal axes
        for j in range(3):
            direction = radii[j] * vecs[:, j]
            start = center - direction
            end = center + direction
            fig.add_trace(
                go.Scatter3d(
                    x=[start[0], end[0]],
                    y=[start[1], end[1]],
                    z=[start[2], end[2]],
                    mode="lines",
                    line=dict(color="crimson" if j == 0 else "black", width=8 if j == 0 else 5),
                    name=("Longest principal axis" if j == 0 else "Other principal axes"),
                    legendgroup=("longest" if j == 0 else "other"),
                    showlegend=(k == 0 and j < 2),
                    hovertemplate=(f"Eigenvalue: " f"{e['eigenvalues'][j]:.4f}" "<extra></extra>")
                ),
                row=row,
                col=col
            )

        # Center of ellipsoid
        fig.add_trace(
            go.Scatter3d(
                x=[center[0]],
                y=[center[1]],
                z=[center[2]],
                mode="markers",
                marker=dict(size=5, color="black"),
                name=("Origin" if center_at_zero else "Posterior mean"),
                legendgroup="mean",
                showlegend=(k == 0)
            ),
            row=row,
            col=col
        )

        # Axis limits
        if zoom:

            # Individual axis limits
            half = 1.15 * radii[0]
            ranges = [[center[i] - half, center[i] + half]  for i in range(3)]
        else:

            # Identical axis limits
            ranges = common_ranges

        # Axis appearance
        axis_settings = dict(
            backgroundcolor="white",
            gridcolor="lightgray",
            zerolinecolor="gray",
            showbackground=True,
            showspikes=False,
            nticks=3,
            tickfont=dict(size=18, color="black"),
            title_font=dict(size=22, color="black")
        )
        fig.update_scenes(
            xaxis=dict(title="θ₀", range=ranges[0], **axis_settings),
            yaxis=dict(title="θ₁", range=ranges[1], **axis_settings),
            zaxis=dict(title="θ₂", range=ranges[2], **axis_settings),
            aspectmode="cube",

            # Closer camera and orthographic projection
            camera=dict(eye=dict(x=1.15, y=1.15, z=0.8),  projection=dict(type="orthographic") ),
            row=row,
            col=col
        )

    # Figure layout
    fig.update_layout(

        # No overall title: use the LaTeX caption instead
        title=None,
        width=figure_width,
        height=figure_height,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Times New Roman", size=22, color="black"),
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=-0.015,
            yanchor="top",
            font=dict(size=20)
        ),
        margin=dict(l=0, r=0, t=65, b=100)
    )

    # Larger subplot titles
    fig.update_annotations(font_size=23)

    # Indicate which scaling method is used
    scale_description = ("Individual axis limits" if zoom else "Identical axis limits")
    fig.add_annotation(
        text=scale_description,
        x=0.5,
        y=-0.085,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=18, color="black")
    )

    # Export high-resolution figure
    if save_path is not None:
        path = Path(save_path)

        # Create destination folder if necessary
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_image(str(path), scale=3)
        print(f"Figure saved to: {path.resolve()}")

    # Display interactive figure
    fig.show()
    return fig


def plot_reward_histogram(soed, bins=30, mode="total"):
    """
    Plot histogram of rewards.
    Parameters
    ----------
    soed : Your trained SOED object containing rewards_hist.
    bins : Number of histogram bins.
    mode : str
        "total"   -> sum of rewards per trajectory
        "stage"   -> requires extra argument (see below)
        "all"     -> flattened rewards
    """
    rewards_hist = soed.rewards_hist
    if mode == "total":
        data = rewards_hist.sum(axis=1)
        title = "Total Reward per Trajectory"
    elif mode == "all":
        data = rewards_hist.flatten()
        title = "All Rewards (Flattened)"
    else:
        raise ValueError("mode must be 'total' or 'all'")
    plt.figure(figsize=(5, 5))
    plt.hist(data, bins=bins, edgecolor='black')
    plt.xlabel("Reward")
    plt.ylabel("Frequency")
    plt.title(title)
    plt.grid(True)


def plot_covariance_statistics(Sigma_hist):
    """
    Plot covariance statistics, compares determinants and operator
    norms of the prior and posterior covariance matrices over the sequence of experiments.
    Parameters
    ----------
    Sigma_hist : History of covariance matrices, including the prior.
    """
    Sigma_hist = np.asarray(Sigma_hist)
    dets = np.linalg.det(Sigma_hist)
    norms = np.array([np.linalg.norm(S, 2) for S in Sigma_hist])
    n_stage = np.arange(len(Sigma_hist))
    plt.figure()
    plt.subplot(2, 1, 1)
    plt.plot(n_stage, dets, marker='o')
    plt.ylabel(r'$\det(\Sigma_k)$')
    plt.grid(True)
    plt.subplot(2, 1, 2)
    plt.plot(n_stage, norms, marker='o', color='orange')
    plt.xlabel('Number of completed experiments')
    plt.ylabel(r'$\|\Sigma_k\|_2$')
    plt.grid(True)
    plt.tight_layout()


def plot_representative_reward_modes(soed, total_rewards, use_clean=True, mode_ranges=None):
    """
    Plots the representative trajectories of the reward modes.
    Parameters
    -----------
    soed: Your trained SOED object containing rewards_hist.
    total_rewards: Total reward per trajectory.
    use_clean : bool
                True uses clean designs
                False uses noisy designs
    mode_ranges : reward intervals for each reward mode
    returns the trajectory number for each representative trajectory.
    """
    if use_clean:
        D_all = soed.dcs_hist
        title_prefix = "Clean policy"
    else:
        D_all = soed.ds_hist
        title_prefix = "Noisy policy"
    total_rewards = np.asarray(total_rewards)
    if mode_ranges is None:
        mode_ranges, _ = detect_reward_modes(total_rewards)
    n_traj, n_stage, n_design = D_all.shape
    assert n_design == 2, "Expected 2D design"
    colors = plt.cm.viridis(np.linspace(0, 1, n_stage))
    representative_idx = []
    for low, high in mode_ranges:
        idx = np.where((total_rewards >= low) & (total_rewards <= high))[0]
        if len(idx) == 0:
            raise ValueError(f"No trajectories found in reward interval " f"[{low}, {high}]")
        mode_center = np.median(total_rewards[idx])
        rep = idx[np.argmin(np.abs(total_rewards[idx] - mode_center) ) ]
        representative_idx.append(rep)

    # Design-space limits
    x_min, x_max = soed.design_bounds[0]
    y_min, y_max = soed.design_bounds[1]
    pad = 0.15

    # Separate figure for each reward mode
    for mode, idx in enumerate(representative_idx):
        fig, ax = plt.subplots(figsize=(6, 6))
        D = D_all[idx]

        # Connect experiments
        ax.plot(D[:, 0], D[:, 1], color="gray", lw=1.5, alpha=0.7, zorder=1)

        # Individual experiments
        for k, ((d1, d2), c) in enumerate(zip(D, colors)):
            ax.scatter(d1, d2, color=c, s=100, zorder=3, label=f"Exp {k+1}")
            ax.annotate(
                str(k + 1),
                (d1, d2),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=10
            )
        low, high = mode_ranges[mode]
        ax.set_title(f"{title_prefix}: Mode {mode+1}\n" f"Reward = {total_rewards[idx]:.3f}")
        ax.set_xlim(x_min - pad, x_max + pad)
        ax.set_ylim(y_min - pad, y_max + pad)
        ax.set_xlabel(r"$d_1$")
        ax.set_ylabel(r"$d_2$")
        ax.grid(ls="--", alpha=0.4)
        ax.legend(loc="best")

        # Keep design-space geometry undistorted
        ax.set_aspect("equal", adjustable="box")
        plt.tight_layout()

        # Diagnostic output
        print(f"Mode {mode+1}: " f"trajectory {idx}, " f"reward = {total_rewards[idx]:.4f}")
        print(D)
        print()
    return representative_idx


def plot_learning_sequences(soed, corner_tol=0.15):
    """

    soed: Your trained SOED object containing rewards_hist.
    corner_tol: the maximum allowed distance from the top-right corner
    returns: For update levels <10, plots a sequence of experiments based on the average
            design points of all trajectories.
            Otherwise plots a sequence of experiments based on the average design points of all trajectories
            where the third experiment is placed within corner_tol of the top-right corner.
    """
    H = soed.learning_history

    # Explicit update levels to display
    update_levels = [1, 2, 4, 6, 8, 10, 20, 30, 40, 60, 80, 100]

    # Keep only updates that exist in learning_history
    available_updates = {h["update"]: h for h in H}
    update_levels = [u for u in update_levels if u in available_updates]
    fig, ax = plt.subplots(figsize=(8, 8))
    colors = plt.cm.viridis(np.linspace(0, 1, len(update_levels)))

    # Top-right corner
    d1_max = soed.design_bounds[0][1]
    d2_max = soed.design_bounds[1][1]
    for c, i in zip(colors, update_levels):

        # Shape: (n_traj, n_stage, 2)
        D_all = available_updates[i]["dcs_hist"]

        # Update 1:
        # No restriction on experiment placement
        if i < 10:

            # Choose actual trajectory closest to mean sequence
            center = D_all.mean(axis=0)
            distances = np.sum((D_all - center) ** 2, axis=(1, 2))
            representative = D_all[np.argmin(distances)]
            print(f"Update {i}: unrestricted representative trajectory")

        # Other updates:
        # Require Exp 3 near top-right corner
        else:
            mask = (
                (D_all[:, 2, 0] >= d1_max - corner_tol) &
                (D_all[:, 2, 1] >= d2_max - corner_tol)
            )
            D_selected = D_all[mask]
            if len(D_selected) == 0:
                print(f"Update {i}: no trajectories with " f"Exp 3 near top-right corner")
                continue

            # Center of selected trajectories
            center = D_selected.mean(axis=0)

            # Choose actual trajectory closest to center
            distances = np.sum((D_selected - center) ** 2, axis=(1, 2))
            representative = D_selected[np.argmin(distances)]
            print(
                f"Update {i}: "
                f"{len(D_selected)}/{len(D_all)} trajectories "
                f"have Exp 3 near top-right"
            )

        # Plot representative trajectory
        ax.plot(
            representative[:, 0],
            representative[:, 1],
            "-o",
            color=c,
            alpha=0.9,
            label=f"Update {i}"
        )

        # Annotate experiment numbers
        for k, (d1, d2) in enumerate(representative):
            ax.annotate(
                str(k + 1),
                (d1, d2),
                xytext=(5, 5),
                textcoords="offset points",
                color=c,
                fontsize=9
            )
    ax.set_xlabel(r"$d_1$")
    ax.set_ylabel(r"$d_2$")
    ax.set_title("Evolution of learned experiment sequence")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.grid(ls="--")
    pad = 0.15
    ax.set_xlim(soed.design_bounds[0][0] - pad, soed.design_bounds[0][1] + pad)
    ax.set_ylim(soed.design_bounds[1][0] - pad, soed.design_bounds[1][1] + pad)
    plt.tight_layout()


def plot_low_reward_trajectories(soed, total_rewards, reward_range=(1.2, 1.4), use_clean=True):
    """
    Plot all trajectories belonging to a specified low-reward interval.
    Each trajectory is connected by a gray line.
    Experiment points are colored according to stage.
    """
    if use_clean:
        D_all = soed.dcs_hist
        title_prefix = "Clean policy"
    else:
        D_all = soed.ds_hist
        title_prefix = "Noisy policy"
    total_rewards = np.asarray(total_rewards)
    low, high = reward_range

    # Find all trajectories in the low-reward mode
    idx = np.where((total_rewards >= low) & (total_rewards <= high))[0]
    print(f"Number of trajectories: {len(idx)}")
    print(f"Trajectory indices: {idx}")
    if len(idx) == 0:
        raise ValueError(f"No trajectories found in reward interval [{low}, {high}]")
    n_stage = D_all.shape[1]
    colors = plt.cm.viridis(np.linspace(0, 1, n_stage))
    fig, ax = plt.subplots(figsize=(7, 6))

    # Plot every low-reward trajectory
    for trajectory_idx in idx:
        D = D_all[trajectory_idx]

        # Connect experiments belonging to same trajectory
        ax.plot(D[:, 0], D[:, 1], color="gray", alpha=0.30, lw=1)

        # Plot each experiment
        for k, ((d1, d2), c) in enumerate(zip(D, colors)):
            ax.scatter(d1, d2, color=c, s=50, alpha=0.7, zorder=3)

    # Legend -- one entry per experiment
    for k, c in enumerate(colors):
        ax.scatter([], [], color=c, s=60, label=f"Exp {k+1}")

    # design bounds
    x_min, x_max = soed.design_bounds[0]
    y_min, y_max = soed.design_bounds[1]
    pad = 0.15
    ax.set_xlim(x_min - pad, x_max + pad)
    ax.set_ylim(y_min - pad, y_max + pad)
    ax.set_xlabel(r"$d_1$", fontsize=12)
    ax.set_ylabel(r"$d_2$", fontsize=12)
    ax.set_title(
        f"{title_prefix}: low-reward trajectories\n"
        f"{low:.3f} ≤ reward ≤ {high:.3f}  "
        f"(n = {len(idx)})"
    )
    ax.grid(ls="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    return idx


def plot_y1_y2_by_d3_choice(soed, corner_tol=0.15):
    """
    Plots how the placement of the third experiment is influenced by the first two observations of the sequence.
    soed: Object containing designs and observations.
    corner_tol: Maximum distance from corner considered "near" the corner.
    """
    Y = soed.ys_hist[:, :, 0]
    D = soed.dcs_hist
    d1_max = soed.design_bounds[0][1]
    d2_max = soed.design_bounds[1][1]
    d2_min = soed.design_bounds[1][0]

    # Exp 3 near (2,2)
    upper_right = (
        (np.abs(D[:, 2, 0] - d1_max) <= corner_tol) &
        (np.abs(D[:, 2, 1] - d2_max) <= corner_tol)
    )

    # Exp 3 near (2,-2)
    lower_right = (
        (np.abs(D[:, 2, 0] - d1_max) <= corner_tol) &
        (np.abs(D[:, 2, 1] - d2_min) <= corner_tol)
    )

    # Exp 3 elsewhere
    elsewhere = (~upper_right & ~lower_right)

    # Plot
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(
        Y[elsewhere, 0],
        Y[elsewhere, 1],
        s=20,
        alpha=0.3,
        color="red",
        label=f"Exp 3 elsewhere (n={np.sum(elsewhere)})"
    )
    ax.scatter(
        Y[lower_right, 0],
        Y[lower_right, 1],
        s=25,
        alpha=0.5,
        color="green",
        label=f"Exp 3 near (2,-2) (n={np.sum(lower_right)})"
    )
    ax.scatter(
        Y[upper_right, 0],
        Y[upper_right, 1],
        s=30,
        alpha=0.6,
        color="blue",
        label=f"Exp 3 near (2,2) (n={np.sum(upper_right)})"
    )
    ax.set_xlabel(r"$y_1$")
    ax.set_ylabel(r"$y_2$")
    ax.set_title(r"Early observations and the policy's Exp 3 choice")
    ax.grid(ls="--", alpha=0.3)
    ax.legend()
    plt.tight_layout()

    # Print statistics
    n_total = len(D)
    print("\nExperiment 3 choices")
    print("-" * 45)
    for name, mask in [
        ("Near (2,2)", upper_right),
        ("Near (2,-2)", lower_right),
        ("Elsewhere", elsewhere)
    ]:
        n = np.sum(mask)
        percentage = 100 * n / n_total if n_total > 0 else 0
        print(f"{name:15s}: " f"{n:5d} ({percentage:5.1f}%)")
    return {"upper_right": upper_right, "lower_right": lower_right, "elsewhere": elsewhere}


def plot_training_curve(soed, assessment_reward=None):
    updates = np.array([h["update"] for h in soed.learning_history])
    rewards = np.array([h["mean_reward"] for h in soed.learning_history])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(updates, rewards, "-o", markersize=4, linewidth=1.5, label="Training reward")

    # Final assessment after training
    if assessment_reward is not None:
        ax.axhline(assessment_reward, linestyle="--", linewidth=1.5, label="Assessment reward")
    ax.set_xlabel("Update Level")
    ax.set_ylabel("Average Total Reward")
    ax.set_title("PG-sOED Training Curve")
    ax.grid(alpha=0.4)
    ax.legend()
    plt.tight_layout()


def plot_design_space(soed):
    """
    Plots the design space, coloring the penalized region.
    """
    # Design bounds
    x_min, x_max = soed.design_bounds[0]
    y_min, y_max = soed.design_bounds[1]

    # Constraint: d2 <= d1 + 2.5
    x = np.linspace(x_min, x_max, 500)
    boundary = x + 2.5
    fig, ax = plt.subplots(figsize=(7, 7))

    # Feasible design region
    ax.fill_between(
        x,
        y_min,
        np.minimum(boundary, y_max),
        color="lightblue",
        alpha=0.5,
        label="Cost-free region"
    )

    # Excluded region
    ax.fill_between(
        x,
        boundary,
        y_max,
        where=(boundary < y_max),
        color="lightcoral",
        alpha=0.6,
        label="Penalized region"
    )

    # Constraint boundary
    ax.plot(x, boundary, color="red", linestyle="--", linewidth=2, label=r"$d_2=d_1+2.5$")

    # Original square boundary
    ax.plot(
        [x_min, x_max, x_max, x_min, x_min],
        [y_min, y_min, y_max, y_max, y_min],
        color="black",
        linewidth=1.5
    )

    # Plot settings
    ax.set_xlim(x_min - 0.2, x_max + 0.2)
    ax.set_ylim(y_min - 0.2, y_max + 0.2)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$d_1$", fontsize=13)
    ax.set_ylabel(r"$d_2$", fontsize=13)
    ax.set_title("Design space with experimental cost", fontsize=14)
    ax.grid(linestyle="--", alpha=0.3)
    ax.legend()
    plt.tight_layout()


def plot_design_sequence(design_seq):
    """
    Plots a sequence of experiments based on design_seq which contains the location of each experiment.
    """
    fig, ax = plt.subplots(figsize=(7, 7))

    # Design space bounds
    x_min, x_max = -2, 2
    y_min, y_max = -2, 2

    # Constraint: d2 <= d1 + 2.5
    x = np.linspace(x_min, x_max, 500)
    boundary = x + 2.5

    # Feasible region
    ax.fill_between(
        x,
        y_min,
        np.minimum(boundary, y_max),
        color="lightblue",
        alpha=0.4,
        label="Feasible design space"
    )

    # Excluded region
    ax.fill_between(
        x,
        boundary,
        y_max,
        where=(boundary < y_max),
        color="lightcoral",
        alpha=0.5,
        label="Excluded region"
    )

    # Constraint boundary
    ax.plot(x, boundary, "r--", lw=1.5)

    # Experiment colors
    colors = plt.cm.viridis(np.linspace(0, 1, len(design_seq)))

    # Connect experiments in sequence
    ax.plot(design_seq[:, 0], design_seq[:, 1], color="gray", lw=1.5, alpha=0.7, zorder=2)

    # Plot individual experiments
    for k, ((d1, d2), color) in enumerate(zip(design_seq, colors)):
        ax.scatter(d1, d2, color=color, s=120, zorder=3, label=f"Exp {k+1}")
        ax.annotate(str(k+1), (d1, d2), xytext=(7, 7), textcoords="offset points", fontsize=11)

    # Original square boundary
    ax.plot(
        [x_min, x_max, x_max, x_min, x_min],
        [y_min, y_min, y_max, y_max, y_min],
        color="black",
        lw=1.5
    )
    ax.set_xlim(x_min - 0.2, x_max + 0.2)
    ax.set_ylim(y_min - 0.2, y_max + 0.2)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$d_1$", fontsize=13)
    ax.set_ylabel(r"$d_2$", fontsize=13)
    ax.set_title("Experiment placement in constrained design space")
    ax.grid(ls="--", alpha=0.3)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()


def detect_reward_modes(
    total_rewards,
    bins=200,
    smooth_sigma=0.5,
    half_width=0.04,
    min_peak_distance=0.08
):
    """
    Detects which intervals of the reward histogram contains most trajectories.
    """
    total_rewards = np.asarray(total_rewards)

    # Histogram
    counts, edges = np.histogram(total_rewards, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    smooth_counts = gaussian_filter1d(counts.astype(float), sigma=smooth_sigma)

    # Detect all local maxima
    peaks, _ = find_peaks(smooth_counts, distance=2)
    print("\nAll detected peaks:")
    for p in peaks:
        print(f"reward = {centers[p]:.4f}, " f"height = {smooth_counts[p]:.1f}")

    # Select the 3 strongest separated peaks

    # Sort peaks by height, highest first
    sorted_peaks = peaks[np.argsort(smooth_counts[peaks])[::-1]]
    selected_peaks = []
    for p in sorted_peaks:

        # Only accept peaks sufficiently far
        # from already selected peaks
        if all(abs(centers[p] - centers[q]) >= min_peak_distance for q in selected_peaks):
            selected_peaks.append(p)
        if len(selected_peaks) == 3:
            break
    if len(selected_peaks) < 3:
        raise ValueError("Fewer than 3 sufficiently separated peaks detected.")

    # Sort selected peaks by reward
    selected_peaks = np.array(sorted(selected_peaks))
    peak_rewards = tuple(centers[selected_peaks])

    # Construct mode ranges
    mode_ranges = tuple(
        (max(total_rewards.min(), peak - half_width), min(total_rewards.max(), peak + half_width))
        for peak in peak_rewards
    )

    # Diagnostics
    print("\nSelected peaks:")
    print(f"Low:    {peak_rewards[0]:.4f}")
    print(f"Middle: {peak_rewards[1]:.4f}")
    print(f"High:   {peak_rewards[2]:.4f}")
    print("\nMode ranges:")
    for i, (low, high) in enumerate(mode_ranges, 1):
        print(f"Mode {i}: " f"[{low:.4f}, {high:.4f}]")
    return mode_ranges, peak_rewards



def plot_representative_eigenvalues(soed, trajectory_indices, save_path=None):
    """
    Compare the posterior covariance eigenvalues of the
    representative low-, intermediate- and high-reward
    trajectories.
    Assumes a linear observation model, prior covariance
    9 * I and observation noise variance 1.
    """
    labels = ["Low reward", "Intermediate reward", "High reward"]
    prior_cov = 9 * np.eye(3)
    prior_precision = np.linalg.inv(prior_cov)
    eigenvalues = []
    for idx, label in zip(trajectory_indices, labels):

        # Experimental design sequence
        designs = soed.dcs_hist[idx]

        # Design matrix for the first-order model
        X = np.column_stack((np.ones(len(designs)), designs))

        # Posterior covariance matrix
        posterior_cov = np.linalg.inv(prior_precision + X.T @ X)

        # Eigenvalues in ascending order
        eigvals = np.linalg.eigvalsh(posterior_cov)
        eigenvalues.append(eigvals)

        # Information gain
        IG = 0.5 * np.log(9 / eigvals[-1])
        print(f"\n{label} (trajectory {idx})")
        print(f"Eigenvalues: {eigvals}")
        print(f"Information gain: {IG:.6f}")
    eigenvalues = np.asarray(eigenvalues)

    # Plot
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(labels))
    width = 0.23
    eigenvalue_labels = [
        r"$\lambda_{\min}(\Sigma_4)$",
        r"$\lambda_2(\Sigma_4)$",
        r"$\lambda_{\max}(\Sigma_4)$"
    ]
    colors = ["#9CA3AF", "#6489BB", "#D97706"]
    for i in range(3):
        bars = ax.bar(
            x + (i - 1) * width,
            eigenvalues[:, i],
            width,
            label=eigenvalue_labels[i],
            color=colors[i],
            edgecolor="black",
            linewidth=0.5
        )
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Eigenvalue", fontsize=12)
    ax.set_ylim(0, 1.15 * np.max(eigenvalues))
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")


def analyse_observation_conditions(soed, total_rewards, mode_ranges, tolerance=0.4):
    Y = soed.ys_hist[:, :, 0]
    D = soed.ds_hist
    total_rewards = np.asarray(total_rewards).reshape(-1)

    # Observation conditions
    observation_conditions = ((Y[:, 1] <= 2) & (Y[:, 2] <= -5))

    # Third experiment near (2, 2)
    near_upper_right = (np.linalg.norm(D[:, 2, :] - np.array([2, 2]), axis=1) <= tolerance )

    # Fourth experiment near (2, 2)
    fourth_upper_right = (np.linalg.norm(D[:, 3, :] - np.array([2, 2]), axis=1) <= tolerance )

    # Combined conditions
    combined = (observation_conditions & near_upper_right)
    repeated = combined & fourth_upper_right
    print("\n--- Combined conditions ---")
    print("Both observation conditions:", np.sum(observation_conditions))
    print("Third experiment near (2,2):", np.sum(near_upper_right))
    print("Both observation conditions and " "third experiment near (2,2):", np.sum(combined))
    print("Fourth experiment also near (2,2):", np.sum(repeated))
    if np.sum(combined) > 0:
        print(
            "Percentage repeating upper-right corner:",
            f"{100 * np.sum(repeated) / max(1, np.sum(combined)):.2f}%"
        )
    labels = ["Low reward", "Intermediate reward", "High reward"]
    for label, (low, high) in zip(labels, mode_ranges):
        mask = ((total_rewards >= low) & (total_rewards <= high))
        n = np.sum(mask)
        n_combined = np.sum(mask & combined)
        n_repeated = np.sum(mask & repeated)
        print(f"\n--- {label} ---")
        print(f"Total trajectories: {n}")
        print(f"Satisfying combined conditions: " f"{n_combined}/{n}")
        print(f"Also repeating upper-right corner: " f"{n_repeated}")
        if np.sum(combined) > 0:
            print(f"Proportion of combined group: " f"{100*n_combined/np.sum(combined):.2f}%")

    # Third experiment near (2,2), but the
    # observation conditions are not both satisfied
    remaining = (near_upper_right & ~observation_conditions)
    remaining_repeated = (remaining & fourth_upper_right)
    n_remaining = np.sum(remaining)
    n_remaining_repeated = np.sum(remaining_repeated)
    print("\n--- Comparison of repeated placements ---")
    print(
        f"Observation conditions satisfied: "
        f"{np.sum(repeated)}/{np.sum(combined)} "
        f"({100 * np.sum(repeated) / max(1, np.sum(combined)):.2f}%)"
    )
    print(
        f"Observation conditions not both satisfied: "
        f"{n_remaining_repeated}/{n_remaining} "
        f"({100 * n_remaining_repeated / max(1, n_remaining):.2f}%)"
    )

# -------------------------------
# Main runner
# -------------------------------
def run():
    start_time = time.time()

    # --------------------------------------------------
    # Training and assessment
    # --------------------------------------------------
    soed = create_experiment()

    actor_optimizer, critic_optimizer = setup_optimizers(soed)
    soed.vectorized_reward_fun = vectorized_reward_fun

    train_experiment(soed, actor_optimizer, critic_optimizer)

    print("\nForward model evaluations:", count)

    avg_reward = assess_experiment(soed)

    # --------------------------------------------------
    # Posterior analysis
    # --------------------------------------------------
    d_hist = soed.ds_hist[0]
    y_hist = soed.ys_hist[0]

    belief = soed.get_xb(d_hist, y_hist)

    Sigma_hist = np.asarray(belief.Sigma_hist)

    norms = np.linalg.norm(Sigma_hist, ord=2, axis=(-2, -1))
    eigvals = np.linalg.eigvalsh(Sigma_hist)

    print("\nHistory of experiment points:")
    print(d_hist)

    print("\nHistory of covariance matrices:")
    print(Sigma_hist)

    print("\nOperator norms of covariance matrices:")
    print(norms)

    print("\nEigenvalues of covariance matrices:")
    print(eigvals)

    print("\nPosterior mean:")
    print(belief.mu)

    print("\nPosterior covariance:")
    print(belief.Sigma)

    # --------------------------------------------------
    # Reward distribution and mode analysis
    # --------------------------------------------------
    total_rewards = soed.rewards_hist.sum(axis=1)

    mode_ranges, peak_rewards = detect_reward_modes(total_rewards)

    print("\nDetected reward modes:")

    for name, peak, bounds in zip(
        ["Low", "Middle", "High"],
        peak_rewards,
        mode_ranges
    ):
        low, high = bounds

        mask = (
            (total_rewards >= low) &
            (total_rewards <= high)
        )

        Y = soed.ys_hist[mask, :, 0]

        print(f"\n{name} reward mode")
        print(f"Peak reward: {peak:.6f}")
        print(f"Reward range: ({low:.6f}, {high:.6f})")
        print(f"Number of trajectories: {len(Y)}")

        if len(Y) == 0:
            continue

        for k in range(soed.n_stage):
            print(
                f"Exp {k + 1}: "
                f"mean = {np.mean(Y[:, k]):.3f}, "
                f"median = {np.median(Y[:, k]):.3f}, "
                f"std = {np.std(Y[:, k]):.3f}"
            )

    # --------------------------------------------------
    # Experimental costs and low-reward trajectories
    # --------------------------------------------------
    D = soed.dcs_hist

    violations = D[:, :, 1] > D[:, :, 0] + 2.5

    print("\nExperimental costs:")
    print(
        "Fraction of experiments in penalized region:",
        violations.mean()
    )
    print(
        "Fraction of trajectories with at least one violation:",
        violations.any(axis=1).mean()
    )

    low, high = mode_ranges[0]

    low_reward = (
        (total_rewards >= low) &
        (total_rewards <= high)
    )

    # Repeated experiments near (2, 2)
    tol = 0.238

    repeat_corner = np.all(
        D[:, 2:4, :] >= 2 - tol,
        axis=(1, 2)
    )

    print("\nLow-reward trajectory analysis:")
    print("Low-reward trajectories:", low_reward.sum())
    print("Repeated (2,2):", repeat_corner.sum())
    print("Both conditions:", (low_reward & repeat_corner).sum())
    print(
        "Low reward without repeating:",
        (low_reward & ~repeat_corner).sum()
    )
    print(
        "Repeated (2,2) without low reward:",
        (repeat_corner & ~low_reward).sum()
    )

    # Observation-dependent behavior
    analyse_observation_conditions(
        soed,
        total_rewards,
        mode_ranges,
        tolerance=0.4
    )

    # --------------------------------------------------
    # Batch design comparison
    # --------------------------------------------------
    kl_2k, _, SigmaN, design_2k = evaluate_batch_design(
        design_bounds,
        prior_info
    )

    print("\n--- BATCH DESIGN ---")

    print("Design points:")
    print(design_2k)

    print("\nExpected reward:", kl_2k)

    print("\nPosterior covariance:")
    print(SigmaN)

    # --------------------------------------------------
    # Runtime
    # --------------------------------------------------
    elapsed = time.time() - start_time

    print(f"\nTotal runtime: {elapsed:.2f} seconds")

    # --------------------------------------------------
    # Thesis figures
    # --------------------------------------------------
    plot_design_space(soed)

    plot_design_sequence(design_2k)

    plot_reward_histogram(soed)

    plot_training_curve(
        soed,
        assessment_reward=avg_reward
    )

    plot_learning_sequences(
        soed,
        corner_tol=0.25
    )

    plot_covariance_statistics(Sigma_hist)

    plot_3d_confidence_ellipsoids(
        belief.mu_hist,
        Sigma_hist
    )

    representative_indices = plot_representative_reward_modes(
        soed,
        total_rewards,
        use_clean=True,
        mode_ranges=mode_ranges
    )

    plot_representative_eigenvalues(soed, representative_indices)

    plot_low_reward_trajectories(
        soed,
        total_rewards,
        reward_range=mode_ranges[0],
        use_clean=True
    )

    plot_y1_y2_by_d3_choice(
        soed,
        corner_tol=0.25
    )

    plt.show()

    return avg_reward

if __name__ == "__main__":
    run()