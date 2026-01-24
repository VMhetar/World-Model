import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# ======================================================
# Environment Wrapper (Partial Observability)
# ======================================================
class PartialObsPendulum(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._obs(obs), reward, terminated, truncated, info

    def _obs(self, obs):
        cos_t, sin_t, _ = obs
        return np.array([cos_t, sin_t], dtype=np.float32)


# ======================================================
# Encoder
# ======================================================
class Encoder(nn.Module):
    def __init__(self, obs_dim=2, z_dim=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 32),
            nn.ReLU(),
            nn.Linear(32, z_dim)
        )

    def forward(self, x):
        return self.net(x)


# ======================================================
# World Model
# ======================================================
class WorldModel(nn.Module):
    def __init__(self, z_dim=8, action_dim=1, hidden_dim=32):
        super().__init__()
        self.rnn = nn.LSTMCell(z_dim + action_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, z_dim)

    def forward(self, z, a, h, c):
        x = torch.cat([z, a], dim=-1)
        h_next, c_next = self.rnn(x, (h, c))
        z_next = self.fc(h_next)
        return z_next, h_next, c_next


# ======================================================
# Setup
# ======================================================
env = PartialObsPendulum(gym.make("Pendulum-v1"))

obs_dim = 2
z_dim = 8
hidden_dim = 32
action_dim = 1
train_steps = 1000

encoder = Encoder(obs_dim, z_dim)
world_model = WorldModel(z_dim, action_dim, hidden_dim)

optimizer = torch.optim.Adam(
    list(encoder.parameters()) + list(world_model.parameters()),
    lr=1e-3
)


# ======================================================
# Phase 1 — Train World Model (MEMORY ENABLED)
# ======================================================
obs, _ = env.reset()
h = torch.zeros(1, hidden_dim)
c = torch.zeros(1, hidden_dim)

for t in range(train_steps):
    # sample random action
    a_np = env.action_space.sample()
    a = torch.tensor(a_np, dtype=torch.float32).unsqueeze(0)

    # step env
    next_obs, _, _, _, _ = env.step(a_np)

    # tensors
    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
    next_obs_t = torch.tensor(next_obs, dtype=torch.float32).unsqueeze(0)

    # encode
    z = encoder(obs_t)
    z_next = encoder(next_obs_t).detach()

    # predict
    z_pred, h, c = world_model(z, a, h, c)

    # truncate BPTT
    h = h.detach()
    c = c.detach()

    # loss
    loss = F.mse_loss(z_pred, z_next)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    obs = next_obs

    if t % 100 == 0:
        print(f"Training step {t} | Loss: {loss.item():.6f}")


# ======================================================
# Phase 2 — Collect Latents for Visualization (NO TRAINING)
# ======================================================
latents = []
memories = []
velocities = []

obs, _ = env.reset()
h = torch.zeros(1, hidden_dim)
c = torch.zeros(1, hidden_dim)

for t in range(300):
    a_np = env.action_space.sample()
    a = torch.tensor(a_np, dtype=torch.float32).unsqueeze(0)

    # true hidden velocity (for coloring)
    theta_dot = env.env.unwrapped.state[1]

    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
    z = encoder(obs_t)

    _, h, c = world_model(z, a, h, c)

    latents.append(z.detach().numpy()[0])
    memories.append(h.detach().numpy()[0])
    velocities.append(theta_dot)

    obs, _, _, _, _ = env.step(a_np)

env.close()


# ======================================================
# Phase 3 — PCA + Plot (Latent Logic)
# ======================================================
latents = np.array(latents)
memories = np.array(memories)
velocities = np.array(velocities)

z_pca = PCA(n_components=2).fit_transform(latents)
h_pca = PCA(n_components=2).fit_transform(memories)

plt.figure(figsize=(6, 5))
plt.scatter(z_pca[:, 0], z_pca[:, 1], c=velocities, cmap="coolwarm", s=10)
plt.colorbar(label="Angular Velocity")
plt.title("Latent z (observation embedding)")
plt.show()

plt.figure(figsize=(6, 5))
plt.scatter(h_pca[:, 0], h_pca[:, 1], c=velocities, cmap="coolwarm", s=10)
plt.colorbar(label="Angular Velocity")
plt.title("Memory h (belief state)")
plt.show()
