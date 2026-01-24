import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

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

class WorldModel(nn.Module):
    def __init__(self, z_dim=8, action_dim=1, hidden_dim=32):
        super().__init__()
        self.rnn = nn.LSTMCell(z_dim + action_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, z_dim)
        self.fc_logvar = nn.Linear(hidden_dim, z_dim)

    def forward(self, z, a, h, c):
        x = torch.cat([z, a], dim=-1)
        h_next, c_next = self.rnn(x, (h, c))

        mu = self.fc_mu(h_next)
        logvar = self.fc_logvar(h_next).clamp(-6, 2) 

        return mu, logvar, h_next, c_next

    def sample(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

class Controller(nn.Module):
    def __init__(self, z_dim, h_dim):
        super().__init__()
        self.fc = nn.Linear(z_dim + h_dim, 1)

    def forward(self, z, h):
        x = torch.cat([z, h], dim=-1)
        return torch.tanh(self.fc(x))

env = PartialObsPendulum(gym.make("Pendulum-v1"))

z_dim = 8
hidden_dim = 32

encoder = Encoder(2, z_dim)
world_model = WorldModel(z_dim, 1, hidden_dim)

wm_optimizer = torch.optim.Adam(
    list(encoder.parameters()) + list(world_model.parameters()),
    lr=1e-3
)

print("\nTraining probabilistic world model...\n")

obs, _ = env.reset()
h = torch.zeros(1, hidden_dim)
c = torch.zeros(1, hidden_dim)

for step in range(1000):
    a_np = env.action_space.sample()
    a = torch.tensor(a_np, dtype=torch.float32).unsqueeze(0)

    next_obs, _, _, _, _ = env.step(a_np)

    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
    next_obs_t = torch.tensor(next_obs, dtype=torch.float32).unsqueeze(0)

    z = encoder(obs_t)
    z_target = encoder(next_obs_t).detach()

    mu, logvar, h, c = world_model(z, a, h, c)

    h = h.detach()
    c = c.detach()

    nll = 0.5 * (
        ((z_target - mu) ** 2) / logvar.exp()
        + logvar
        + math.log(2 * math.pi)
    ).mean()

    wm_optimizer.zero_grad()
    nll.backward()
    wm_optimizer.step()

    obs = next_obs

    if step % 100 == 0:
        print(f"World model step {step} | NLL {nll.item():.4f}")

for p in encoder.parameters():
    p.requires_grad = False
for p in world_model.parameters():
    p.requires_grad = False

encoder.eval()
world_model.eval()

print("\nTraining controller with uncertainty...\n")

controller = Controller(z_dim, hidden_dim)
ctrl_optimizer = torch.optim.Adam(controller.parameters(), lr=1e-3)

obs, _ = env.reset()
h = torch.zeros(1, hidden_dim)
c = torch.zeros(1, hidden_dim)

for step in range(1000):
    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        z = encoder(obs_t)

    action = controller(z, h)

    mu, logvar, h, c = world_model(z, action, h, c)
    h = h.detach()
    c = c.detach()

    loss = (
        mu.pow(2).mean()         
        + 0.1 * logvar.exp().mean() 
    )

    ctrl_optimizer.zero_grad()
    loss.backward()
    ctrl_optimizer.step()

    obs, _, _, _, _ = env.step(action.detach().numpy()[0])

    if step % 100 == 0:
        print(f"Controller step {step} | loss {loss.item():.4f}")

print("\nDream-only rollout with uncertainty...\n")

obs, _ = env.reset()
h = torch.zeros(1, hidden_dim)
c = torch.zeros(1, hidden_dim)

with torch.no_grad():
    z = encoder(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))

for t in range(30):
    action = controller(z, h)
    mu, logvar, h, c = world_model(z, action, h, c)
    z = world_model.sample(mu, logvar)

    print(
        f"Dream {t:02d} | "
        f"action {action.item():+.3f} | "
        f"latent norm {z.norm().item():.3f} | "
        f"uncertainty {logvar.exp().mean().item():.3f}"
    )

env.close()
