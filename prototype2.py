import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
        self.fc = nn.Linear(hidden_dim, z_dim)

    def forward(self, z, a, h, c):
        x = torch.cat([z, a], dim=-1)
        h_next, c_next = self.rnn(x, (h, c))
        z_next = self.fc(h_next)
        return z_next, h_next, c_next

class Controller(nn.Module):
    def __init__(self, z_dim, h_dim, action_dim=1):
        super().__init__()
        self.fc = nn.Linear(z_dim + h_dim, action_dim)

    def forward(self, z, h):
        x = torch.cat([z, h], dim=-1)
        return torch.tanh(self.fc(x))  # keep action in [-1, 1]

env = PartialObsPendulum(gym.make("Pendulum-v1"))

obs_dim = 2
z_dim = 8
hidden_dim = 32
action_dim = 1

encoder = Encoder(obs_dim, z_dim)
world_model = WorldModel(z_dim, action_dim, hidden_dim)

wm_optimizer = torch.optim.Adam(
    list(encoder.parameters()) + list(world_model.parameters()),
    lr=1e-3
)

print("\nTraining world model...\n")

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
    z_next = encoder(next_obs_t).detach()

    z_pred, h, c = world_model(z, a, h, c)

    h = h.detach()
    c = c.detach()

    loss = F.mse_loss(z_pred, z_next)

    wm_optimizer.zero_grad()
    loss.backward()
    wm_optimizer.step()

    obs = next_obs

    if step % 100 == 0:
        print(f"World model step {step} | loss {loss.item():.4f}")

for p in encoder.parameters():
    p.requires_grad = False

for p in world_model.parameters():
    p.requires_grad = False

print("\nTraining controller...\n")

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

    z_pred, h_next, c_next = world_model(z, action, h, c)

    h = h_next.detach()
    c = c_next.detach()

    loss = torch.mean(z_pred ** 2)

    ctrl_optimizer.zero_grad()
    loss.backward()
    ctrl_optimizer.step()

    obs, _, _, _, _ = env.step(action.detach().numpy()[0])

    if step % 100 == 0:
        print(f"Controller step {step} | loss {loss.item():.4f}")

print("\nDream-only rollout...\n")

obs, _ = env.reset()

# initial belief
h = torch.zeros(1, hidden_dim)
c = torch.zeros(1, hidden_dim)

obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
with torch.no_grad():
    z = encoder(obs_t)

dream_steps = 30

for t in range(dream_steps):
    action = controller(z, h)

    with torch.no_grad():
        z_next, h, c = world_model(z, action, h, c)

    print(
        f"Dream step {t:02d} | "
        f"action {action.item():+.3f} | "
        f"latent norm {z.norm().item():.3f}"
    )

    z = z_next

env.close()
