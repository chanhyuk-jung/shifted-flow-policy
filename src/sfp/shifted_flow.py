import torch
from torch import nn


class RollingFlow(nn.Module):
    def __init__(self, window_size, num_features):
        super().__init__()

        self.window_size = window_size
        self.num_features = num_features

        self.register_buffer("k", torch.arange(window_size))

        timesteps = torch.linspace(0, 1.0, window_size + 1)
        timesteps = self.reparam(timesteps)
        self.register_buffer("t", timesteps)

    def init(self, batch_size, vf, cond):
        x_0 = torch.randn(batch_size, self.window_size, self.num_features).to(
            cond.device
        )
        timesteps = self.t[:, None].repeat(1, cond.shape[0], 1)

        for i in range(self.window_size):
            x_0 = (
                x_0
                + vf(x_0, timesteps[i], cond)
                * (timesteps[i + 1] - timesteps[i])[..., None]
            )

        x_0, x_t = self.shift_window(x_0)
        return x_0, x_t

    def shift_window(self, x_t):
        x_1 = x_t[:, 0]
        x_0 = torch.randn_like(x_1)
        x_t = torch.cat([x_t[:, 1:], x_0[:, None]], dim=1)
        return x_1, x_t

    def step(self, vf, x_t, cond):
        timesteps = self.t[:, None].repeat(1, cond.shape[0], 1)

        x_t = (
            x_t
            + vf(x_t, timesteps[-2], cond) * (timesteps[-1] - timesteps[-2])[..., None]
        )

        x_0, x_t = self.shift_window(x_t)
        return x_0, x_t

    def reparam(self, t):
        return (
            t[:, None].repeat(1, self.window_size) - self.k / self.window_size
        ).clamp(0, 1)

    def sample_x_t(self, x_1, t):
        x_0 = torch.randn_like(x_1)
        x_t = (1 - t[..., None]) * x_0 + t[..., None] * x_1
        dx_t = x_1 - x_0
        return x_t, dx_t
