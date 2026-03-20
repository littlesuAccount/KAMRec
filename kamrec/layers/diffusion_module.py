import math
import torch
import numpy as np
import torch.nn.functional as F
from torch import nn
from Params import args

device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")


class DiffusionDenoiser(nn.Module):

    def __init__(self, in_dims, out_dims, emb_size, norm=False, dropout=0.5):
        super().__init__()

        self.in_dims = in_dims
        self.out_dims = out_dims
        self.time_emb_dim = emb_size
        self.norm = norm

        self.time_embedding_layer = nn.Linear(self.time_emb_dim, self.time_emb_dim).to(device)

        input_dims = [self.in_dims[0] + self.time_emb_dim] + self.in_dims[1:]
        output_dims = self.out_dims

        self.input_layers = nn.ModuleList(
            [nn.Linear(d_in, d_out) for d_in, d_out in zip(input_dims[:-1], input_dims[1:])]
        ).to(device)

        self.output_layers = nn.ModuleList(
            [nn.Linear(d_in, d_out) for d_in, d_out in zip(output_dims[:-1], output_dims[1:])]
        ).to(device)

        self.dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):

        for layer in self.input_layers:
            size = layer.weight.size()
            std = np.sqrt(2.0 / (size[0] + size[1]))
            layer.weight.data.normal_(0.0, std)
            layer.bias.data.normal_(0.0, 0.001)

        for layer in self.output_layers:
            size = layer.weight.size()
            std = np.sqrt(2.0 / (size[0] + size[1]))
            layer.weight.data.normal_(0.0, std)
            layer.bias.data.normal_(0.0, 0.001)

        size = self.time_embedding_layer.weight.size()
        std = np.sqrt(2.0 / (size[0] + size[1]))
        self.time_embedding_layer.weight.data.normal_(0.0, std)
        self.time_embedding_layer.bias.data.normal_(0.0, 0.001)

    def forward(self, x, timesteps, mess_dropout=True):

        freqs = torch.exp(
            -math.log(10000) *
            torch.arange(
                start=0,
                end=self.time_emb_dim // 2,
                dtype=torch.float32
            ) / (self.time_emb_dim // 2)
        ).to(device)

        temp = timesteps[:, None].float() * freqs[None]

        time_emb = torch.cat([torch.cos(temp), torch.sin(temp)], dim=-1)

        if self.time_emb_dim % 2:
            time_emb = torch.cat([time_emb, torch.zeros_like(time_emb[:, :1])], dim=-1)

        emb = self.time_embedding_layer(time_emb)

        if self.norm:
            x = F.normalize(x)

        if mess_dropout:
            x = self.dropout(x)

        x = x.to(device)

        h = torch.cat([x, emb], dim=-1)

        for layer in self.input_layers:
            h = torch.tanh(layer(h))

        for i, layer in enumerate(self.output_layers):
            h = layer(h)
            if i != len(self.output_layers) - 1:
                h = torch.tanh(h)

        return h


class HierarchicalGaussianDiffusion(nn.Module):

    def __init__(self, noise_scale, noise_min, noise_max, steps, beta_fixed=True):
        super().__init__()

        self.noise_scale = noise_scale
        self.noise_min = noise_min
        self.noise_max = noise_max
        self.steps = steps

        self.history_num_per_term = 10

        self.loss_history = torch.zeros(steps, 10, dtype=torch.float64).to(device)
        self.loss_count = torch.zeros(steps, dtype=int).to(device)

        if noise_scale != 0:
            self.betas = torch.tensor(self._get_betas(), dtype=torch.float64).to(device)

            if beta_fixed:
                self.betas[0] = 0.0001

            self._init_diffusion_parameters()

    def _get_betas(self):

        start = self.noise_scale * self.noise_min
        end = self.noise_scale * self.noise_max

        variance = np.linspace(start, end, self.steps, dtype=np.float64)

        alpha_bar = 1 - variance

        betas = []
        betas.append(1 - alpha_bar[0])

        for i in range(1, self.steps):
            betas.append(min(1 - alpha_bar[i] / alpha_bar[i - 1], 0.999))

        return np.array(betas)

    def _init_diffusion_parameters(self):

        alphas = 1.0 - self.betas

        self.alphas_cumprod = torch.cumprod(alphas, axis=0).to(device)

        self.alphas_cumprod_prev = torch.cat(
            [torch.tensor([1.0]).to(device), self.alphas_cumprod[:-1]]
        ).to(device)

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)

        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        self.posterior_variance = (
                self.betas * (1.0 - self.alphas_cumprod_prev)
                / (1.0 - self.alphas_cumprod)
        )

        self.posterior_log_variance_clipped = torch.log(
            torch.cat(
                [
                    self.posterior_variance[1].unsqueeze(0),
                    self.posterior_variance[1:]
                ]
            )
        )

        self.posterior_mean_coef1 = (
                self.betas
                * torch.sqrt(self.alphas_cumprod_prev)
                / (1.0 - self.alphas_cumprod)
        )

        self.posterior_mean_coef2 = (
                (1.0 - self.alphas_cumprod_prev)
                * torch.sqrt(alphas)
                / (1.0 - self.alphas_cumprod)
        )

    def q_sample(self, x_start, t, noise=None):

        if noise is None:
            noise = torch.randn_like(x_start)

        return (
                self._extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
                + self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def _extract(self, arr, timesteps, broadcast_shape):

        arr = arr.to(device)

        res = arr[timesteps].float()

        while len(res.shape) < len(broadcast_shape):
            res = res[..., None]

        return res.expand(broadcast_shape)

    def p_mean_variance(self, model, x, t):

        model_output = model(x, t, False)

        variance = self._extract(self.posterior_variance, t, x.shape)

        log_variance = self._extract(self.posterior_log_variance_clipped, t, x.shape)

        mean = (
                self._extract(self.posterior_mean_coef1, t, x.shape) * model_output
                + self._extract(self.posterior_mean_coef2, t, x.shape) * x
        )

        return mean, log_variance

    def training_losses(self, model, x_start, target_embeddings):

        batch_size = x_start.size(0)

        ts = torch.randint(0, self.steps, (batch_size,)).long().to(x_start.device)

        noise = torch.randn_like(x_start)

        if self.noise_scale != 0:
            x_t = self.q_sample(x_start, ts, noise)
        else:
            x_t = x_start

        model_output = model(x_t, ts)

        mse = self._mean_flat((x_start - model_output) ** 2)

        mse += self._mean_flat((target_embeddings - model_output) ** 2)

        weight = self._snr(ts - 1) - self._snr(ts)

        weight = torch.where((ts == 0), 1.0, weight)

        diffusion_loss = weight * mse

        return diffusion_loss, model_output

    def _mean_flat(self, tensor):

        return tensor.mean(dim=list(range(1, len(tensor.shape))))

    def _snr(self, t):

        return self.alphas_cumprod[t] / (1 - self.alphas_cumprod[t])