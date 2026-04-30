import logging
from typing import Union

import torch
import torch.nn as nn
from einops.layers.torch import Rearrange

from .conv1d_components import Conv1dBlock, Downsample1d, Upsample1d
from .positional_embedding import SinusoidalPosEmb


logger = logging.getLogger(__name__)


class ConditionalResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, cond_dim, kernel_size=3, n_groups=8):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                Conv1dBlock(in_channels, out_channels, kernel_size, n_groups=n_groups),
                Conv1dBlock(out_channels, out_channels, kernel_size, n_groups=n_groups),
            ]
        )
        self.out_channels = out_channels
        self.cond_encoder = nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim, out_channels),
            Rearrange("batch t -> batch t 1"),
        )
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, cond):
        out = self.blocks[0](x)
        out = out + self.cond_encoder(cond)
        out = self.blocks[1](out)
        return out + self.residual_conv(x)


class ConditionalUnet1D(nn.Module):
    def __init__(
        self,
        input_dim,
        local_cond_dim,
        diffusion_step_embed_dim=128,
        down_dims=(32, 64, 128),
        kernel_size=9,
        n_groups=8,
    ):
        super().__init__()
        all_dims = [input_dim] + list(down_dims)
        in_out = list(zip(all_dims[:-1], all_dims[1:]))
        start_dim = down_dims[0]

        self.local_cond_dim = local_cond_dim
        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(diffusion_step_embed_dim),
            nn.Linear(diffusion_step_embed_dim, diffusion_step_embed_dim * 4),
            nn.Mish(),
            nn.Linear(diffusion_step_embed_dim * 4, diffusion_step_embed_dim),
        )

        self.local_cond_encoder = nn.ModuleList(
            [
                ConditionalResidualBlock1D(local_cond_dim, start_dim, diffusion_step_embed_dim, kernel_size, n_groups),
                ConditionalResidualBlock1D(local_cond_dim, start_dim, diffusion_step_embed_dim, kernel_size, n_groups),
            ]
        )

        mid_dim = all_dims[-1]
        self.mid_modules = nn.ModuleList(
            [
                ConditionalResidualBlock1D(mid_dim, mid_dim, diffusion_step_embed_dim, kernel_size, n_groups),
                ConditionalResidualBlock1D(mid_dim, mid_dim, diffusion_step_embed_dim, kernel_size, n_groups),
            ]
        )

        self.down_modules = nn.ModuleList()
        for idx, (dim_in, dim_out) in enumerate(in_out):
            is_last = idx >= (len(in_out) - 1)
            self.down_modules.append(
                nn.ModuleList(
                    [
                        ConditionalResidualBlock1D(dim_in, dim_out, diffusion_step_embed_dim, kernel_size, n_groups),
                        ConditionalResidualBlock1D(dim_out, dim_out, diffusion_step_embed_dim, kernel_size, n_groups),
                        Downsample1d(dim_out) if not is_last else nn.Identity(),
                    ]
                )
            )

        self.up_modules = nn.ModuleList()
        for idx, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = idx >= (len(in_out) - 1)
            self.up_modules.append(
                nn.ModuleList(
                    [
                        ConditionalResidualBlock1D(dim_out * 2, dim_in, diffusion_step_embed_dim, kernel_size, n_groups),
                        ConditionalResidualBlock1D(dim_in, dim_in, diffusion_step_embed_dim, kernel_size, n_groups),
                        Upsample1d(dim_in) if not is_last else nn.Identity(),
                    ]
                )
            )

        self.final_conv = nn.Sequential(
            Conv1dBlock(start_dim, start_dim, kernel_size=kernel_size, n_groups=n_groups),
            nn.Conv1d(start_dim, input_dim, 1),
        )

        logger.info("ConditionalUnet1D params: %e", sum(p.numel() for p in self.parameters()))

    def forward(self, sample: torch.Tensor, local_cond: torch.Tensor, timestep: Union[torch.Tensor, float, int], rlabel):
        sample = sample.unsqueeze(1)
        local_cond = torch.cat([local_cond.unsqueeze(1), rlabel.unsqueeze(1)], dim=1)

        if not torch.is_tensor(timestep):
            timestep = torch.tensor([timestep], device=sample.device, dtype=sample.dtype)
        elif timestep.ndim == 0:
            timestep = timestep[None].to(sample.device)
        timestep = timestep.expand(sample.shape[0])

        global_feature = self.diffusion_step_encoder(timestep)

        h_local = []
        resnet_a, resnet_b = self.local_cond_encoder
        h_local.append(resnet_a(local_cond, global_feature))
        h_local.append(resnet_b(local_cond, global_feature))

        x = sample
        h = []
        for idx, (resnet1, resnet2, downsample) in enumerate(self.down_modules):
            x = resnet1(x, global_feature)
            if idx == 0:
                x = x + h_local[0]
            x = resnet2(x, global_feature)
            h.append(x)
            x = downsample(x)

        for mid_module in self.mid_modules:
            x = mid_module(x, global_feature)

        for idx, (resnet1, resnet2, upsample) in enumerate(self.up_modules):
            x = torch.cat((x, h.pop()), dim=1)
            x = resnet1(x, global_feature)
            x = resnet2(x, global_feature)
            x = upsample(x)

        return self.final_conv(x)
