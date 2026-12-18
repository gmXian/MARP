from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .condition_encoder import ConditionEncoder


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + x)


class UpsampleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.act(self.bn(self.conv(x)))


class AnyAttackStyleDecoder(nn.Module):
    def __init__(self, latent_dim: int = 512, base_channels: int = 256, out_channels: int = 3):
        super().__init__()
        self.init_hw = 14
        self.fc = nn.Linear(latent_dim, base_channels * self.init_hw * self.init_hw)
        self.net = nn.Sequential(
            ResidualBlock(base_channels),
            UpsampleBlock(base_channels, 128),
            ResidualBlock(128),
            UpsampleBlock(128, 64),
            ResidualBlock(64),
            UpsampleBlock(64, 32),
            ResidualBlock(32),
            UpsampleBlock(32, 16),
            ResidualBlock(16),
        )
        self.final_conv = nn.Conv2d(16, out_channels, kernel_size=3, padding=1)
        # self.output_gain = nn.Parameter(torch.tensor(1.0))

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        x = self.fc(latent).view(latent.size(0), 256, self.init_hw, self.init_hw)
        x = self.net(x)
        # return self.output_gain * self.final_conv(x)
        return self.final_conv(x)


class MARPGenerator(nn.Module):
    def __init__(self, embed_dim: int = 512, condition_dim: int = 512):
        super().__init__()
        self.condition_encoder = ConditionEncoder(embed_dim=embed_dim, hidden_dim=1024, out_dim=condition_dim)
        self.decoder = AnyAttackStyleDecoder(latent_dim=condition_dim, base_channels=256, out_channels=3)

    def forward(self, image_feat: torch.Tensor, query_embeds: torch.Tensor, query_mask: torch.Tensor, query_weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent, pooled_queries = self.condition_encoder(image_feat, query_embeds, query_mask, query_weights)
        raw_noise = self.decoder(latent)
        return raw_noise, pooled_queries
