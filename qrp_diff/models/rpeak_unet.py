import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        padding = kernel_size // 2
        self.up = nn.ConvTranspose1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=2,
            padding=padding,
            output_padding=1,
            bias=False,
        )
        self.conv = ConvBlock(out_channels * 2, out_channels, kernel_size)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-1] > skip.shape[-1]:
            x = x[..., : skip.shape[-1]]
        elif x.shape[-1] < skip.shape[-1]:
            pad = skip.shape[-1] - x.shape[-1]
            x = nn.functional.pad(x, (0, pad))
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class RPeakUNet(nn.Module):
    def __init__(self, input_channels=1, base_channels=32, kernel_size=9):
        super().__init__()
        c1 = int(base_channels)
        c2 = c1 * 2
        c3 = c2 * 2
        c4 = c3 * 2

        self.enc1 = ConvBlock(input_channels, c1, kernel_size)
        self.enc2 = ConvBlock(c1, c2, kernel_size)
        self.enc3 = ConvBlock(c2, c3, kernel_size)
        self.bottleneck = ConvBlock(c3, c4, kernel_size)

        self.pool = nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True)
        self.dec3 = UpBlock(c4, c3, kernel_size)
        self.dec2 = UpBlock(c3, c2, kernel_size)
        self.dec1 = UpBlock(c2, c1, kernel_size)
        self.out = nn.Conv1d(c1, 1, kernel_size=1)

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x4 = self.bottleneck(self.pool(x3))
        x = self.dec3(x4, x3)
        x = self.dec2(x, x2)
        x = self.dec1(x, x1)
        return self.out(x)
