import torch
import torch.nn as nn


class ConvPatchEmbed(nn.Module):
    def __init__(self, in_ch=3, embed_dim=512):
        super().__init__()

        self.net = nn.Sequential(
            # 720 x 960 -> 360 x 480
            nn.Conv2d(
                in_ch, 64,
                kernel_size=7,
                stride=2,
                padding=3,
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # 360 x 480 -> 180 x 240
            nn.Conv2d(
                64, 128,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # 180 x 240 -> 90 x 120
            nn.Conv2d(
                128, 256,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            # 90 x 120 -> 45 x 60
            nn.Conv2d(
                256, 512,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),

            # 45 x 60 -> 23 x 30
            nn.Conv2d(
                512, embed_dim,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        features = self.net(x)

        # For 720x960:
        # [B, 512, 23, 30]

        tokens = features.flatten(2).transpose(1, 2)

        # [B, 690, 512]
        return tokens