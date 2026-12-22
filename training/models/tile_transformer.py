import torch
import torch.nn as nn
import torch.nn.functional as F

from .patch_embed import ConvPatchEmbed


class TileTransformerEncoder(nn.Module):

    def __init__(
        self,
        embed_dim=512,
        num_layers=4,
        num_heads=8,
        mlp_ratio=4.0,
        dropout=0.1,
        out_dim=512,
        max_tokens=4096,
    ):
        super().__init__()

        self.patch = ConvPatchEmbed(
            in_ch=3,
            embed_dim=embed_dim,
        )

        self.cls = nn.Parameter(
            torch.zeros(1, 1, embed_dim)
        )

        self.pos = nn.Parameter(
            torch.zeros(
                1,
                1 + max_tokens,
                embed_dim,
            )
        )

        nn.init.trunc_normal_(
            self.pos,
            std=0.02
        )

        nn.init.trunc_normal_(
            self.cls,
            std=0.02
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(
                embed_dim * mlp_ratio
            ),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.norm = nn.LayerNorm(embed_dim)

        self.proj = nn.Sequential(
            nn.Linear(
                embed_dim,
                embed_dim,
            ),
            nn.GELU(),
            nn.Linear(
                embed_dim,
                out_dim,
            ),
        )


    def forward(self, x):

        tokens = self.patch(x)

        B, N, D = tokens.shape

        if 1 + N > self.pos.shape[1]:
            raise RuntimeError(
                f"Too many tokens: {N}"
            )

        cls_token = self.cls.expand(
            B,
            -1,
            -1,
        )

        sequence = torch.cat(
            [cls_token, tokens],
            dim=1,
        )

        sequence = (
            sequence
            + self.pos[:, :1 + N]
        )

        sequence = self.encoder(sequence)
        sequence = self.norm(sequence)

        cls_output = sequence[:, 0]

        embedding = self.proj(
            cls_output
        )

        embedding = F.normalize(
            embedding,
            dim=1,
        )

        return embedding