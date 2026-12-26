"""
GLIC encoder and decoder networks.
"""

import torch.nn as nn
from compressai.layers import subpel_conv3x3

from ..layers.basic_layers import GatedTransformCNN
from ..layers.wavelet_layers import WLS, iWLS
from ..layers.graph_feature_aggregation import GFA


def _build_gfa(dim, mlp_ratio=4):
    # Layer order is part of the released checkpoint layout.
    stages = ("GN", "GS", "GN", "GS", "GN")
    return GFA(
        dim=dim, depth=len(stages), num_heads=8, window_size=8,
        sample_size=16, graph_flags=True, top_k=64, diff_scales=1.5,
        stages=stages, mlp_ratio=mlp_ratio,
    )


class GLICAnalysisTransform(nn.Module):
    """GLIC Analysis Transform (Encoder)."""

    def __init__(self, N=192, M=320):
        super(GLICAnalysisTransform, self).__init__()
        embed_dim0 = 128
        embed_dim1 = 192
        embed_dim2 = 192

        # Auxiliary transform branch
        self.AuxT_enc = nn.Sequential(
            WLS(3, embed_dim0),
            WLS(embed_dim0, embed_dim1),
            WLS(embed_dim1, embed_dim2),
            WLS(embed_dim2, M),
        )

        # Main transform branch - first stage
        self.g1 = nn.Sequential(
            *(GatedTransformCNN(embed_dim0, embed_dim0) for _ in range(3))
        )

        # Main transform branch - graph blocks
        self.g2 = _build_gfa(embed_dim1)
        self.g3 = _build_gfa(embed_dim2, mlp_ratio=2)

        # Downsampling layers
        self.down0 = nn.Conv2d(3, embed_dim0, 3, stride=2, padding=1)
        self.down1 = nn.Conv2d(embed_dim0, embed_dim1, 3, stride=2, padding=1)
        self.down2 = nn.Conv2d(embed_dim1, embed_dim2, 3, stride=2, padding=1)
        self.down3 = nn.Conv2d(embed_dim2, M, 3, stride=2, padding=1)

    def _encode(self, x, collect_features=False):
        # Keep the module names and registration order used by existing weights.
        aux = x
        features = []
        for i, (down, block) in enumerate((
            (self.down0, self.g1),
            (self.down1, self.g2),
            (self.down2, self.g3),
        )):
            x = block(down(x))
            aux = self.AuxT_enc[i](aux)
            x = x + aux
            if collect_features:
                features.append(x)

        y = self.down3(x) + self.AuxT_enc[3](aux)
        return (y, *features) if collect_features else y

    def forward(self, x):
        return self._encode(x)

    def forward_energy(self, x):
        """Return the latent and the three intermediate feature maps."""
        return self._encode(x, collect_features=True)


class GLICSynthesisTransform(nn.Module):
    """GLIC Synthesis Transform (Decoder)."""

    def __init__(self, N=192, M=320):
        super(GLICSynthesisTransform, self).__init__()
        embed_dim1 = 128
        embed_dim2 = 192
        embed_dim3 = 192

        # Auxiliary transform branch
        self.AuxT_dec = nn.Sequential(
            iWLS(M, embed_dim3),
            iWLS(embed_dim3, embed_dim2),
            iWLS(embed_dim2, embed_dim1),
            iWLS(embed_dim1, 3),
        )

        # Main transform branch - graph blocks
        self.g1 = _build_gfa(embed_dim3, mlp_ratio=2)
        self.g2 = _build_gfa(embed_dim2)

        # Main transform branch - final stage
        self.g3 = nn.Sequential(
            *(GatedTransformCNN(embed_dim1, embed_dim1) for _ in range(3))
        )

        # Upsampling layers
        self.up0 = subpel_conv3x3(M, embed_dim3, 2)
        self.up1 = subpel_conv3x3(embed_dim3, embed_dim2, 2)
        self.up2 = subpel_conv3x3(embed_dim2, embed_dim1, 2)
        self.up3 = subpel_conv3x3(embed_dim1, 3, 2)

    def forward(self, x):
        aux = x
        for i, (up, block) in enumerate((
            (self.up0, self.g1),
            (self.up1, self.g2),
            (self.up2, self.g3),
        )):
            x = block(up(x))
            aux = self.AuxT_dec[i](aux)
            x = x + aux
        return self.up3(x) + self.AuxT_dec[3](aux)


# Backward compatibility aliases
GLICEncoder = GLICAnalysisTransform
GLICDecoder = GLICSynthesisTransform
