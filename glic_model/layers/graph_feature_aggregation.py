"""
Graph Feature Aggregation (GFA) for GLIC model.
"""

import torch
import torch.nn as nn
import einops

from ..utils.graph_utils import compute_sobel_gradients
from ..utils.graph_basics import cossim, local_sampling, global_sampling
from .graph_layers import GraphAttentionLayer

# Backward compatibility alias
cosine_similarity = cossim


class GraphLayerStack(nn.Module):
    """Stack of graph attention layers."""

    def __init__(self, dim, depth, num_heads, window_size, stages, unfold_dict,
                 mlp_ratio=4., bias=True, drop=0., drop_path=0.,
                 norm_layer=nn.LayerNorm, inner_dim=None):
        super().__init__()
        self.dim = dim
        self.depth = depth

        sampling = {"GN": 0, "GS": 1}
        if len(stages) < depth:
            raise ValueError("Each graph layer needs a sampling stage")
        blocks = []
        for i, stage in enumerate(stages[:depth]):
            if stage not in sampling:
                raise ValueError(f"Unknown graph stage: {stage}")
            blocks.append(GraphAttentionLayer(
                dim=dim, num_heads=num_heads, window_size=window_size,
                sampling_method=sampling[stage], expansion_factor=mlp_ratio,
                bias=bias, drop=drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer, unfold_dict=unfold_dict, inner_dim=inner_dim,
            ))

        self.blocks = nn.ModuleList(blocks)

    def forward(self, x, x_size, graph):
        """Forward pass through basic layer."""
        for blk in self.blocks:
            x = blk(x, x_size, graph)
        return x


class FeatureReshape(nn.Module):
    """Feature reshaping for processing feature maps."""

    def __init__(self, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        """Flatten and transpose input."""
        x = x.flatten(2).transpose(1, 2)  # b Ph*Pw c
        if self.norm is not None:
            x = self.norm(x)
        return x


class FeatureRestore(nn.Module):
    """Feature restoration from flattened format."""

    def __init__(self, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        """Restore spatial dimensions."""
        x = x.transpose(1, 2).view(x.shape[0], self.embed_dim, x_size[0], x_size[1])
        return x


class GFA(nn.Module):
    """Graph Feature Aggregation - core component of the graph neural network."""

    def __init__(self, dim, depth, num_heads, window_size, sample_size,
                 graph_flags, top_k, diff_scales, stages, mlp_ratio=4.,
                 bias=True, drop=0., drop_path=0., norm_layer=nn.LayerNorm,
                 inner_dim=None):
        super(GFA, self).__init__()

        self.dim = dim
        self.window_size = window_size
        self.sample_size = sample_size
        self.padding_size = (self.sample_size - self.window_size) // 2

        # Unfold dictionary for local sampling
        self.unfold_dict = dict(
            kernel_size=(self.sample_size, self.sample_size),
            stride=(window_size, window_size),
            padding=(self.padding_size, self.padding_size)
        )

        # Graph-related parameters
        self.num_head = num_heads
        self.graph_flag = graph_flags
        self.top_k = top_k
        self.diff_scale = diff_scales

        # Main residual group
        self.residual_group = GraphLayerStack(
            dim=dim, depth=depth, num_heads=num_heads, window_size=window_size,
            mlp_ratio=mlp_ratio, bias=bias, drop=drop, drop_path=drop_path,
            norm_layer=norm_layer, unfold_dict=self.unfold_dict,
            stages=stages, inner_dim=inner_dim
        )

        self.patch_embed = FeatureReshape(in_chans=0, embed_dim=dim, norm_layer=None)
        self.patch_unembed = FeatureRestore(in_chans=0, embed_dim=dim, norm_layer=None)

        # Binary search updates (threshold, lower bound, upper bound).
        # Derived constants follow the model device without changing state_dict.
        self.register_buffer(
            "_raise_threshold",
            torch.tensor([[0.5, 1., 0.], [0., 0., 0.], [0.5, 0., 1.]]),
            persistent=False,
        )
        self.register_buffer(
            "_lower_threshold",
            torch.tensor([[0.5, 0., 1.], [0.5, 1., 0.], [0., 0., 0.]]),
            persistent=False,
        )
        self.tolerance = 5

    @torch.no_grad()
    def _calc_graph(self, tokens, x_size):
        """Construct one local and one global mask, shared across layers."""
        h, w = x_size
        x = einops.rearrange(tokens, "b (h w) c -> b c h w", h=h, w=w)
        heat = compute_sobel_gradients(tokens, shape=x_size)
        if self.diff_scale:
            mean = heat.mean(dim=(-2, -1), keepdim=True)
            heat = mean + (heat - mean) / self.diff_scale

        size = self.window_size
        local_heat = einops.rearrange(
            heat, "b (nh h) (nw w) -> (b nh nw) (h w)", h=size, w=size
        )
        global_heat = einops.rearrange(
            heat, "b (h nh) (w nw) -> (b nh nw) (h w)", h=size, w=size
        )
        local = self._graph_mask(local_heat, *local_sampling(
            x, group_size=size, unfold_dict=self.unfold_dict, output=2, tp="bchw"
        ))
        global_mask = self._graph_mask(global_heat, *global_sampling(
            x, group_size=size, sample_size=self.sample_size, output=2, tp="bchw"
        ))
        return local, global_mask

    def _graph_mask(self, heat, queries, keys):
        """Allocate neighbors by relative gradient magnitude within each group."""
        scores = cossim(queries.unsqueeze(1), keys.unsqueeze(1)).squeeze(1)
        budget = heat / heat.sum(dim=-1, keepdim=True) * scores.size(1) * self.top_k
        budget = budget.clamp(1, scores.size(-1))

        lower = scores.min(dim=-1, keepdim=True).values
        bounds = torch.cat(
            [scores.mean(dim=-1, keepdim=True), lower, torch.ones_like(lower)], dim=-1
        )
        for _ in range(self.tolerance):
            count = (scores > bounds[..., :1]).sum(dim=-1)
            bounds = torch.where(
                (count > budget).unsqueeze(-1),
                bounds @ self._raise_threshold,
                bounds @ self._lower_threshold,
            )
        return (scores > bounds[..., :1]).unsqueeze(1)

    def forward(self, x, x_size=None, prev_graph=None):
        if x_size is None:
            x_size = x.shape[-2:]
        tokens = self.patch_embed(x)
        graph = self._calc_graph(tokens, x_size) if self.graph_flag else prev_graph
        if graph is None:
            raise ValueError("prev_graph is required when graph construction is disabled")
        tokens = self.residual_group(tokens, x_size, graph)
        return self.patch_unembed(tokens, x_size)
