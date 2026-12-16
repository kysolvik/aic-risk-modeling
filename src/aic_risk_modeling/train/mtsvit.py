"""MTSViT decoder (multi-step temporo-spatial ViT), restored from 08533a6^ for the v3p comparison.

Only the path the v58_gamma recipe uses is kept: binary output, optional branch_norm,
spatial_in_encoder, context_dropout and the frozen gamma year offset. The unused
climate_film / climate_loc_attn options were left out. Inputs and outputs are channels-last."""

import torch
from torch import nn

from .factored import build_year_offset
from .models import ConvBlock, DecoderBlock, EncoderBlock, TransformerLayer, _time_distributed


class UNetLite(nn.Module):
    """Two-level U-Net feature branch: (B, H, W, C) -> (B, H, W, base_filters)."""

    def __init__(self, input_shape, input_name=None, base_filters=16):
        super().__init__()
        self.input_name = input_name
        b = base_filters
        self.e1 = EncoderBlock(input_shape[-1], b)
        self.e2 = EncoderBlock(b, 2 * b)
        self.bottleneck = ConvBlock(2 * b, 4 * b)
        self.d1 = DecoderBlock(4 * b, 2 * b, 2 * b)
        self.d2 = DecoderBlock(2 * b, b, b)
        self.out_channels = b

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        s1, p1 = self.e1(x)
        s2, p2 = self.e2(p1)
        d = self.d1(self.bottleneck(p2), s2)
        return self.d2(d, s1).permute(0, 2, 3, 1)


class _ScaleGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(()))

    def forward(self, x):
        return x * self.gain


class BranchNorm(nn.Module):
    """Per-source norm before the head concat: None, "groupnorm" (GroupNorm(1, C); C == 1
    falls back to a scalar gain) or "scale". Labels in `exclude` pass through untouched."""

    def __init__(self, channels, labels, mode=None, exclude=None):
        super().__init__()
        self.mode = mode
        if mode is None:
            self.norms = None
            return
        exclude = set(exclude or ())
        norms = []
        for c, label in zip(channels, labels):
            if label in exclude:
                norms.append(nn.Identity())
            elif mode == "scale" or (mode == "groupnorm" and c == 1):
                norms.append(_ScaleGain())
            elif mode == "groupnorm":
                norms.append(nn.GroupNorm(1, c))
            else:
                raise ValueError(f"unknown branch_norm mode {mode!r} (use 'groupnorm', 'scale', or null)")
        self.norms = nn.ModuleList(norms)

    def forward(self, feats):
        if self.norms is None:
            return feats
        return [norm(f) for norm, f in zip(self.norms, feats)]


class CrossAttnTemporalLayer(nn.Module):
    """Temporal self-attention over each patch's series + cross-attention to shared context tokens."""

    def __init__(self, dim, num_heads, mlp_ratio=2, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp_ratio * dim, dim), nn.Dropout(dropout),
        )

    def forward(self, x, context):
        # x: (B*N, T, D); context: (B, T_ctx, D)
        y = self.ln1(x)
        x = x + self.self_attn(y, y, y, need_weights=False)[0]
        bn, t, d = x.shape
        b = context.shape[0]
        # Every patch attends to the same context: fold patches into the query axis (tile-major).
        q = self.ln_q(x).reshape(b, (bn // b) * t, d)
        kv = self.ln_kv(context)
        attended = self.cross_attn(q, kv, kv, need_weights=False)[0]
        x = x + attended.reshape(bn, t, d)
        return x + self.mlp(self.ln2(x))


class MTSViTFusion(nn.Module):
    """Stage 1: per-modality patch embedding + temporal transformer (cross-attending to the
    climate-index context), cls token per patch. Stage 2: fuse modality tokens (+ patch-embedded
    spatial branches if `spatial_in_encoder`) and run a spatial transformer. Stage 3: upsample,
    concat full-res spatial branches, conv head -> (B, H, W) probabilities (+ frozen gamma).

    Routing: identity branches with (T, H, W, C) inputs are spatio-temporal modalities, identity
    (T, F) inputs are context, everything else is a spatial feature branch; `year_group` is
    pulled out and only read as the gamma lookup key."""

    def __init__(self, branch_models, embed_dim=128, patch_size=8, temporal_depth=2,
                 spatial_depth=2, num_heads=4, mlp_ratio=2, dropout=0.1,
                 spatial_in_encoder=False, branch_norm=None, branch_norm_exclude=None,
                 transformer_out_channels=16, context_dropout=0.0,
                 year_group=None, year_offset=None):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.spatial_in_encoder = spatial_in_encoder
        self.context_dropout = context_dropout
        self.year_group = year_group
        self.year = build_year_offset(year_offset, year_group)
        if year_group is not None:
            branch_models = [b for b in branch_models if b.input_name != year_group]

        spatiotemporal, temporal, spatial = [], [], []
        for branch in branch_models:
            shape = getattr(branch, "input_shape", None)
            if shape is None or len(shape) == 3:
                spatial.append(branch)
            elif len(shape) == 4:
                spatiotemporal.append(branch)
            elif len(shape) == 2:
                temporal.append(branch)
            else:
                raise ValueError(f"Cannot determine type of branch model {branch}")
        if not spatiotemporal:
            raise ValueError("decoder_mtsvit needs at least one spatio-temporal input: an "
                             "identity branch with timesteps, stack_timesteps and shape [H, W]")
        self.spatial_branches = nn.ModuleList(spatial)
        self.temporal_names = [b.input_name for b in spatiotemporal]
        self.context_names = [b.input_name for b in temporal]

        self.patch_embeds = nn.ModuleDict()
        self.temporal_pos = nn.ParameterDict()
        self.cls_tokens = nn.ParameterDict()
        height, width = spatiotemporal[0].input_shape[1:3]
        if height % patch_size or width % patch_size:
            raise ValueError(f"patch_size {patch_size} must divide H, W ({height}, {width})")
        self.grid = (height // patch_size, width // patch_size)
        num_patches = self.grid[0] * self.grid[1]
        for branch in spatiotemporal:
            steps, h, w, channels = branch.input_shape
            if (h, w) != (height, width):
                raise ValueError("All spatio-temporal inputs must share H, W")
            name = branch.input_name
            self.patch_embeds[name] = nn.Conv2d(channels, embed_dim, patch_size, stride=patch_size)
            self.temporal_pos[name] = nn.Parameter(torch.zeros(steps, embed_dim))
            self.cls_tokens[name] = nn.Parameter(torch.zeros(1, 1, 1, embed_dim))

        self.context_projs = nn.ModuleDict()
        self.context_pos = nn.ParameterDict()
        for branch in temporal:
            steps, features = branch.input_shape
            self.context_projs[branch.input_name] = nn.Linear(features, embed_dim)
            self.context_pos[branch.input_name] = nn.Parameter(torch.zeros(steps, embed_dim))

        layer = CrossAttnTemporalLayer if temporal else TransformerLayer
        self.temporal_layers = nn.ModuleList(
            [layer(embed_dim, num_heads, mlp_ratio, dropout) for _ in range(temporal_depth)])

        num_sources = len(spatiotemporal)
        if spatial_in_encoder:
            self.spatial_patch_embeds = nn.ModuleDict({
                b.input_name: nn.Conv2d(b.out_channels, embed_dim, patch_size, stride=patch_size)
                for b in spatial})
            num_sources += len(spatial)
        self.modality_fuse = nn.Linear(num_sources * embed_dim, embed_dim)
        self.spatial_pos = nn.Parameter(torch.zeros(num_patches, embed_dim))
        self.spatial_layers = nn.ModuleList(
            [TransformerLayer(embed_dim, num_heads, mlp_ratio, dropout) for _ in range(spatial_depth)])

        # Halving upsample to full res; transformer_out_channels floors the width it hands the head.
        upsample, in_ch, scale = [], embed_dim, patch_size
        while scale > 1:
            out_ch = max(in_ch // 2, transformer_out_channels)
            upsample += [nn.Upsample(scale_factor=2, mode="bilinear"),
                         nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU()]
            in_ch, scale = out_ch, scale // 2
        self.upsample = nn.Sequential(*upsample)

        self.branch_norm = BranchNorm(
            [in_ch] + [b.out_channels for b in spatial],
            ["<transformer>"] + [b.input_name for b in spatial],
            mode=branch_norm, exclude=branch_norm_exclude)
        head_in = in_ch + sum(b.out_channels for b in spatial)
        self.head = nn.Sequential(
            nn.Conv2d(head_in, 128, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(128),
            nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(64),
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(32),
            nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(),
        )
        self.out_conv = nn.Conv2d(16, 1, 1)

        for pos in list(self.temporal_pos.values()) + list(self.context_pos.values()):
            nn.init.trunc_normal_(pos, std=0.02)
        nn.init.trunc_normal_(self.spatial_pos, std=0.02)
        for cls in self.cls_tokens.values():
            nn.init.trunc_normal_(cls, std=0.02)

    def _encode_context(self, inputs):
        if not self.context_names:
            return None
        context = torch.cat([self.context_projs[n](inputs[n]) + self.context_pos[n]
                             for n in self.context_names], dim=1)
        if self.training and self.context_dropout > 0:
            # Blank the whole context for a random subset of samples (not rescaled).
            keep = (torch.rand(context.shape[0], 1, 1, device=context.device)
                    >= self.context_dropout).to(context.dtype)
            context = context * keep
        return context

    def _encode_temporal(self, x, name, context):
        # (B, T, H, W, C) -> cls token per patch (B, N, D)
        batch = x.shape[0]
        x = _time_distributed(self.patch_embeds[name], x.permute(0, 1, 4, 2, 3))
        x = x.flatten(3).permute(0, 3, 1, 2) + self.temporal_pos[name]  # (B, N, T, D)
        cls = self.cls_tokens[name].expand(batch, x.shape[1], 1, -1)
        x = torch.cat([cls, x], dim=2).flatten(0, 1)  # (B*N, T+1, D)
        for layer in self.temporal_layers:
            x = layer(x, context) if context is not None else layer(x)
        return x[:, 0].unflatten(0, (batch, -1))

    def forward(self, inputs):
        context = self._encode_context(inputs)
        tokens = [self._encode_temporal(inputs[n], n, context) for n in self.temporal_names]
        spatial_feats = [b(inputs[b.input_name]).permute(0, 3, 1, 2) for b in self.spatial_branches]
        if self.spatial_in_encoder:
            for b, feat in zip(self.spatial_branches, spatial_feats):
                tokens.append(self.spatial_patch_embeds[b.input_name](feat).flatten(2).permute(0, 2, 1))

        x = self.modality_fuse(torch.cat(tokens, dim=-1)) + self.spatial_pos
        for layer in self.spatial_layers:
            x = layer(x)

        batch = x.shape[0]
        x = self.upsample(x.permute(0, 2, 1).reshape(batch, self.embed_dim, *self.grid))
        x = self.head(torch.cat(self.branch_norm([x] + spatial_feats), dim=1))
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = self.out_conv(x.float())
            if self.year is not None:
                logits = logits + self.year(inputs[self.year_group])  # (B,1,1,1) log-odds
            return torch.sigmoid(logits).squeeze(1)
