import math

import torch
from torch import nn
from torch.nn import functional as F


def timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    device = timesteps.device
    exponent = -math.log(10000) * torch.arange(half, device=device).float() / max(half - 1, 1)
    freqs = torch.exp(exponent)
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def zero_module(module: nn.Module) -> nn.Module:
    for param in module.parameters():
        nn.init.zeros_(param)
    return module


def _group_count(channels: int) -> int:
    if channels % 32 == 0:
        return 32
    return 1


class SPADEGroupNorm(nn.Module):
    def __init__(self, channels: int, cond_channels: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(_group_count(channels), channels, affine=False)
        hidden = 128
        self.shared = nn.Sequential(
            nn.Conv2d(cond_channels, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.gamma = nn.Conv2d(hidden, channels, kernel_size=3, padding=1)
        self.beta = nn.Conv2d(hidden, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        cond = F.interpolate(cond, size=x.shape[2:], mode="nearest")
        h = self.shared(cond)
        gamma = self.gamma(h)
        beta = self.beta(h)
        x = self.norm(x)
        return x * (1.0 + gamma) + beta


class TimeResBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        dropout: float,
        use_scale_shift_norm: bool,
        up: bool = False,
        down: bool = False,
    ) -> None:
        super().__init__()
        self.in_norm = nn.GroupNorm(_group_count(in_channels), in_channels)
        self.in_act = nn.SiLU()
        self.in_conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.emb_proj = nn.Linear(
            time_emb_dim,
            out_channels * 2 if use_scale_shift_norm else out_channels,
        )
        self.out_norm = nn.GroupNorm(_group_count(out_channels), out_channels)
        self.out_act = nn.SiLU()
        self.out_drop = nn.Dropout(p=dropout)
        self.out_conv = zero_module(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))
        self.use_scale_shift_norm = use_scale_shift_norm
        self.updown = up or down
        if up:
            self.h_upd = nn.Upsample(scale_factor=2, mode="nearest")
            self.x_upd = nn.Upsample(scale_factor=2, mode="nearest")
        elif down:
            self.h_upd = nn.AvgPool2d(kernel_size=2, stride=2)
            self.x_upd = nn.AvgPool2d(kernel_size=2, stride=2)
        else:
            self.h_upd = nn.Identity()
            self.x_upd = nn.Identity()
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.in_norm(x)
        h = self.in_act(h)
        if self.updown:
            h = self.h_upd(h)
            x = self.x_upd(x)
        h = self.in_conv(h)

        emb_out = self.emb_proj(F.silu(time_emb)).type(h.dtype)
        while emb_out.ndim < h.ndim:
            emb_out = emb_out.unsqueeze(-1)

        if self.use_scale_shift_norm:
            scale, shift = torch.chunk(emb_out, 2, dim=1)
            h = self.out_norm(h) * (1 + scale) + shift
            h = self.out_act(h)
            h = self.out_drop(h)
            h = self.out_conv(h)
        else:
            h = h + emb_out
            h = self.out_norm(h)
            h = self.out_act(h)
            h = self.out_drop(h)
            h = self.out_conv(h)
        return self.skip(x) + h


class SPADETimeResBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        cond_channels: int,
        dropout: float,
        use_scale_shift_norm: bool,
        up: bool = False,
        down: bool = False,
    ) -> None:
        super().__init__()
        self.in_norm = SPADEGroupNorm(in_channels, cond_channels)
        self.in_act = nn.SiLU()
        self.in_conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.emb_proj = nn.Linear(
            time_emb_dim,
            out_channels * 2 if use_scale_shift_norm else out_channels,
        )
        self.out_norm = SPADEGroupNorm(out_channels, cond_channels)
        self.out_act = nn.SiLU()
        self.out_drop = nn.Dropout(p=dropout)
        self.out_conv = zero_module(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))
        self.use_scale_shift_norm = use_scale_shift_norm
        self.updown = up or down
        if up:
            self.h_upd = nn.Upsample(scale_factor=2, mode="nearest")
            self.x_upd = nn.Upsample(scale_factor=2, mode="nearest")
        elif down:
            self.h_upd = nn.AvgPool2d(kernel_size=2, stride=2)
            self.x_upd = nn.AvgPool2d(kernel_size=2, stride=2)
        else:
            self.h_upd = nn.Identity()
            self.x_upd = nn.Identity()
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.in_norm(x, cond)
        h = self.in_act(h)
        if self.updown:
            h = self.h_upd(h)
            x = self.x_upd(x)
        h = self.in_conv(h)

        emb_out = self.emb_proj(F.silu(time_emb)).type(h.dtype)
        while emb_out.ndim < h.ndim:
            emb_out = emb_out.unsqueeze(-1)

        if self.use_scale_shift_norm:
            scale, shift = torch.chunk(emb_out, 2, dim=1)
            h = self.out_norm(h, cond) * (1 + scale) + shift
            h = self.out_act(h)
            h = self.out_drop(h)
            h = self.out_conv(h)
        else:
            h = h + emb_out
            h = self.out_norm(h, cond)
            h = self.out_act(h)
            h = self.out_drop(h)
            h = self.out_conv(h)
        return self.skip(x) + h


class SpatialSelfAttention(nn.Module):
    def __init__(self, channels: int, num_heads: int = 1, num_head_channels: int = -1) -> None:
        super().__init__()
        groups = _group_count(channels)
        self.norm = nn.GroupNorm(groups, channels)
        self.qkv = nn.Conv1d(channels, channels * 3, kernel_size=1)
        if num_head_channels == -1:
            self.num_heads = num_heads
        else:
            if channels % num_head_channels != 0:
                raise ValueError(
                    f"channels {channels} is not divisible by num_head_channels {num_head_channels}"
                )
            self.num_heads = channels // num_head_channels
        self.proj = zero_module(nn.Conv1d(channels, channels, kernel_size=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        x_in = x.reshape(b, c, n)
        qkv = self.qkv(self.norm(x).reshape(b, c, n))
        q, k, v = qkv.chunk(3, dim=1)
        ch = c // self.num_heads
        scale = 1.0 / math.sqrt(math.sqrt(ch))
        # q/k/v can be non-contiguous after chunk and arithmetic ops.
        q = (q * scale).reshape(b * self.num_heads, ch, n)
        k = (k * scale).reshape(b * self.num_heads, ch, n)
        v = v.reshape(b * self.num_heads, ch, n)
        weight = torch.einsum("bct,bcs->bts", q, k)
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)
        out = torch.einsum("bts,bcs->bct", weight, v).reshape(b, c, n)
        out = self.proj(out)
        return (x_in + out).reshape(b, c, h, w)


class TimestepBlock(nn.Module):
    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class CondTimestepBlock(nn.Module):
    def forward(self, x: torch.Tensor, cond: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class TimestepEmbedSequential(nn.Sequential):
    def forward(self, x: torch.Tensor, cond: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        for layer in self:
            if isinstance(layer, CondTimestepBlock):
                x = layer(x, cond, emb)
            elif isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x


class UpSample(nn.Module):
    def __init__(self, channels: int, out_channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels
        self.conv = nn.Conv2d(channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != self.channels:
            raise ValueError("invalid channels for upsample")
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class DownSample(nn.Module):
    def __init__(self, channels: int, out_channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels
        self.conv = nn.Conv2d(channels, out_channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != self.channels:
            raise ValueError("invalid channels for downsample")
        return self.conv(x)


class _TimeResBlock(TimeResBlock, TimestepBlock):
    pass


class _SPADETimeResBlock(SPADETimeResBlock, CondTimestepBlock):
    pass


class SDMSPADEUNet(nn.Module):
    def __init__(
        self,
        image_channels: int,
        cond_channels: int,
        model_channels: int,
        image_size: int = 256,
        num_res_blocks: int = 1,
        attention_resolutions: tuple[int, ...] | None = None,
        channel_mult: tuple[int, ...] | None = None,
        dropout: float = 0.0,
        num_heads: int = 1,
        num_head_channels: int = -1,
        use_scale_shift_norm: bool = True,
        resblock_updown: bool = True,
        # Legacy parameters kept for compatibility with older configs.
        mid_attention: bool = False,
        channels: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        if num_res_blocks < 1:
            raise ValueError("num_res_blocks must be >= 1")

        if channels is not None and channel_mult is not None:
            raise ValueError("specify either channels or channel_mult, not both")

        if channels is not None:
            if len(channels) < 2:
                raise ValueError("channels must contain at least 2 levels")
            if channels[0] < 1:
                raise ValueError("channels[0] must be >= 1")
            model_channels = int(channels[0])
            channel_mult = tuple(int(ch // model_channels) for ch in channels)
        elif channel_mult is None:
            if image_size == 512:
                channel_mult = (1, 1, 2, 2, 4, 4)
            elif image_size == 256:
                channel_mult = (1, 1, 2, 2, 4, 4)
            elif image_size == 128:
                channel_mult = (1, 1, 2, 3, 4)
            elif image_size == 64:
                channel_mult = (1, 2, 3, 4)
            else:
                raise ValueError(f"unsupported image size: {image_size}")

        if attention_resolutions is None:
            if mid_attention:
                attention_resolutions = (max(2, len(channel_mult)),)
            else:
                attention_resolutions = (16, 8)

        attention_ds = tuple(image_size // r for r in attention_resolutions)
        if any(ds < 1 for ds in attention_ds):
            raise ValueError("attention_resolutions contains invalid resolution")

        time_dim = model_channels * 4
        self.time_mlp = nn.Sequential(
            nn.Linear(model_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        ch = int(channel_mult[0] * model_channels)
        self.input_blocks = nn.ModuleList(
            [TimestepEmbedSequential(nn.Conv2d(image_channels, ch, kernel_size=3, padding=1))]
        )
        input_block_channels = [ch]
        ds = 1
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers: list[nn.Module] = [
                    _TimeResBlock(
                        ch,
                        int(mult * model_channels),
                        time_dim,
                        dropout=dropout,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = int(mult * model_channels)
                if ds in attention_ds:
                    layers.append(
                        SpatialSelfAttention(
                            ch,
                            num_heads=num_heads,
                            num_head_channels=num_head_channels,
                        )
                    )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                input_block_channels.append(ch)

            if level != len(channel_mult) - 1:
                out_ch = ch
                down = (
                    _TimeResBlock(
                        ch,
                        out_ch,
                        time_dim,
                        dropout=dropout,
                        use_scale_shift_norm=use_scale_shift_norm,
                        down=True,
                    )
                    if resblock_updown
                    else DownSample(ch, out_ch)
                )
                self.input_blocks.append(TimestepEmbedSequential(down))
                input_block_channels.append(out_ch)
                ch = out_ch
                ds *= 2

        self.middle_block = TimestepEmbedSequential(
            _SPADETimeResBlock(
                ch,
                ch,
                time_dim,
                cond_channels,
                dropout=dropout,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            SpatialSelfAttention(
                ch,
                num_heads=num_heads,
                num_head_channels=num_head_channels,
            ),
            _SPADETimeResBlock(
                ch,
                ch,
                time_dim,
                cond_channels,
                dropout=dropout,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )

        self.output_blocks = nn.ModuleList()
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                in_ch = input_block_channels.pop()
                layers = [
                    _SPADETimeResBlock(
                        ch + in_ch,
                        int(model_channels * mult),
                        time_dim,
                        cond_channels,
                        dropout=dropout,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = int(model_channels * mult)
                if ds in attention_ds:
                    layers.append(
                        SpatialSelfAttention(
                            ch,
                            num_heads=num_heads,
                            num_head_channels=num_head_channels,
                        )
                    )
                if level and i == num_res_blocks:
                    up = (
                        _SPADETimeResBlock(
                            ch,
                            ch,
                            time_dim,
                            cond_channels,
                            dropout=dropout,
                            use_scale_shift_norm=use_scale_shift_norm,
                            up=True,
                        )
                        if resblock_updown
                        else UpSample(ch, ch)
                    )
                    layers.append(up)
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))

        self.out = nn.Sequential(
            nn.GroupNorm(_group_count(ch), ch),
            nn.SiLU(),
            zero_module(nn.Conv2d(ch, image_channels, kernel_size=3, padding=1)),
        )

        self.model_channels = model_channels
        self.cond_channels = cond_channels

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if cond.shape != (x.shape[0], self.cond_channels, x.shape[2], x.shape[3]):
            raise ValueError(
                f"cond must be (B, {self.cond_channels}, H, W), got {tuple(cond.shape)}"
            )
        time_emb = timestep_embedding(timesteps, self.model_channels)
        time_emb = self.time_mlp(time_emb)

        h = x
        hs: list[torch.Tensor] = []
        for module in self.input_blocks:
            h = module(h, cond, time_emb)
            hs.append(h)

        h = self.middle_block(h, cond, time_emb)

        for module in self.output_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            h = module(h, cond, time_emb)
        return self.out(h)
