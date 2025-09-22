import torch
import torch.nn as nn
from monai.networks.blocks import Convolution
from monai.networks.layers import get_act_layer


class TwoConv(nn.Sequential):
    """two convolutions."""

    def __init__(
        self,
        spatial_dims: int,
        in_chns: int,
        out_chns: int,
        act: str | tuple,
        norm: str | tuple,
        bias: bool,
        dropout: float | tuple = 0.0,
    ):
        super().__init__()

        conv_0 = Convolution(
            spatial_dims,
            in_chns,
            out_chns,
            act=act,
            norm=norm,
            dropout=dropout,
            bias=bias,
            padding=1,
        )
        conv_1 = Convolution(
            spatial_dims,
            out_chns,
            out_chns,
            act=act,
            norm=norm,
            dropout=dropout,
            bias=bias,
            padding=1,
        )
        self.add_module("conv_0", conv_0)
        self.add_module("conv_1", conv_1)


class ConvNorm(nn.Sequential):
    def __init__(
        self,
        in_dim,
        out_dim,
        ks=1,
        stride=1,
        pad=0,
        dilation=1,
        groups=1,
        bn_weight_init=1,
    ):
        super().__init__()
        self.add_module(
            "c",
            nn.Conv3d(in_dim, out_dim, ks, stride, pad, dilation, groups, bias=False),
        )
        self.add_module("bn", nn.BatchNorm3d(out_dim))
        nn.init.constant_(self.bn.weight, bn_weight_init)
        nn.init.constant_(self.bn.bias, 0)


class TokenMixer(nn.Module):
    def __init__(self, ed, kernel_size):
        super().__init__()
        self.conv = ConvNorm(
            ed, ed, ks=kernel_size, stride=1, pad=(kernel_size - 1) // 2, groups=ed
        )
        self.conv1 = ConvNorm(ed, ed, ks=1, stride=1, pad=0, groups=ed)

    def forward(self, x):
        return self.conv(x) + self.conv1(x) + x


class FFN(nn.Module):
    def __init__(self, in_dim, hidden_dim, act_layer):
        super().__init__()
        self.conv1 = ConvNorm(in_dim, hidden_dim, ks=1, stride=1, pad=0)
        self.act = get_act_layer(act_layer)
        self.conv2 = ConvNorm(
            hidden_dim, in_dim, ks=1, stride=1, pad=0, bn_weight_init=0
        )

    def forward(self, x):
        return self.conv2(self.act(self.conv1(x)))


class SparseAttention(nn.Module):
    def __init__(self, in_channels, out_channels, stride=4, num_heads=8):
        super(SparseAttention, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_heads = num_heads
        self.sparse_sampler = nn.AvgPool3d(kernel_size=1, stride=stride)
        # Linear transformations for query, key, and value
        self.query = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        self.key = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        self.value = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        self.norm = nn.GroupNorm(num_groups=1, num_channels=out_channels)
        self.conv_trans = nn.ConvTranspose3d(
            out_channels,
            out_channels,
            kernel_size=stride,
            stride=stride,
            groups=out_channels,
        )
        # Output projection
        self.out_projection = nn.Conv3d(out_channels, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.sparse_sampler(x)
        # Query, key, and value projections
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        # Reshape for multi-head attention
        B, C, W, H, D = x.size()
        q = q.view(B, self.num_heads, -1, W * H * D).permute(0, 1, 3, 2).contiguous()
        k = k.view(B, self.num_heads, -1, W * H * D).permute(0, 1, 3, 2).contiguous()
        v = v.view(B, self.num_heads, -1, W * H * D).permute(0, 1, 3, 2).contiguous()
        context = torch.nn.functional.scaled_dot_product_attention(q, k, v)

        # Reshape and concatenate multi-head outputs
        context = context.permute(0, 1, 3, 2).reshape(B, C, W, H, D)
        context = self.norm(context)
        context = self.conv_trans(context)
        # Output projection
        output = self.out_projection(context)

        return output


class SegTomBlock(nn.Module):
    def __init__(
        self, in_dim, out_dim, mlp_ratio, kernel_size, act_layer, stride=4, num_heads=8
    ):
        super(SegTomBlock, self).__init__()

        self.conv = nn.Conv3d(in_dim, out_dim, 3, 1, 1)
        self.norm = nn.GroupNorm(out_dim // 2, out_dim)
        self.act = get_act_layer(act_layer)
        self.token_mixer = TokenMixer(out_dim, kernel_size)
        self.attn = SparseAttention(
            out_dim, out_dim, stride=stride, num_heads=num_heads
        )
        self.ffn = FFN(out_dim, out_dim * mlp_ratio, act_layer)

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        identity = x
        x = self.token_mixer(x)
        x = self.attn(x)
        x = self.ffn(x)
        return identity + x


class SegTom(nn.Module):
    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        # channels=(8, 16, 32, 64, 128),
        channels=(16, 32, 64, 128, 256),
        num_heads=(2, 4, 8, 16),
        strides=(4, 2, 2, 1),
        dropout=0.3,
    ):
        super(SegTom, self).__init__()
        self._in_channels = in_channels
        self._out_channels = out_channels
        self.pooling = nn.MaxPool3d(kernel_size=(2, 2, 2))
        self.upsampling = nn.Upsample(scale_factor=2)
        self.conv1 = TwoConv(
            3,
            in_channels,
            channels[0],
            "gelu",
            ("instance", {"affine": True}),
            True,
            dropout,
        )
        self.conv2 = SegTomBlock(
            channels[0],
            channels[1],
            2,
            kernel_size=3,
            act_layer="gelu",
            num_heads=num_heads[0],
            stride=strides[0],
        )

        self.conv3 = SegTomBlock(
            channels[1],
            channels[2],
            2,
            kernel_size=3,
            act_layer="gelu",
            num_heads=num_heads[1],
            stride=strides[1],
        )

        self.conv4 = SegTomBlock(
            channels[2],
            channels[3],
            2,
            kernel_size=3,
            act_layer="gelu",
            num_heads=num_heads[2],
            stride=strides[2],
        )

        self.conv5 = SegTomBlock(
            channels[3],
            channels[4],
            2,
            kernel_size=3,
            act_layer="gelu",
            num_heads=num_heads[3],
            stride=strides[3],
        )
        self.conv6 = SegTomBlock(
            channels[3] + channels[4],
            channels[3],
            2,
            kernel_size=3,
            act_layer="gelu",
            num_heads=num_heads[3],
            stride=strides[3],
        )

        self.conv7 = SegTomBlock(
            channels[2] + channels[3],
            channels[2],
            2,
            kernel_size=3,
            act_layer="gelu",
            num_heads=num_heads[2],
            stride=strides[2],
        )

        self.conv8 = SegTomBlock(
            channels[1] + channels[2],
            channels[1],
            2,
            kernel_size=3,
            act_layer="gelu",
            num_heads=num_heads[1],
            stride=strides[1],
        )

        if self._coord:
            num_channel_coord = 3
        else:
            num_channel_coord = 0
        self.conv9 = SegTomBlock(
            channels[0] + channels[1] + num_channel_coord,
            channels[0],
            2,
            kernel_size=3,
            act_layer="gelu",
            num_heads=num_heads[0],
            stride=strides[0],
        )

        self.conv10 = nn.Conv3d(channels[0], self._out_channels, 1, 1, 0)

    def forward(self, input):
        conv1 = self.conv1(input)
        x = self.pooling(conv1)

        conv2 = self.conv2(x)
        x = self.pooling(conv2)

        conv3 = self.conv3(x)
        x = self.pooling(conv3)

        conv4 = self.conv4(x)
        x = self.pooling(conv4)

        conv5 = self.conv5(x)

        x = self.upsampling(conv5)
        x = torch.cat([x, conv4], dim=1)
        conv6 = self.conv6(x)

        x = self.upsampling(conv6)
        x = torch.cat([x, conv3], dim=1)
        conv7 = self.conv7(x)

        x = self.upsampling(conv7)
        x = torch.cat([x, conv2], dim=1)
        conv8 = self.conv8(x)

        x = self.upsampling(conv8)

        x = torch.cat([x, conv1], dim=1)

        conv9 = self.conv9(x)

        x = self.conv10(conv9)
        return x
