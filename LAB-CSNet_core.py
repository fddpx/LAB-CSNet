import torch
import torch.nn as nn


def rgb_to_lab_normalized(rgb):

    if rgb.ndim != 4 or rgb.size(1) != 3:
        raise ValueError(
            f"LAB-CSNet expects RGB input with shape [N, 3, H, W], got {tuple(rgb.shape)}"
        )

    rgb = rgb.float().clamp(0.0, 1.0)

    threshold = 0.04045
    linear_rgb = torch.where(
        rgb > threshold,
        torch.pow((rgb + 0.055) / 1.055, 2.4),
        rgb / 12.92
    )

    r = linear_rgb[:, 0:1]
    g = linear_rgb[:, 1:2]
    b = linear_rgb[:, 2:3]

    x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b

    x = x / 0.95047
    y = y / 1.00000
    z = z / 1.08883

    delta = 6.0 / 29.0
    delta3 = delta ** 3
    linear_scale = 1.0 / (3.0 * delta * delta)
    offset = 4.0 / 29.0

    def f_lab(t):
        return torch.where(
            t > delta3,
            torch.pow(torch.clamp(t, min=0.0), 1.0 / 3.0),
            linear_scale * t + offset
        )

    fx = f_lab(x)
    fy = f_lab(y)
    fz = f_lab(z)

    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)

    l_norm = l_star.clamp(0.0, 100.0) / 50.0 - 1.0
    a_norm = a_star.clamp(-128.0, 127.0) / 128.0
    b_norm = b_star.clamp(-128.0, 127.0) / 128.0

    return torch.cat([l_norm, a_norm, b_norm], dim=1)


class ConvBNAct(nn.Sequential):

    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=None):
        if padding is None:
            padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )


class ColorLiteBlock(nn.Module):

    def __init__(self, in_channels, out_channels, expand_ratio=4, stride=1):
        super().__init__()
        hidden_channels = int(round(in_channels * expand_ratio))
        self.use_residual = stride == 1 and in_channels == out_channels

        self.expand = (
            ConvBNAct(in_channels, hidden_channels, kernel_size=1, stride=1, padding=0)
            if hidden_channels != in_channels
            else nn.Identity()
        )
        self.depthwise = nn.Sequential(
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=hidden_channels,
                bias=False
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(inplace=True)
        )
        self.project = nn.Sequential(
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        out = self.expand(x)
        out = self.depthwise(out)
        out = self.project(out)
        if self.use_residual:
            out = x + out
        return out


class StructureLiteBlock(nn.Module):

    def __init__(self, in_channels, out_channels, expand_ratio=4, stride=1):
        super().__init__()
        hidden_channels = int(round(in_channels * expand_ratio))
        if hidden_channels % 2 != 0:
            hidden_channels += 1

        self.branch1_channels = hidden_channels // 2
        self.branch2_channels = hidden_channels - self.branch1_channels
        self.use_residual = stride == 1 and in_channels == out_channels

        self.expand = (
            ConvBNAct(in_channels, hidden_channels, kernel_size=1, stride=1, padding=0)
            if hidden_channels != in_channels
            else nn.Identity()
        )

        self.depthwise_3x3 = nn.Sequential(
            nn.Conv2d(
                self.branch1_channels,
                self.branch1_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=self.branch1_channels,
                bias=False
            ),
            nn.BatchNorm2d(self.branch1_channels),
            nn.SiLU(inplace=True)
        )

        self.depthwise_5x5 = nn.Sequential(
            nn.Conv2d(
                self.branch2_channels,
                self.branch2_channels,
                kernel_size=5,
                stride=stride,
                padding=2,
                groups=self.branch2_channels,
                bias=False
            ),
            nn.BatchNorm2d(self.branch2_channels),
            nn.SiLU(inplace=True)
        )

        self.project = nn.Sequential(
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        expanded = self.expand(x)
        part1, part2 = torch.split(
            expanded,
            [self.branch1_channels, self.branch2_channels],
            dim=1
        )
        part1 = self.depthwise_3x3(part1)
        part2 = self.depthwise_5x5(part2)
        out = torch.cat([part1, part2], dim=1)
        out = self.project(out)
        if self.use_residual:
            out = x + out
        return out


class LiteDownsampleBlock(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=kernel_size,
                stride=2,
                padding=padding,
                groups=in_channels,
                bias=False
            ),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class ColorBackbone(nn.Module):

    def __init__(self):
        super().__init__()
        self.stem = ConvBNAct(2, 24, kernel_size=3, stride=2)

        self.stage1 = nn.Sequential(
            LiteDownsampleBlock(24, 40, kernel_size=3),
            ColorLiteBlock(40, 40, expand_ratio=2, stride=1),
            ColorLiteBlock(40, 40, expand_ratio=2, stride=1)
        )

        self.stage2 = nn.Sequential(
            LiteDownsampleBlock(40, 72, kernel_size=3),
            ColorLiteBlock(72, 72, expand_ratio=4, stride=1),
            ColorLiteBlock(72, 72, expand_ratio=4, stride=1),
            ColorLiteBlock(72, 72, expand_ratio=4, stride=1)
        )

        self.stage3 = nn.Sequential(
            LiteDownsampleBlock(72, 144, kernel_size=3),
            ColorLiteBlock(144, 144, expand_ratio=4, stride=1),
            ColorLiteBlock(144, 144, expand_ratio=4, stride=1),
            ColorLiteBlock(144, 144, expand_ratio=4, stride=1),
            ColorLiteBlock(144, 144, expand_ratio=4, stride=1)
        )

        self.head = ConvBNAct(144, 512, kernel_size=1, stride=1, padding=0)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, ab):
        x = self.stem(ab)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.head(x)
        return self.pool(x).flatten(1)


class FixedSobelGradient(nn.Module):

    def __init__(self):
        super().__init__()
        self.sobel = nn.Conv2d(1, 2, kernel_size=3, stride=1, padding=1, bias=False)

        kernel_x = torch.tensor(
            [[-1.0, 0.0, 1.0],
             [-2.0, 0.0, 2.0],
             [-1.0, 0.0, 1.0]],
            dtype=torch.float32
        )
        kernel_y = torch.tensor(
            [[-1.0, -2.0, -1.0],
             [ 0.0,  0.0,  0.0],
             [ 1.0,  2.0,  1.0]],
            dtype=torch.float32
        )

        with torch.no_grad():
            self.sobel.weight[0, 0].copy_(kernel_x)
            self.sobel.weight[1, 0].copy_(kernel_y)
        self.sobel.weight.requires_grad_(False)

    def forward(self, l_channel):
        gradients = self.sobel(l_channel)
        gx = gradients[:, 0:1]
        gy = gradients[:, 1:2]
        magnitude = torch.sqrt(gx * gx + gy * gy + 1e-6)
        return torch.tanh(0.5 * magnitude)


class StructureBackbone(nn.Module):

    def __init__(self):
        super().__init__()
        self.stem = ConvBNAct(2, 24, kernel_size=3, stride=2)

        self.stage1 = nn.Sequential(
            LiteDownsampleBlock(24, 40, kernel_size=3),
            StructureLiteBlock(40, 40, expand_ratio=2, stride=1),
            StructureLiteBlock(40, 40, expand_ratio=2, stride=1)
        )

        self.stage2 = nn.Sequential(
            LiteDownsampleBlock(40, 72, kernel_size=3),
            StructureLiteBlock(72, 72, expand_ratio=4, stride=1),
            StructureLiteBlock(72, 72, expand_ratio=4, stride=1),
            StructureLiteBlock(72, 72, expand_ratio=4, stride=1)
        )

        self.stage3 = nn.Sequential(
            LiteDownsampleBlock(72, 144, kernel_size=3),
            StructureLiteBlock(144, 144, expand_ratio=4, stride=1),
            StructureLiteBlock(144, 144, expand_ratio=4, stride=1),
            StructureLiteBlock(144, 144, expand_ratio=4, stride=1),
            StructureLiteBlock(144, 144, expand_ratio=4, stride=1)
        )

        self.head = ConvBNAct(144, 512, kernel_size=1, stride=1, padding=0)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, structure_input):
        x = self.stem(structure_input)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.head(x)
        return self.pool(x).flatten(1)


class AdaptiveChannelFusion(nn.Module):

    def __init__(self, feature_dim=512, hidden_dim=256):
        super().__init__()
        self.feature_dim = feature_dim
        self.gate = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, feature_dim * 2)
        )

    def forward(self, color_feature, structure_feature):
        gate_input = torch.cat([color_feature, structure_feature], dim=1)
        gate_logits = self.gate(gate_input)
        gate_logits = gate_logits.view(-1, 2, self.feature_dim)

        channel_weights = torch.softmax(gate_logits, dim=1)
        color_weights = channel_weights[:, 0, :]
        structure_weights = channel_weights[:, 1, :]

        fused = (
            color_weights * color_feature
            + structure_weights * structure_feature
        )

        summary_weights = channel_weights.mean(dim=2)
        return fused, summary_weights


class LABCSNet(nn.Module):

    def __init__(self, num_classes=5, dropout=0.20):
        super().__init__()
        self.color_backbone = ColorBackbone()
        self.structure_gradient = FixedSobelGradient()
        self.structure_backbone = StructureBackbone()
        self.color_projection = nn.Sequential(
            nn.LayerNorm(512),
            nn.SiLU(inplace=True),
        )
        self.structure_projection = nn.Sequential(
            nn.LayerNorm(512),
            nn.SiLU(inplace=True),
        )
        self.fusion = AdaptiveChannelFusion(feature_dim=512, hidden_dim=256)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )
        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):

                if module.weight.requires_grad:
                    nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None and module.bias.requires_grad:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def extract_features(self, rgb):
        lab = rgb_to_lab_normalized(rgb)
        ab_channels = lab[:, 1:3]
        l_channel = lab[:, 0:1]
        gradient_channel = self.structure_gradient(l_channel)
        structure_input = torch.cat([l_channel, gradient_channel], dim=1)

        color_feature = self.color_backbone(ab_channels)
        structure_feature = self.structure_backbone(structure_input)
        color_feature = self.color_projection(color_feature)
        structure_feature = self.structure_projection(structure_feature)
        fused_feature, fusion_weights = self.fusion(color_feature, structure_feature)
        return fused_feature, fusion_weights

    def forward(self, rgb, return_fusion_weights=False):
        feature, fusion_weights = self.extract_features(rgb)
        logits = self.classifier(feature)
        if return_fusion_weights:
            return logits, fusion_weights
        return logits
