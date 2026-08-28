# ############################################################### #
# TASK 2: Model Architecture                                             #
# ############################################################### #
# This file contains the UNet model architecture for this task. See additional justification on the REPORT.md file.
# It was prepared as part of GISTDA's Take-Home Examination – Part 4.
# **Author**: Parinda Pannoon (ปะรินดา พานนูน)


import torch
from torch import nn
from torch.nn import functional as F

# Basic convolution block: applies two consecutive 3×3 convolutions
class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False), # Padding=1 preserves the spatial dimensions
            nn.BatchNorm2d(out_channels), # Batch Normalization
            nn.ReLU(inplace=True), # ReLU activation
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

# This class uses for the downsampling block/Encoder of the UNet architecture.
class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        # Reduces the spatial resolution by max pooling of 2.
        self.block = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

# This class uses for the upsampling block/Decoder of the UNet architecture.
class Up(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = DoubleConv(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # Interpolation makes the model work with input sizes not divisible by 16.
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat((skip, x), dim=1))

# U-Net architecture
# The architecture for a 4-channel input (R, G, B, NIR) and for 2 output classes (cloud and non-cloud).
class UNet(nn.Module):
    def __init__(self, base_channels: int = 4, num_classes: int = 2) -> None:
        super().__init__()
        c = base_channels
        # Encoder
        self.inc = DoubleConv(4, c)
        self.down1 = Down(c, c * 2)
        self.down2 = Down(c * 2, c * 4)
        self.down3 = Down(c * 4, c * 8)
        self.down4 = Down(c * 8, c * 16)
        # Decoder
        self.up1 = Up(c * 16, c * 8, c * 8)
        self.up2 = Up(c * 8, c * 4, c * 4)
        self.up3 = Up(c * 4, c * 2, c * 2)
        self.up4 = Up(c * 2, c, c)
        self.output = nn.Conv2d(c, num_classes, kernel_size=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 4:
            raise ValueError("Expected input with shape (batch, 4, height, width).")
        size = x.shape[-2:]
        
        # Encoder (downsampling)
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        # Decoder (upsampling)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x3, x2)
        x = self.up4(x, x1)
        logits = self.output(x)
        
        # Ensure the prediction has the same height and width as the original input image.
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)

