"""CRNN: 7 conv blocks -> 2x BiLSTM -> self-attention -> one set of character scores per timestep."""
import torch
from torch import nn


class ConvBlock(nn.Module):
    """1-2 conv layers with a skip connection, then max-pooling.

    skip: "after_first" (conv1 changes the channel count, the skip wraps conv2),
    "none" (one conv, no skip) or "wrap_both" (channels stay equal, the skip wraps both convs).
    """

    def __init__(self, c_in, c_out, pool, skip, dropout):
        super().__init__()
        self.skip = skip
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        if skip != "none":
            self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(c_out)
        self.pool = nn.MaxPool2d(pool)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = torch.relu(self.bn1(self.conv1(x)))
        if self.skip != "none":
            y = torch.relu(self.bn2(self.conv2(y)) + (y if self.skip == "after_first" else x))
        return self.drop(self.pool(y))


class CNN(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.blocks = nn.ModuleList([
            # halve height and width: 128x1920 -> 16x240
            ConvBlock(1, 32, (2, 2), "after_first", dropout),
            ConvBlock(32, 64, (2, 2), "after_first", dropout),
            ConvBlock(64, 128, (2, 2), "after_first", dropout),
            # halve height only: 16x240 -> 1x240, so 240 timesteps are left for CTC
            ConvBlock(128, 256, (2, 1), "none", dropout),
            ConvBlock(256, 256, (2, 1), "wrap_both", dropout),
            ConvBlock(256, 256, (2, 1), "wrap_both", dropout),
            ConvBlock(256, 256, (2, 1), "wrap_both", 0.0),
        ])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x.squeeze(2).transpose(1, 2)  # (B, C, 1, T) -> (B, T, C)


class CRNN(nn.Module):
    def __init__(self, num_classes, dropout=0.2):
        super().__init__()
        self.cnn = CNN(dropout)
        self.rnn = nn.LSTM(256, 128, num_layers=2, bidirectional=True, batch_first=True, dropout=dropout)
        self.attention = nn.MultiheadAttention(256, 4, dropout=0.1, batch_first=True)
        self.attn_norm = nn.LayerNorm(256)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, images, lengths):
        """images (B, 1, 128, 1920), lengths = timesteps that hold ink -> logits (B, 240, num_classes)."""
        x, _ = self.rnn(self.cnn(images))
        padding = torch.arange(x.shape[1], device=x.device)[None] >= lengths[:, None]
        attended, _ = self.attention(x, x, x, key_padding_mask=padding, need_weights=False)
        return self.classifier(self.attn_norm(x + attended))
