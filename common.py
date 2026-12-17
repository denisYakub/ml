from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

SR = 22050
DURATION = 4.0
N_SAMPLES = int(SR * DURATION)
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 512

CLASSES = [
    "air_conditioner", "car_horn", "children_playing", "dog_bark", "drilling",
    "engine_idling", "gun_shot", "jackhammer", "siren", "street_music",
]


def fix_length(y: np.ndarray, n: int = N_SAMPLES) -> np.ndarray:
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    return y[:n]


def load_audio(path: str) -> np.ndarray:
    import librosa

    y, _ = librosa.load(path, sr=SR, mono=True)
    return y.astype(np.float32)


def log_mel(y: np.ndarray) -> np.ndarray:
    import librosa

    y = fix_length(y)
    mel = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS, power=2.0
    )
    return librosa.power_to_db(mel, ref=1.0, amin=1e-10, top_db=None).astype(np.float32)


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class AudioCNN(nn.Module):

    def __init__(self, n_classes: int = 10, widths=(32, 64, 128, 256), dropout: float = 0.3):
        super().__init__()
        self.input_bn = nn.BatchNorm2d(1)
        blocks, c_in = [], 1
        for w in widths:
            blocks.append(conv_block(c_in, w))
            c_in = w
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c_in, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_bn(x)
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


if __name__ == "__main__":
    model = AudioCNN()
    n_params = sum(p.numel() for p in model.parameters())
    out = model(torch.randn(2, 1, N_MELS, 173))
    print(f"parameters: {n_params:,}; output shape: {tuple(out.shape)}")
