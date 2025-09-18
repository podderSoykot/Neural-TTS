"""Minimal vocoder stub. For real use, take official HiFi-GAN implementation or use pretrained weights."""
import torch
import torch.nn as nn


class SimpleVocoder(nn.Module):
def __init__(self, n_mels=80):
super().__init__()
self.net = nn.Sequential(
nn.Conv1d(n_mels, 512, kernel_size=7, padding=3),
nn.ReLU(),
nn.Conv1d(512, 256, kernel_size=7, padding=3),
nn.ReLU(),
nn.Conv1d(256, 1, kernel_size=7, padding=3),
nn.Tanh()
)
def forward(self, mel):
# mel: B x n_mels x T
audio = self.net(mel)
return audio.squeeze(1)


if __name__ == '__main__':
v = SimpleVocoder()
mel = torch.randn(2, 80, 200)
audio = v(mel)
print(audio.shape) # (B, T)