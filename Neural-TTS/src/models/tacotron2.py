"""Minimal Tacotron-like model stub. Replace with a full implementation or import from a library."""
import torch
import torch.nn as nn


class SimpleEncoder(nn.Module):
def __init__(self, vocab_size=256, emb_dim=512):
super().__init__()
self.embedding = nn.Embedding(vocab_size, emb_dim)
self.conv = nn.Sequential(
nn.Conv1d(emb_dim, emb_dim, 5, padding=2),
nn.ReLU(),
nn.Conv1d(emb_dim, emb_dim, 5, padding=2),
nn.ReLU()
)
def forward(self, phones):
x = self.embedding(phones).transpose(1,2) # B x C x T
return self.conv(x).transpose(1,2) # B x T x C


class SimpleDecoder(nn.Module):
def __init__(self, enc_dim=512, n_mels=80):
super().__init__()
self.lstm = nn.LSTM(enc_dim, 512, batch_first=True, bidirectional=True)
self.linear = nn.Linear(1024, n_mels)
def forward(self, enc):
o, _ = self.lstm(enc)
mel = self.linear(o)
return mel.transpose(1,2) # B x n_mels x T


class TacotronLite(nn.Module):
def __init__(self):
super().__init__()
self.encoder = SimpleEncoder()
self.decoder = SimpleDecoder()
def forward(self, phones):
enc = self.encoder(phones)
mel = self.decoder(enc)
return mel


if __name__ == '__main__':
model = TacotronLite()
phones = torch.randint(0, 100, (2, 50))
mel = model(phones)
print(mel.shape) # expected (B, n_mels, T)