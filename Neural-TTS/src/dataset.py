"""Simple PyTorch dataset returning phoneme sequences and target mel spectrograms."""
import os
from typing import List
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from .preprocess import wav_to_mel


class TTSDataset(Dataset):
def __init__(self, metadata_path='data/metadata.csv', max_items=None):
with open(metadata_path, 'r', encoding='utf-8') as f:
lines = f.readlines()
if max_items:
lines = lines[:max_items]
self.items = [l.strip().split('|') for l in lines]


def __len__(self):
return len(self.items)


def __getitem__(self, idx):
wav_path, text, phones = self.items[idx]
mel = wav_to_mel(wav_path)
# Simple convert phones -> int sequence (very naive)
phone_ids = [ord(c) for c in phones[:200]]
phone_ids = torch.LongTensor(phone_ids)
mel = torch.FloatTensor(mel)
return {'phones': phone_ids, 'mel': mel}




def collate_fn(batch: List[dict]):
# naive collate: pad phones and mels
phones = [b['phones'] for b in batch]
mels = [b['mel'] for b in batch]
phones_p = torch.nn.utils.rnn.pad_sequence(phones, batch_first=True, padding_value=0)
# For mels we pad on time axis (axis=1)
max_frames = max(m.shape[1] for m in mels)
mel_p = torch.zeros(len(mels), mels[0].shape[0], max_frames)
for i, m in enumerate(mels):
mel_p[i, :, :m.shape[1]] = m
return phones_p, mel_p




if __name__ == '__main__':
ds = TTSDataset()
dl = DataLoader(ds, batch_size=2, collate_fn=collate_fn)
for p, m in dl:
print(p.shape, m.shape)
break