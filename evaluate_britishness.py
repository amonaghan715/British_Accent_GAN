import os
import io
import argparse

import soundfile as sf
import torchaudio
import torch
import torchaudio.functional as AF
import torchaudio.transforms as T
import torch.nn as nn
from datasets import Audio, load_dataset
from torch.utils.data import DataLoader

parser = argparse.ArgumentParser()
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--sample-every", type=int, default=5)
parser.add_argument("--out-dir", default=".")
args = parser.parse_args()

SAMPLE_RATE = 48000
N_FFT = 1024
N_MELS = 64
TOP_DB = 80.0 

CONFIGS = [
    "northern_male"
]


device = torch.device('cpu') 
print(f"Using device: {device}", flush=True)

sample_dir = "samples"

critic = nn.Sequential(
        nn.Conv2d(1, 128, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
        nn.Conv2d(128, 256, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
        nn.Conv2d(256, 256, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
        nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(), nn.Linear(256 * 4 * 4, 64), nn.LeakyReLU(0.2),
        nn.Linear(64, 1)).to(device)


state_dict = torch.load("critic.pt", weights_only=True, map_location='cpu')
critic.load_state_dict(state_dict)
critic.eval()

mel_pipeline = torch.nn.Sequential(
    T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=512, n_mels=N_MELS),
    T.AmplitudeToDB()
)

def normalize(spec_db):
    # matching the generator's Tanh
    return torch.clamp((spec_db + TOP_DB) / TOP_DB, 0.0, 1.0) * 2 - 1

def collate_spectrograms(examples):
    return torch.stack([audio_to_spectrogram(ex["audio"]["bytes"]) for ex in examples])

def audio_to_spectrogram(audio_bytes):
    # Decode the raw file bytes
    data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(data.T).mean(dim=0, keepdim=True)
    if sr != SAMPLE_RATE:
        waveform = AF.resample(waveform, sr, SAMPLE_RATE)

    # Trim or pad waveform to 10 seconds
    target_len = SAMPLE_RATE * 10

    if waveform.shape[-1] > target_len:
        waveform = waveform[..., :target_len]

    elif waveform.shape[-1] < target_len:
        pad_len = target_len - waveform.shape[-1]
        waveform = torch.nn.functional.pad(waveform, (0, pad_len), mode="constant", value=0.0)

    spec_db = mel_pipeline(waveform)
    return normalize(spec_db - spec_db.amax().clamp_min(-20.0))

def build_spectrogram_cache():
    # Stream each config and compute spectrograms once
    chunks = []
    for config in CONFIGS:
        ds = load_dataset("ylacombe/english_dialects", config, split="train", streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))
        loader = DataLoader(ds, batch_size=100, collate_fn=collate_spectrograms)
        loader_iter = iter(loader)
        chunks.append(next(loader_iter))
    return torch.cat(chunks)

spectrograms = build_spectrogram_cache()

# waveform, sr = torchaudio.load("american.wav")
# if sr != SAMPLE_RATE:
#     waveform = AF.resample(waveform, sr, SAMPLE_RATE)

# # Trim or pad waveform to 10 seconds
# target_len = SAMPLE_RATE * 10

# if waveform.shape[-1] > target_len:
#     waveform = waveform[..., :target_len]

# elif waveform.shape[-1] < target_len:
#     pad_len = target_len - waveform.shape[-1]
#     waveform = torch.nn.functional.pad(waveform, (0, pad_len), mode="constant", value=0.0)

# spec_db = mel_pipeline(waveform)

# spec_norm = normalize(spec_db - spec_db.amax().clamp_min(-20.0))


result = critic(spectrograms.to(device)).mean()

print(result)