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
from torchvision.utils import save_image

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
   "scottish_female", "scottish_male", "southern_female", "southern_male", "welsh_female", "welsh_male",
       
]


device = torch.device('cpu') 
print(f"Using device: {device}", flush=True)

sample_dir = "real_samples"


mel_pipeline = torch.nn.Sequential(
    T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=512, n_mels=N_MELS),
    T.AmplitudeToDB()
)

def normalize(spec_db):
    # matching the generator's Tanh
    return torch.clamp((spec_db + TOP_DB) / TOP_DB, 0.0, 1.0) * 2 - 1

def denormalize(x):
    # denormalizing -1 to 1 values to convert to audio
    return (x + 1) / 2 * TOP_DB - TOP_DB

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
        loader = DataLoader(ds, batch_size=2, collate_fn=collate_spectrograms)
        loader_iter = iter(loader)
        chunks.append(next(loader_iter))
    return torch.cat(chunks)

spectrograms = build_spectrogram_cache()

print(spectrograms.shape)


# Build inverse transforms once
inverse_mel = T.InverseMelScale(n_stft=N_FFT // 2 + 1, n_mels=N_MELS, sample_rate=SAMPLE_RATE)
griffin_lim = T.GriffinLim(n_fft=N_FFT, hop_length=512, power=2.0)  # MelSpectrogram default power=2
for i, spec in enumerate(spectrograms):
        save_image(spec, f"real_samples/{CONFIGS[int(i/2)]}_spec.png")
        power_spec = AF.DB_to_amplitude(denormalize(spec), ref=1.0, power=1.0) 
        linear_spec = inverse_mel(power_spec)
        waveform_output = griffin_lim(linear_spec)
        waveform_output = waveform_output / waveform_output.abs().amax().clamp_min(1e-8) * 0.9
        sf.write(os.path.join(sample_dir, f"{CONFIGS[int(i/2)]}_output.wav"), waveform_output.squeeze(0).numpy(), SAMPLE_RATE)
