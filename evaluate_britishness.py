"""Uses pre-trained Wasserstein GAN critic to compute an average 'realness'
score for a batch of data"""

import io
import soundfile as sf
import torch
import torchaudio.functional as AF
import torchaudio.transforms as T
import torch.nn as nn
from datasets import Audio, load_dataset
from torch.utils.data import DataLoader

#Constants for audio processing
SAMPLE_RATE = 48000
N_FFT = 1024
N_MELS = 64
TOP_DB = 80.0 

#Dataset split to be downloaded
CONFIGS = [
    "welsh_male"
]

device = torch.device('cpu') 
print(f"Using device: {device}", flush=True)

#building model skeleton
critic = nn.Sequential(
        nn.Conv2d(1, 128, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
        nn.Conv2d(128, 256, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
        nn.Conv2d(256, 256, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
        nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(), nn.Linear(256 * 4 * 4, 64), nn.LeakyReLU(0.2),
        nn.Linear(64, 1)).to(device)

#loading pre-trained weights
state_dict = torch.load("critic.pt", weights_only=True, map_location='cpu')
critic.load_state_dict(state_dict)
critic.eval()

# audio -> spectrogram model
mel_pipeline = torch.nn.Sequential(
    T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=512, n_mels=N_MELS),
    T.AmplitudeToDB()
)

def normalize(spec_db):
    """normalizes spectrograms to match the generator's activation"""
    return torch.clamp((spec_db + TOP_DB) / TOP_DB, 0.0, 1.0) * 2 - 1


def collate_spectrograms(examples):
    """stacks spectrograms"""
    return torch.stack([audio_to_spectrogram(ex["audio"]["bytes"]) for ex in examples])

def audio_to_spectrogram(audio_bytes):
    """converts from audio bytes to spectrogram"""

    # Decode the raw file bytes
    data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(data.T).mean(dim=0, keepdim=True)
    if sr != SAMPLE_RATE:
        waveform = AF.resample(waveform, sr, SAMPLE_RATE)

    # Trim or extend waveform to 10 seconds
    target_len = SAMPLE_RATE * 10

    if waveform.shape[-1] > target_len:
        waveform = waveform[..., :target_len]

    elif waveform.shape[-1] < target_len:
        pad_len = target_len - waveform.shape[-1]
        waveform = torch.nn.functional.pad(waveform, (0, pad_len), mode="constant", value=0.0)

    # Convert to spectrogram and normalize
    spec_db = mel_pipeline(waveform)
    return normalize(spec_db - spec_db.amax().clamp_min(-20.0))

def build_spectrogram_cache():
    """downloads data and converts to spectrograms, only done once"""

    chunks = []
    for config in CONFIGS:

        #download data
        ds = load_dataset("ylacombe/english_dialects", config, split="train", streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))

        #convert to spec, pass to data loader
        loader = DataLoader(ds, batch_size=100, collate_fn=collate_spectrograms)
        loader_iter = iter(loader)
        chunks.append(next(loader_iter))

    #concatenate configs
    return torch.cat(chunks)

spectrograms = build_spectrogram_cache()

#get average realness score across samples
result = critic(spectrograms.to(device)).mean()

print(result.detach().numpy())