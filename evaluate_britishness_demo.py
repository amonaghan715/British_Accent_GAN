"""Uses pre-trained Wasserstein GAN critic to compute 'realness'
score for demo audios"""

import torchaudio
import torch
import torchaudio.functional as AF
import torchaudio.transforms as T
import torch.nn as nn
from pathlib import Path
from torchvision.utils import save_image

#Constants for audio processing
SAMPLE_RATE = 48000
N_FFT = 1024
N_MELS = 64
TOP_DB = 80.0 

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


directory = Path("demo_samples")

#iterate through demo files
for file in directory.iterdir():

    #open waveforms
    waveform, sr = torchaudio.load(f"demo_samples/{file.name}")
    if sr != SAMPLE_RATE:
        waveform = AF.resample(waveform, sr, SAMPLE_RATE)

    # # Trim or pad waveform to 10 seconds
    target_len = SAMPLE_RATE * 10

    if waveform.shape[-1] > target_len:
        waveform = waveform[..., :target_len]

    elif waveform.shape[-1] < target_len:
        pad_len = target_len - waveform.shape[-1]
        waveform = torch.nn.functional.pad(waveform, (0, pad_len), mode="constant", value=0.0)


    # convert to spectrogram
    spec_db = mel_pipeline(waveform)

    spec_norm = normalize(spec_db - spec_db.amax().clamp_min(-20.0))

    save_image(spec_norm, f"demo_samples/{file.name[:-4]}_spec.png")

    #compute realness score for demo audio
    result = critic(spec_norm.unsqueeze(0).to(device)).detach().numpy()

    print(f'{file.name}: {result}')