"""Uses pre-trained wasserstein GAN generator to generate british samples"""

import os
import soundfile as sf
from torchvision.utils import save_image
import torch
import torchaudio.functional as AF
import torchaudio.transforms as T
import torch.nn as nn

#Constants for audio processing
SAMPLE_RATE = 48000
N_FFT = 1024
N_MELS = 64
TOP_DB = 80.0

device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') 
print(f"Using device: {device}", flush=True)

sample_dir = "generated_samples"

#building model skeleton
generator = nn.Sequential(
        nn.Linear(100, 192 * 4 * 59),
        nn.Unflatten(1, (192, 4, 59)),
        nn.BatchNorm2d(192), nn.ReLU(),
        nn.ConvTranspose2d(192, 128, 4, stride=2, padding=1),
        nn.BatchNorm2d(128), nn.ReLU(),
        nn.ConvTranspose2d(128, 96, 4, stride=2, padding=1),
        nn.BatchNorm2d(96), nn.ReLU(),
        nn.ConvTranspose2d(96, 64, 4, stride=2, padding=1),
        nn.BatchNorm2d(64), nn.ReLU(),
        nn.ConvTranspose2d(64, 1, 4, stride=2, padding=1),
        nn.Upsample(size=(64, 938), mode="bilinear", align_corners=False),
        nn.Tanh()).to(device)

#loading pre-trained weights
state_dict = torch.load("wgan_generator.pt", weights_only=True, map_location='cpu')
generator.load_state_dict(state_dict)
generator.eval()

def noise(batch_size):
    """generates random noise input for generator"""
    return torch.randn(batch_size, 100, device=device)


def denormalize(x):
    """denormalizes spectrogram for audio conversion"""
    return (x + 1) / 2 * TOP_DB - TOP_DB

# spectrogram -> audio models
inverse_mel = T.InverseMelScale(n_stft=N_FFT // 2 + 1, n_mels=N_MELS, sample_rate=SAMPLE_RATE)
griffin_lim = T.GriffinLim(n_fft=N_FFT, hop_length=512, power=2.0)  # MelSpectrogram default power=2

def plot_samples():
    """Generates 10 spectrograms, converts to audio"""
    generator.eval()

    #generate 10 specs
    with torch.no_grad():
        sample_specs = generator(noise(10)).cpu()

    generator.train()

    #save specs, convert to audio and save
    for i, spec in enumerate(sample_specs):
        save_image(spec, f"generated_samples/{i}_spec.png")
        power_spec = AF.DB_to_amplitude(denormalize(spec), ref=1.0, power=1.0) 
        linear_spec = inverse_mel(power_spec)
        waveform_output = griffin_lim(linear_spec)
        waveform_output = waveform_output / waveform_output.abs().amax().clamp_min(1e-8) * 0.9
        sf.write(os.path.join(sample_dir, f"{i}_output.wav"), waveform_output.squeeze(0).numpy(), SAMPLE_RATE)

plot_samples()