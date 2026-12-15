import torch
from torch.utils.data import DataLoader
from datasets import load_dataset, Audio
from torch.utils.data.sampler import BatchSampler, RandomSampler
import torchaudio
import torchaudio.transforms as T
from torchvision.utils import save_image
from huggingface_hub import hf_hub_download


waveform, sample_rate = torchaudio.load("audio_1.wav")

sample_rate = 48000
n_fft = 1024
n_mels = 64

mel_pipeline = torch.nn.Sequential(
    T.MelSpectrogram(sample_rate=sample_rate, n_fft=1024, hop_length=512, n_mels=64),
    T.AmplitudeToDB()
)

spec_db = mel_pipeline(waveform)
spec_norm = (spec_db - spec_db.min()) / (spec_db.max() - spec_db.min() + 1e-8)

# # Save as PNG (saves first channel if stereo)
save_image(spec_norm[0], "spectrogram_1.png")

inverse_mel = T.InverseMelScale(
    n_stft=n_fft // 2 + 1, 
    n_mels=n_mels, 
    sample_rate=sample_rate
)
linear_spec = inverse_mel(spec_db)

# 2. Reconstruct waveform
griffin_lim = T.GriffinLim(n_fft=n_fft, power=1.0)
waveform_output = griffin_lim(linear_spec)

torchaudio.save("output_1.wav", waveform_output, sample_rate)
