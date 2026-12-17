"""Trains a wasserstein DCGAN on a dataset of british speech"""

import argparse
import io
import os
import soundfile as sf
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio.functional as AF
import torchaudio.transforms as T
from datasets import Audio, load_dataset
from torch.utils.data import DataLoader

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=200)
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--sample-every", type=int, default=5)
parser.add_argument("--out-dir", default=".")
parser.add_argument("--num-workers", type=int, default=4)
parser.add_argument("--spec-cache", default="spectrograms_wgan_relative.pt",
                    help="precomputed spectrograms; built on first run (streams the dataset, no HF disk cache)")
parser.add_argument("--n-critic", type=int, default=5)
parser.add_argument("--lambda-gp", type=float, default=10.0)
parser.add_argument("--lr", type=float, default=0.0001)
parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
args = parser.parse_args()
if min(args.batch_size, args.n_critic, args.epochs, args.sample_every) < 1:
    parser.error("batch size, n-critic, epochs and sample-every must be positive")

device = torch.device(('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if args.device == 'auto' else args.device)
print(f"Using device: {device}", flush=True)

#Constants for audio processing
SAMPLE_RATE = 48000
N_FFT = 1024
N_MELS = 64
TOP_DB = 80.0  

sample_dir = os.path.join(args.out_dir, "samples")
os.makedirs(sample_dir, exist_ok=True)

# audio -> spectrogram model
mel_pipeline = torch.nn.Sequential(
    T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=512, n_mels=N_MELS),
    T.AmplitudeToDB()
)

#Dataset splits to be downloaded
CONFIGS = [
    "midlands_female", "midlands_male", "northern_female", "northern_male",
    "scottish_female", "scottish_male", "southern_female", "southern_male", "welsh_female", "welsh_male",
]


def normalize(spec_db):
    """normalizes spectrograms to match the generator's activation"""
    return torch.clamp((spec_db + TOP_DB) / TOP_DB, 0.0, 1.0) * 2 - 1


def denormalize(x):
    """denormalizes -1 to 1 spectrogram for audio conversion"""
    return (x + 1) / 2 * TOP_DB - TOP_DB


def audio_to_spectrogram(audio_bytes):
    """converts from audio bytes to spectrogram"""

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

    # Convert to spectrogram and normalize
    spec_db = mel_pipeline(waveform)
    return normalize(spec_db - spec_db.amax().clamp_min(-20.0))


def collate_spectrograms(examples):
    """stacks specs"""
    return torch.stack([audio_to_spectrogram(ex["audio"]["bytes"]) for ex in examples]).half()


def build_spectrogram_cache():
    """downloads data and converts to spectrograms, only done once"""
    chunks = []
    for config in CONFIGS:
        # download data
        ds = load_dataset("ylacombe/english_dialects", config, split="train", streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))

        #convert to spec, pass to data loader
        loader = DataLoader(ds, batch_size=64, collate_fn=collate_spectrograms,
                        num_workers=min(args.num_workers, ds.num_shards))
        chunks.extend(loader)
    return torch.cat(chunks)

#only loads spectrograms once
spec_cache = os.path.join(args.out_dir, args.spec_cache)
if os.path.exists(spec_cache):
    spectrograms = torch.load(spec_cache, map_location="cpu")
    print(f"Loaded spectrogram cache {spec_cache}")
else:
    print("Precomputing spectrograms")
    spectrograms = build_spectrogram_cache()
    torch.save(spectrograms, spec_cache + ".tmp")
    os.replace(spec_cache + ".tmp", spec_cache)
    print(f"Saved spectrogram cache {spec_cache}")
print(f"Dataset size: {len(spectrograms)} clips, shape {tuple(spectrograms.shape[1:])}")

# Keep the cache on CPU and transfer only the current batch
num_batches = (len(spectrograms) + args.batch_size - 1) // args.batch_size
if num_batches == 0:
    raise ValueError("Empty spectrogram cache")

#defining critic (discriminator)
critic = nn.Sequential(
        nn.Conv2d(1, 128, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
        nn.Conv2d(128, 256, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
        nn.Conv2d(256, 256, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
        nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(), nn.Linear(256 * 4 * 4, 64), nn.LeakyReLU(0.2),
        nn.Linear(64, 1)).to(device)

# defining generator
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

#defining optimizer
c_optimizer = optim.Adam(critic.parameters(), lr=args.lr, betas=(0.0, 0.9))
g_optimizer = optim.Adam(generator.parameters(), lr=args.lr, betas=(0.0, 0.9))


def noise(batch_size):
    """generates random noise input for generator"""
    return torch.randn(batch_size, 100, device=device)


def gradient_penalty(real_data, fake_data):
    """Penalize deviations from a unit input gradient norm."""

    alpha = torch.rand(real_data.size(0), 1, 1, 1, device=device)
    interpolated = (alpha * real_data + (1 - alpha) * 
                    fake_data.detach()).requires_grad_(True)
    
    #generate realness scores for data
    scores = critic(interpolated)

    #generate gradient for training
    gradients = torch.autograd.grad(scores, interpolated,
                                    grad_outputs=torch.ones_like(scores),
                                    create_graph=True)[0]
    return ((gradients.flatten(1).norm(2, dim=1) - 1) ** 2).mean()


def critic_train_step(real_data, fake_data):
    """Update the critic and return loss, score gap and penalty"""
    c_optimizer.zero_grad()
    gap = critic(real_data).mean() - critic(fake_data.detach()).mean()
    gp = gradient_penalty(real_data, fake_data)
    loss = -gap + args.lambda_gp * gp
    loss.backward()
    c_optimizer.step()
    return loss.item(), gap.item(), gp.item()


def generator_train_step(fake_data):
    """Update the generator to maximize critic scores"""
    critic.requires_grad_(False)
    g_optimizer.zero_grad()
    loss = -critic(fake_data).mean()
    loss.backward()
    g_optimizer.step()
    critic.requires_grad_(True)
    return loss.item()

# spectrogram -> audio models
inverse_mel = T.InverseMelScale(n_stft=N_FFT // 2 + 1, n_mels=N_MELS, sample_rate=SAMPLE_RATE)
griffin_lim = T.GriffinLim(n_fft=N_FFT, hop_length=512, power=2.0)  # MelSpectrogram default power=2

def plot_samples(epoch):
    """Generates 5 spectrograms, converts to audio"""
    generator.eval()
    with torch.no_grad():
        sample_specs = generator(noise(5)).cpu()
    generator.train()
    for i, spec in enumerate(sample_specs):
        power_spec = AF.DB_to_amplitude(denormalize(spec), ref=1.0, power=1.0) 
        linear_spec = inverse_mel(power_spec)
        waveform_output = griffin_lim(linear_spec)
        sf.write(os.path.join(sample_dir, f"{epoch}_{i}_output.wav"), waveform_output.squeeze(0).numpy(), SAMPLE_RATE)


#trains WGAN for number of epochs (default 200)
critic_steps = 0
for epoch in range(args.epochs):

    perm = torch.randperm(len(spectrograms))
    c_losses, g_losses, gaps, penalties = [], [], [], []

    for b in range(num_batches):

        #get real data
        real_data = spectrograms[perm[b * args.batch_size:(b + 1) * args.batch_size]].to(device, dtype=torch.float32)
        n_samples = real_data.size(0)

        #generate fake data
        with torch.no_grad():
            fake_data = generator(noise(n_samples))

        #train critic
        c_loss, gap, gp = critic_train_step(real_data, fake_data)
        c_losses.append(c_loss)
        gaps.append(gap)
        penalties.append(gp)
        critic_steps += 1

        #generator train step after a number of critic steps
        if critic_steps % args.n_critic == 0:
            g_losses.append(generator_train_step(generator(noise(n_samples))))

    #compute avg losses
    avg_g = sum(g_losses) / len(g_losses) if g_losses else float("nan")


    print(f"Epoch {epoch+1}/{args.epochs}: C loss={sum(c_losses)/len(c_losses):.4f}, "
          f"G loss={avg_g:.4f}, score gap={sum(gaps)/len(gaps):.4f}, "
          f"GP={sum(penalties)/len(penalties):.4f}", flush=True)

    #save model weights and plot samples every n epochs (default 5)
    if (epoch+1) % args.sample_every == 0 or epoch+1 == args.epochs:
        torch.save(generator.state_dict(), os.path.join(args.out_dir, "generator.pt"))
        torch.save(critic.state_dict(), os.path.join(args.out_dir, "critic.pt"))
        plot_samples(epoch+1)
