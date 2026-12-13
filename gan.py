import torch
from torch.utils.data import DataLoader
from datasets import load_dataset, Audio
from torch.utils.data.sampler import BatchSampler, RandomSampler
import torchaudio
import torchaudio.transforms as T
from torchvision.utils import save_image
from huggingface_hub import hf_hub_download


dataset = load_dataset("ylacombe/english_dialects", "southern_female", split="train")
dataset = dataset.cast_column("audio", Audio(sampling_rate=48000))

# 3. Create the batch transform function
def apply_spectrogram(batch):
    spectrograms = []
    
    for audio in batch["audio"]:
        # Convert numpy array to PyTorch float32 tensor -> shape: [1, time]
        waveform = torch.tensor(audio["array"], dtype=torch.float32).unsqueeze(0)
        
        # Apply MelSpectrogram + AmplitudeToDB -> shape: [1, n_mels, time_frames]
        spec = mel_pipeline(waveform)
        spectrograms.append(spec)
        
    # Replace or add the new column to the batch
    batch["spectrogram"] = spectrograms
    # Remove raw audio to avoid DataLoader collation issues with variable-length arrays
    del batch["audio"]
    return batch

#dataset.set_transform(apply_spectrogram)
dataloader = DataLoader(dataset, batch_size=128, shuffle=True)


waveform, sample_rate = torchaudio.load("audio.wav")

mel_pipeline = torch.nn.Sequential(
    T.MelSpectrogram(sample_rate=sample_rate, n_fft=1024, hop_length=512, n_mels=64),
    T.AmplitudeToDB()
)

spec_db = mel_pipeline(waveform)
# spec_db = mel_pipeline(data)
# print(sample["spectrogram"].shape)
spec_norm = (spec_db - spec_db.min()) / (spec_db.max() - spec_db.min() + 1e-8)

# # Save as PNG (saves first channel if stereo)
save_image(spec_norm[0], "spectrogram.png")




# for x in dataloader:
#     spectrogram = x["spectrogram"]
