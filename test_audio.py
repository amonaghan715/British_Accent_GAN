"""Test the same audio preprocessing and inversion used by wgan.py."""
import argparse
import torch
import torchaudio
import torchaudio.functional as AF
import torchaudio.transforms as T
import soundfile as sf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('audio')
    parser.add_argument('--output', default='reconstructed.wav')
    args = parser.parse_args()
    data, sr = sf.read(args.audio, dtype='float32', always_2d=True)
    waveform = torch.from_numpy(data.T).mean(dim=0, keepdim=True)
    if sr != 48000:
        waveform = AF.resample(waveform, sr, 48000)
    waveform = waveform[..., :480000]
    waveform = torch.nn.functional.pad(waveform, (0, 480000 - waveform.shape[-1]))
    mel = T.MelSpectrogram(sample_rate=48000, n_fft=1024, hop_length=512, n_mels=64)
    db = T.AmplitudeToDB()(mel(waveform))
    db = db - db.amax().clamp_min(-20.0)
    normalized = ((db + 80) / 80).clamp(0, 1) * 2 - 1
    power = AF.DB_to_amplitude((normalized + 1) / 2 * 80 - 80, ref=1.0, power=1.0)
    linear = T.InverseMelScale(n_stft=513, n_mels=64, sample_rate=48000)(power)
    reconstructed = T.GriffinLim(n_fft=1024, hop_length=512, power=2.0)(linear)
    sf.write(args.output, reconstructed.squeeze(0).numpy(), 48000)
    print('Spectrogram shape:', tuple(normalized.shape))


if __name__ == '__main__':
    main()
