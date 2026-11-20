"""Reconstruct a one-second Memo2496 Mel input from its original audio window."""
import argparse
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def mel_window(audio, start):
    with sf.SoundFile(audio) as stream:
        sr = stream.samplerate
        if start < 0 or start * sr >= len(stream):
            raise ValueError("Start time must fall inside the source recording")
        stream.seek(int(start * sr))
        signal = stream.read(sr, dtype="float32", always_2d=True).mean(axis=1)
    signal = np.pad(signal, (0, max(0, sr - len(signal))))[:sr]
    mel = librosa.feature.melspectrogram(y=signal, sr=sr, n_fft=2048, hop_length=512, n_mels=128)[:, :87]
    if mel.shape != (128, 87):
        raise ValueError(f"Unexpected native-rate Mel shape {mel.shape}; check the recording version")
    return mel


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--start", type=float, required=True, help="Native segment start, in seconds")
    parser.add_argument("--output", type=Path, required=True, help="Path for the resulting .npy array")
    args = parser.parse_args()
    np.save(args.output, mel_window(args.audio, args.start), allow_pickle=False)
