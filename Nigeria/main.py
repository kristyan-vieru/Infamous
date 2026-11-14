import re
import struct
import wave
import matplotlib.pyplot as plt
import numpy as np


def analyze_challenge(filename="challenge.wav"):
    with open(filename, "rb") as f:
        raw_bytes = f.read()

    raw_matches = re.findall(rb"SIGMOID_[A-Za-z0-9_{}-]+", raw_bytes)
    if raw_matches:
        print(
            "[+] Found in raw file / metadata:",
            [m.decode("utf-8", errors="ignore") for m in raw_matches],
        )

    with wave.open(filename, "rb") as wav:
        n_channels = wav.getnchannels()
        sampwidth = wav.getsampwidth()
        framerate = wav.getframerate()
        n_frames = wav.getnframes()
        frames = wav.readframes(n_frames)

    print(
        f"[*] Audio Info: {n_channels} ch, {sampwidth*8}-bit, {framerate} Hz,"
        f" {n_frames/framerate:.2f}s"
    )

    samples = np.frombuffer(frames, dtype=np.int16)
    if n_channels > 1:
        samples = samples[::n_channels]

    lsb_bits = samples & 1
    for bit_offset in range(8):
        shifted = lsb_bits[bit_offset:]
        n_bytes = len(shifted) // 8
        trimmed = shifted[: n_bytes * 8].reshape(-1, 8)

        for order in ("big", "little"):
            byte_vals = np.packbits(trimmed, axis=1, bitorder=order).flatten()
            decoded = byte_vals.tobytes().decode("latin-1")
            matches = re.findall(r"SIGMOID_[A-Za-z0-9_{}-]+", decoded)
            if matches:
                print(
                    f"[+] Found in LSB (offset={bit_offset}, bitorder={order}):",
                    matches,
                )

    plt.figure(figsize=(14, 5))
    plt.specgram(
        samples,
        NFFT=1024,
        Fs=framerate,
        noverlap=512,
        cmap="inferno",
    )
    plt.title("Spectrogram of challenge.wav")
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.ylim(0, framerate // 2)
    plt.colorbar(label="Intensity (dB)")
    plt.tight_layout()
    plt.savefig("spectrogram.png", dpi=200)
    print(
        "[*] Saved spectrogram.png — open it to inspect for visual text in the"
        " frequency bands."
    )

if __name__ == "__main__":
    analyze_challenge("challenge.wav")