import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as signal

sr, data = wavfile.read("voice_note.wav")
audio = data.astype(np.float32) / 32768.0

# Gentle bandpass + vuvuzela harmonic notches ONLY (preserves consonants cleanly)
sos = signal.butter(4, [260 / (sr / 2), 6500 / (sr / 2)], btype="band", output="sos")
y = signal.sosfilt(sos, audio)
for f0 in [218, 233, 436, 466, 653, 699, 870, 933, 1166, 1399, 1524]:
    b, a = signal.iirnotch(f0 / (sr / 2), Q=30.0)
    y = signal.filtfilt(b, a, y)

clip = y[394 * sr : 401 * sr]
clip = np.int16(clip / np.max(np.abs(clip)) * 32767)
wavfile.write("target_06m34s_clean.wav", sr, clip)