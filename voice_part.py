import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

os.makedirs("voice_results", exist_ok=True)

#1) load the signal 
data = np.loadtxt("audio.txt")  # columns: time, amplitude
t, x = data[:, 0], data[:, 1]
fs = int(round((len(t) - 1) / (t[-1] - t[0])))
N = len(x)
print("fs =", fs, "Hz, duration =", N / fs, "s")

# 2) fourier transform 
X = np.fft.rfft(x) / N   #DFT approximates fourier transform
f = np.fft.rfftfreq(N, 1 / fs)
mag = np.abs(X)

plt.figure(figsize=(12, 7))
plt.subplot(2, 1, 1); plt.plot(f / 1000, mag, lw=0.6); plt.xlim(0, 55)
plt.title("Magnitude spectrum (linear)"); plt.ylabel("|X(f)|")
plt.subplot(2, 1, 2); plt.semilogy(f / 1000, mag, lw=0.6); plt.xlim(0, 55)
plt.title("Magnitude spectrum (log scale, shows band edges)"); plt.xlabel("f (kHz)")
plt.tight_layout(); plt.savefig("voice_results/spectrum.png", dpi=150); plt.close()

#    3) carriers and bandwidths 
search = mag.copy()
carriers = []
for _ in range(4):       # 4strongest, well separated peaks
    k = np.argmax(search)
    carriers.append(k)
    search[np.abs(f - f[k]) < 4000] = 0
carriers.sort()     #ascending carrier frequency

occupied = mag > 1e-8        # noise floor is about 1e-11
for i, k in enumerate(carriers, 1):
    near = occupied & (np.abs(f - f[k]) < 4500)
    low, high = f[near].min(), f[near].max()
    print(f"Voice {i}: fc = {f[k]:.1f} Hz, band {low:.0f}-{high:.0f} Hz, "
          f"bandwidth = {high - low:.0f} Hz")

#    4) lowpass filter:windowed sinc 
cutoff = 4000          # Hz, just above 3.5 kHz message
L = 801          # number of filter taps (odd)
n = np.arange(L) - L // 2
h = 2 * cutoff / fs * np.sinc(2 * cutoff / fs * n) * np.hamming(L)
h /= h.sum()         # gain 1 at 0 Hz

plt.figure(figsize=(12, 6))
plt.subplot(2, 1, 1); plt.plot(n / fs * 1000, h)
plt.title("Filter impulse response h[n]"); plt.xlabel("time (ms)")
H = np.abs(np.fft.rfft(h, 65536)); fh = np.fft.rfftfreq(65536, 1 / fs)
plt.subplot(2, 1, 2); plt.plot(fh / 1000, H); plt.xlim(0, 10)
plt.title("Filter frequency response"); plt.xlabel("f (kHz)")
plt.tight_layout(); plt.savefig("voice_results/filter.png", dpi=150); plt.close()

#  5) demodulate every component 
voices = []
for i, k in enumerate(carriers, 1):
    fc = f[k]
    phase = np.angle(X[k])     # carrier phase taken from the spectrum
    carrier = np.cos(2 * np.pi * fc * np.arange(N) / fs + phase)
    mixed = 2 * x * carrier                  # shifts the wanted band to 0 Hz
    filtered = np.convolve(mixed, h, mode="same")
    voice = filtered - filtered.mean()      #remove DC left by the carrier
    voices.append(voice)

    if i == 1:         # demonstration plots for one component
        s = slice(int(1.0 * fs), int(1.005 * fs))      # 5ms window
        ms = t[s] * 1000
        fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        ax[0].plot(ms, x[s]); ax[0].set_title("Received signal x(t)")
        ax[1].plot(ms, mixed[s]); ax[1].set_title("2 x(t) cos(2 pi fc t + phase)")
        ax[2].plot(ms, filtered[s]); ax[2].set_title("After low-pass filter")
        ax[2].set_xlabel("time (ms)")
        plt.tight_layout(); plt.savefig("voice_results/demodulation_zoom.png", dpi=150)
        plt.close()

        # convolution for one output sample: y[m] = sum h[k] * mixed[m-k]
        m = int(1.0025 * fs)
        segment = mixed[m - L // 2 : m + L // 2 + 1]
        flipped = h[::-1]
        products = segment * flipped
        fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        ax[0].plot(n, segment); ax[0].set_title("Piece of the mixed signal")
        ax[1].plot(n, flipped); ax[1].set_title("Flipped filter h[m-k]")
        ax[2].plot(n, products)
        ax[2].set_title(f"Products, their sum = y[m] = {products.sum():.5f}")
        ax[2].set_xlabel("offset from sample m")
        plt.tight_layout(); plt.savefig("voice_results/convolution_step.png", dpi=150)
        plt.close()

# check: modulate the voices again and compare with the received signal
rebuilt = 0
for k, v in zip(carriers, voices):
    carrier = np.cos(2 * np.pi * f[k] * np.arange(N) / fs + np.angle(X[k]))
    rebuilt = rebuilt + (2 * mag[k] + v) * carrier
s = slice(2000, -2000)           # skip the filter edges
error = np.sqrt(np.mean((rebuilt[s] - x[s]) ** 2) / np.mean(x[s] ** 2))
print(f"Relative rebuild error: {100 * error:.3f} %")

#  6)join in ascending carrier order and save wav
step = 4              # 192 kHz => 48 kHz, safe after filtering
joined = np.concatenate([0.9 * v[::step] / np.abs(v).max() for v in voices])
wavfile.write("voice_results/voices.wav", fs // step, (joined * 32767).astype(np.int16))
print("Saved voice_results/voices.wav,", len(joined) / (fs // step), "s")
