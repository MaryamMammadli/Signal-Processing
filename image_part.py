import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

os.makedirs("reconstructed_images", exist_ok=True)
os.makedirs("diagnostic_results", exist_ok=True)

BLOCK = 32   # size of one coloured square in pixels
U = 64       # upsampling factor (48 samples -> 3072 pixels)

image = np.array(Image.open("image.png").convert("RGB")).astype(float)

# 1) one value per square: take the centre pixel of every 32x32 cell
grid = image[BLOCK//2::BLOCK, BLOCK//2::BLOCK, :]          # 96 x 96 x 3

# 2) separate the four interleaved pictures (even/odd row and column)
pictures = {
    "text":  grid[0::2, 0::2],
    "bottle": grid[0::2, 1::2],
    "bulb":  grid[1::2, 0::2],
    "chair": grid[1::2, 1::2],
}

# 3) sinc matrix: S[m, n] = sinc(m/U - n)
def sinc_matrix(N, U):
    m = np.arange(N * U)
    n = np.arange(N)
    return np.sinc(m[:, None] / U - n[None, :])      # np.sinc(x) = sin(pi x)/(pi x)

# 4) separable 2D interpolation: rows first, then columns
def reconstruct(samples):
    H, W, C = samples.shape
    Sx = sinc_matrix(W, U)
    Sy = sinc_matrix(H, U)
    out = np.zeros((H * U, W * U, C))
    for c in range(C):
        rows_done = samples[:, :, c] @ Sx.T          # H x (W*U)
        out[:, :, c] = Sy @ rows_done                # (H*U) x (W*U)
    return np.clip(out, 0, 255).astype(np.uint8)

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for i, (name, samples) in enumerate(pictures.items()):
    result = reconstruct(samples)
    Image.fromarray(result).save(f"reconstructed_images/{name}.png")
    axes[0, i].imshow(samples.astype(np.uint8), interpolation="nearest")
    axes[0, i].set_title(f"{name}: samples")
    axes[1, i].imshow(result)
    axes[1, i].set_title(f"{name}: sinc reconstruction")
for ax in axes.ravel():
    ax.axis("off")
plt.tight_layout()
plt.savefig("diagnostic_results/all_reconstructions.png", dpi=150)
plt.close()

# 5) demonstration for the report: one row, one colour channel
row = pictures["bulb"][20, :, 0]
N = len(row)
t = np.arange(N * U) / U
terms = row[None, :] * sinc_matrix(N, U)             # each column = one shifted sinc
y = terms.sum(axis=1)                                # their sum = reconstructed row

fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
ax[0].stem(np.arange(N), row)
ax[0].set_title("Samples x[n] (bulb, row 20, red)")
ax[1].plot(t, terms, linewidth=0.7)
ax[1].set_title("Shifted and scaled sinc functions x[n] sinc(t - n)")
ax[2].plot(t, y, label="sum of sincs")
ax[2].plot(np.arange(N), row, "o", markersize=4, label="samples")
ax[2].set_title("Reconstructed row")
ax[2].legend()
ax[2].set_xlabel("t / T")
plt.tight_layout()
plt.savefig("diagnostic_results/one_row_convolution.png", dpi=150)
plt.close()

# figure: original mosaic
plt.imsave("diagnostic_results/original_mosaic.png", image.astype(np.uint8))

# figure: which square belongs to which picture (zoom of the 2x2 pattern)
plt.figure(figsize=(7, 7))
plt.imshow(image[1280:1664, 1280:1664].astype(np.uint8))
for r in range(12):
    for c in range(12):
        label = [["T", "B"], ["L", "C"]][r % 2][c % 2]
        plt.text(c*BLOCK + 16, r*BLOCK + 16, label, color="red", ha="center", va="center")
plt.title("Zoom: T=text, B=bottle, L=light bulb, C=chair")
plt.savefig("diagnostic_results/separation_pattern.png", dpi=150)
plt.close()

# figure: the two stages of interpolation for one picture
bulb = pictures["bulb"]
S = sinc_matrix(48, U)
rows_only = np.stack([bulb[:, :, c] @ S.T for c in range(3)], axis=2)
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
stages = [(bulb, "samples 48x48"),
          (rows_only, "after rows 48x3072"),
          (reconstruct(bulb), "after columns 3072x3072")]
for a, (im, title) in zip(ax, stages):
    a.imshow(np.clip(im, 0, 255).astype(np.uint8), aspect="auto", interpolation="nearest")
    a.set_title(title)
plt.tight_layout()
plt.savefig("diagnostic_results/interpolation_stages.png", dpi=150)
plt.close()

print("Answer to the question in the pictures: the light bulb")
print("max error at sample points:", np.abs(y[::U] - row).max())
