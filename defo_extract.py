import os
import numpy as np
from spectral import io
from skimage.exposure import rescale_intensity
from PIL import Image

# === CONFIG ===
HDR_FILE = "/IBMSTORAGE/users/bair07/gen_ai/EO1H1440532009333110KE/EO1H1440532009333110KE.hdr"
IMG_FILE = "/IBMSTORAGE/users/bair07/gen_ai/EO1H1440532009333110KE/EO1H1440532009333110KE.L1R"
SAVE_DIR = "/IBMSTORAGE/users/bair07/gen_ai/EO1H1440532009333110KE/patch_samples"
PATCH_SIZE = 32
STRIDE = 16
NDVI_THRESHOLD = 0.2
SELECTED_BANDS = [16, 23, 29, 50, 100, 150]  # 6-band input (custom)
RGB_INDICES = [2, 1, 0]  # R, G, B (based on selected bands)

# === Subfolder paths
FOREST_DIR = os.path.join(SAVE_DIR, "forested")
DEFOREST_DIR = os.path.join(SAVE_DIR, "deforested")
os.makedirs(FOREST_DIR, exist_ok=True)
os.makedirs(DEFOREST_DIR, exist_ok=True)

# === Load image cube
img = io.envi.open(HDR_FILE, IMG_FILE).load()
rows, cols, bands = img.shape
print(f" Loaded image shape: {img.shape}")

# === Extract selected bands
data = np.zeros((rows, cols, len(SELECTED_BANDS)), dtype=np.float32)
for i, b in enumerate(SELECTED_BANDS):
    band = img.read_band(b)
    p2, p98 = np.percentile(band, 2), np.percentile(band, 98)
    data[:, :, i] = rescale_intensity(band, in_range=(p2, p98), out_range=(0, 1))

# === NDVI calculation
red, nir = data[:, :, 2], data[:, :, 3]  # red and NIR indices
ndvi = np.zeros_like(red)
valid = (nir + red) > 0
ndvi[valid] = (nir[valid] - red[valid]) / (nir[valid] + red[valid])
mask = ndvi < NDVI_THRESHOLD  # True = likely deforested

# === Patch extraction
total, forested, deforested = 0, 0, 0

for i in range(0, rows - PATCH_SIZE + 1, STRIDE):
    for j in range(0, cols - PATCH_SIZE + 1, STRIDE):
        patch = data[i:i+PATCH_SIZE, j:j+PATCH_SIZE, :]
        patch_mask = mask[i:i+PATCH_SIZE, j:j+PATCH_SIZE]

        if np.isnan(patch).any() or np.isinf(patch).any():
            continue

        score = np.mean(patch_mask)
        label = 1 if score > 0.4 else 0
        tag = "def" if label == 1 else "forest"
        folder = DEFOREST_DIR if label == 1 else FOREST_DIR

        # Save patch
        patch_name = f"{tag}_patch_{total:04d}"
        np.save(os.path.join(folder, f"{patch_name}.npy"), patch)

        # Save RGB preview
        rgb = patch[:, :, RGB_INDICES]
        rgb = np.clip(rgb * 255, 0, 255).astype(np.uint8)
        Image.fromarray(rgb).save(os.path.join(folder, f"{patch_name}.png"))

        # Stats
        if label == 1:
            deforested += 1
        else:
            forested += 1

        total += 1

# === Summary
print(f"\n✅ Total patches saved: {total}")
print(f" Forested: {forested} |  Deforested: {deforested}")
print(f" Saved to: {SAVE_DIR}/[forested|deforested]/")
