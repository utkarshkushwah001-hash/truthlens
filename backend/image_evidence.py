"""Record bounded, descriptive measurements alongside the independent classifier score."""
import numpy as np
from PIL import Image, ImageFilter

DOMAINS = {"photo", "anime_illustration", "screenshot", "video_frame", "digital_art_or_3d", "wallpaper", "mixed"}

def inspect_image(image, declared):
    exif = image.getexif()
    domain = declared if declared in DOMAINS else "photo" if exif.get(271) and exif.get(272) else "other"
    sample = image.copy() if max(image.size) <= 256 else image.resize(
        tuple(max(1, round(side * 256 / max(image.size))) for side in image.size), Image.Resampling.BILINEAR)
    gray = sample.convert("L")
    pixels = np.asarray(gray, dtype=float)
    residual = np.abs(pixels - np.asarray(gray.filter(ImageFilter.MedianFilter(3)), dtype=float)).mean()
    spectrum = np.abs(np.fft.rfft2(pixels - pixels.mean())) ** 2
    fy = np.fft.fftfreq(gray.height)[:, None]
    fx = np.fft.rfftfreq(gray.width)[None, :]
    weights = np.full(fx.shape, 2.)
    weights[0,0] = 1
    if gray.width % 2 == 0:
        weights[0,-1] = 1
    power = spectrum * weights
    fraction = float(power[fx**2+fy**2 >= .25**2].sum()/power.sum()) if power.sum() else None
    note = "Camera tags present; origin unverified." if exif.get(272) else "No camera model tag found. Missing tags are neutral."
    return {"domain":domain,"domain_basis":"user selected" if declared in DOMAINS else "file tags" if domain=="photo" else "unknown",
            "signals":{"metadata_provenance":{"note":note,"editing_software_tag":bool(exif.get(305))},
                       "frequency":{"high_frequency_power_fraction":fraction},
                       "noise_residual":{"mean_absolute_intensity":round(float(residual),2)}},
            "suspected_regions":[],"limitations":"Texture measurements depend on resizing, compression and image style. Editing history and localized manipulation are unverified."}
