"""Image preprocessing shared by training, prediction and the Streamlit app.
Handles real-world handwriting variations:
- Uneven lighting / paper shadows via local adaptive background subtraction
- Light-on-dark and dark-on-light auto-detection
- Connected-component noise/speckle removal
- Stroke-width normalization (thickens thin ballpoint pen, thins overly thick markers)
- Aspect-preserving scaling (20x20 box) and Center-of-Mass alignment (28x28)
"""
import numpy as np
from PIL import Image, ImageOps
import scipy.ndimage


def preprocess_array(images):
    """Normalize dataset arrays for training/testing to [0.0, 1.0]."""
    x = np.asarray(images, dtype='float32')
    if x.ndim == 3:
        x = x.reshape(len(x), -1)
    if x.max() > 16.0:
        return x / 255.0
    if x.max() > 1.0:
        return x / 16.0
    return x


def _remove_small_specks(mask, min_ratio=0.03):
    """Remove tiny isolated noise specks while keeping multi-stroke digit parts."""
    labeled, num_features = scipy.ndimage.label(mask)
    if num_features <= 1:
        return mask
    sizes = scipy.ndimage.sum(mask, labeled, range(1, num_features + 1))
    max_size = float(np.max(sizes))
    keep = np.zeros(num_features + 1, dtype=bool)
    for idx, sz in enumerate(sizes, start=1):
        if sz >= max(4.0, max_size * min_ratio):
            keep[idx] = True
    return keep[labeled]


def preprocess_uploaded(image, target=28):
    """Robust preprocessing for any handwritten digit image (paper photo, canvas, scan)."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8))

    # Composite transparent backgrounds onto white
    if image.mode in ('RGBA', 'LA'):
        alpha = np.array(image.split()[-1])
        # Pick a background that contrasts with the visible ink
        rgba = image.convert('RGBA')
        visible = alpha > 0
        light_ink = visible.any() and np.median(np.asarray(rgba.convert('L'))[visible]) > 127
        rgb = Image.new('RGB', image.size, (0, 0, 0) if light_ink else (255, 255, 255))
        rgb.paste(rgba, mask=rgba.split()[-1])
        image = rgb if alpha.max() > 0 else image.convert('RGB')
    else:
        image = image.convert('RGB')

    gray = ImageOps.grayscale(image)
    a = np.asarray(gray, dtype='float32')

    # Limit working resolution for fast, consistent morphology on huge phone photos
    max_side = max(a.shape)
    if max_side > 400:
        scale_down = 400.0 / max_side
        new_size = (max(1, int(round(a.shape[1] * scale_down))),
                    max(1, int(round(a.shape[0] * scale_down))))
        gray = gray.resize(new_size, Image.Resampling.LANCZOS)
        a = np.asarray(gray, dtype='float32')

    # Auto-detect background polarity from image borders
    borders = np.concatenate([a[0, :], a[-1, :], a[:, 0], a[:, -1]])
    if np.median(borders) > 127:
        a = 255.0 - a  # Dark ink on light paper -> invert to light ink on dark bg

    # Local adaptive background estimation to handle shadows / uneven lighting
    # Estimate smooth paper background using morphological opening on a downscaled copy
    if np.median(borders) > 10.0 or a.min() > 5.0:
        h_a, w_a = a.shape
        bg_small = Image.fromarray(a.astype(np.uint8)).resize(
            (max(8, w_a // 4), max(8, h_a // 4)), Image.Resampling.BILINEAR
        )
        k_bg = max(7, int(min(bg_small.size) * 0.25) | 1)
        bg_est = scipy.ndimage.grey_opening(np.asarray(bg_small, dtype='float32'), size=(k_bg, k_bg))
        bg_est = scipy.ndimage.gaussian_filter(bg_est, sigma=2.0)
        local_bg = np.asarray(
            Image.fromarray(bg_est.astype(np.uint8)).resize((w_a, h_a), Image.Resampling.BILINEAR),
            dtype='float32'
        )
        a = np.clip(a - local_bg, 0.0, None)
    else:
        bg_floor = max(0.0, float(np.percentile(a, 20)))
        a = np.clip(a - bg_floor, 0.0, None)

    if a.max() <= 1e-3:
        return np.zeros((target, target), dtype='float32')

    a = (a / a.max()) * 255.0

    # Threshold foreground and remove isolated specks/dust
    thresh_val = max(28.0, float(a.max() * 0.18))
    mask = a > thresh_val
    mask = _remove_small_specks(mask)

    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.zeros((target, target), dtype='float32')

    # Zero out background noise outside the cleaned mask (with soft 1px margin)
    soft_mask = scipy.ndimage.binary_dilation(mask, iterations=1)
    a = np.where(soft_mask, a, 0.0)

    cropped = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    cropped_mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # Adaptive stroke-width normalization using distance transform
    h_box, w_box = cropped.shape
    max_dim = float(max(h_box, w_box))
    if max_dim > 20.0:
        dist = scipy.ndimage.distance_transform_edt(cropped_mask)
        stroke_radii = dist[cropped_mask]
        median_radius = float(np.median(stroke_radii)) if len(stroke_radii) else 1.0
        # Target stroke radius at 20px box scale is ~1.3px (diameter ~2.6px like MNIST)
        projected_radius = median_radius * (20.0 / max_dim)
        if projected_radius < 0.75:
            # Thin pen / pencil stroke -> dilate proportionally
            dilate_k = max(3, int(round((0.85 - projected_radius) * (max_dim / 20.0) * 2.2)) | 1)
            dilate_k = min(dilate_k, 7)
            cropped = scipy.ndimage.grey_dilation(cropped, size=(dilate_k, dilate_k))
        elif projected_radius > 2.8:
            # Very thick marker -> slight erosion so loops (6, 8, 9, 0) stay open
            cropped = scipy.ndimage.grey_erosion(cropped, size=(3, 3))

    if target <= 8:
        inner = max(1, target - 2)
        h, w = cropped.shape
        scale = inner / float(max(h, w))
        size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        small = Image.fromarray(np.clip(cropped, 0, 255).astype(np.uint8)).resize(size, Image.Resampling.LANCZOS)
        canvas = Image.new('L', (target, target))
        canvas.paste(small, ((target - size[0]) // 2, (target - size[1]) // 2))
        return np.asarray(canvas, dtype='float32') / 255.0

    # Standard MNIST 28x28: fit digit into 20x20 box preserving aspect ratio
    inner_dim = 20.0
    h, w = cropped.shape
    scale = inner_dim / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    small = Image.fromarray(np.clip(cropped, 0, 255).astype(np.uint8)).resize(
        (new_w, new_h), Image.Resampling.LANCZOS
    )
    small_arr = np.asarray(small, dtype='float32')

    canvas = np.zeros((target, target), dtype='float32')
    x_off = (target - new_w) // 2
    y_off = (target - new_h) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = small_arr

    # Center by Center of Mass (LeCun et al. standard for MNIST)
    cy, cx = scipy.ndimage.center_of_mass(canvas)
    if not np.isnan(cy) and not np.isnan(cx):
        target_center = (target - 1) / 2.0
        shift_y = float(np.clip(target_center - cy, -4.0, 4.0))
        shift_x = float(np.clip(target_center - cx, -4.0, 4.0))
        canvas = scipy.ndimage.shift(canvas, (shift_y, shift_x), mode='constant', cval=0.0)

    # Normalize intensity peak and clamp to [0.0, 1.0]
    if canvas.max() > 0:
        canvas = canvas / max(255.0, float(canvas.max()))
    return np.clip(canvas, 0.0, 1.0)
