import torch
import torchvision.transforms.functional as TF

# Shift application functions. All operate on a batch of images shaped
# [N, 1, 28, 28] with pixel values in [0, 1] and return a tensor of the
# same shape. Randomized shifts take an explicit `seed` for reproducibility.


def apply_gaussian_noise(images: torch.Tensor, severity: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(images.shape, generator=g) * severity
    return (images + noise).clamp(0.0, 1.0)


def apply_rotation(images: torch.Tensor, severity: float) -> torch.Tensor:
    # severity = rotation angle in degrees (may be negative), deterministic
    return torch.stack([TF.rotate(img, angle=severity) for img in images])


def apply_blur(images: torch.Tensor, severity: float) -> torch.Tensor:
    # severity = gaussian blur sigma; kernel size derived to comfortably cover 3*sigma
    k = max(3, int(2 * round(3 * severity) + 1))
    return TF.gaussian_blur(images, kernel_size=[k, k], sigma=[severity, severity])


def apply_brightness(images: torch.Tensor, severity: float) -> torch.Tensor:
    # severity = brightness_factor (1.0 = unchanged, <1 darker, >1 brighter)
    return TF.adjust_brightness(images, brightness_factor=severity).clamp(0.0, 1.0)


def apply_contrast(images: torch.Tensor, severity: float) -> torch.Tensor:
    # severity = contrast factor (0 = flat gray, 1 = original) -- UNSEEN shift
    return TF.adjust_contrast(images, contrast_factor=severity)


def apply_occlusion(images: torch.Tensor, severity: int, seed: int) -> torch.Tensor:
    # severity = side length (px) of a random black square occluder -- UNSEEN shift
    g = torch.Generator().manual_seed(seed)
    out = images.clone()
    n, _, h, w = images.shape
    s = int(severity)
    max_top = max(1, h - s)
    max_left = max(1, w - s)
    tops = torch.randint(0, max_top, (n,), generator=g)
    lefts = torch.randint(0, max_left, (n,), generator=g)
    for i in range(n):
        t, l = tops[i].item(), lefts[i].item()
        out[i, :, t:t + s, l:l + s] = 0.0
    return out


def apply_translation(images: torch.Tensor, severity: int) -> torch.Tensor:
    # severity = pixel shift magnitude, applied as a fixed diagonal
    # translation (down+right) -- UNSEEN shift
    return TF.affine(images, angle=0.0, translate=[int(severity), int(severity)], scale=1.0, shear=[0.0, 0.0])


SHIFT_FUNCS = {
    "gaussian_noise": apply_gaussian_noise,
    "rotation": apply_rotation,
    "blur": apply_blur,
    "brightness": apply_brightness,
    "contrast": apply_contrast,
    "occlusion": apply_occlusion,
    "translation": apply_translation,
}

RANDOM_SHIFTS = {"gaussian_noise", "occlusion"}


def apply_shift(name: str, images: torch.Tensor, severity, seed: int = 0) -> torch.Tensor:
    fn = SHIFT_FUNCS[name]
    if name in RANDOM_SHIFTS:
        return fn(images, severity, seed)
    return fn(images, severity)
