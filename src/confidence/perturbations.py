"""Generic robustness probes for the behavior feature family. These are
deliberately NOT any shift family used elsewhere in the M3-M6 project
(seen: gaussian_noise/rotation/blur; unseen: contrast/occlusion) -- see
M6_DESIGN.md Sec 1 for why. They measure intrinsic prediction stability,
not shift-specific identity, and are applied identically at both
confidence-training and evaluation time."""
import torch
import torchvision.transforms.functional as TF


def weak_gaussian(images: torch.Tensor, sigma: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(images.shape, generator=g) * sigma
    return (images + noise).clamp(0.0, 1.0)


def weak_translation(images: torch.Tensor, pixels: int) -> torch.Tensor:
    return TF.affine(images, angle=0.0, translate=[pixels, 0], scale=1.0, shear=[0.0, 0.0])


def weak_pad_crop(images: torch.Tensor, pixels: int) -> torch.Tensor:
    padded = TF.pad(images, padding=[pixels], fill=0.0)
    return TF.center_crop(padded, output_size=images.shape[-2:])


PERTURBATION_FUNCS = {
    "weak_gaussian": weak_gaussian,
    "weak_translation": weak_translation,
    "weak_pad_crop": weak_pad_crop,
}


def apply_perturbation(name: str, images: torch.Tensor, cfg: dict, seed: int) -> torch.Tensor:
    if name == "weak_gaussian":
        return weak_gaussian(images, cfg["weak_gaussian"]["sigma"], seed)
    if name == "weak_translation":
        return weak_translation(images, cfg["weak_translation"]["pixels"])
    if name == "weak_pad_crop":
        return weak_pad_crop(images, cfg["weak_pad_crop"]["pixels"])
    raise ValueError(name)
