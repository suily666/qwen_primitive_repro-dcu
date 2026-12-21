"""Deploy-side image preprocessing for the expert (option 2, 2026-11-06).

The SFT data is AV1 video; deploy renders are raw. Pulling the renders toward the
training distribution: optional JPEG round trip, then optional Gaussian blur.
Input/output uint8 [N, 3, H, W] (any device for blur; JPEG runs on CPU).
"""
import torch
import torch.nn.functional as F


def _gauss(sig, k=7, device="cpu"):
    x = torch.arange(k, device=device, dtype=torch.float32) - k // 2
    w = torch.exp(-0.5 * (x / sig) ** 2)
    return w / w.sum()


def preproc(imgs: torch.Tensor, jpeg_q: int = 0, blur_sigma: float = 0.0) -> torch.Tensor:
    if jpeg_q > 0:
        from torchvision.io import decode_jpeg, encode_jpeg
        dev = imgs.device
        imgs = torch.stack([decode_jpeg(encode_jpeg(im.cpu().contiguous(), quality=int(jpeg_q))) for im in imgs]).to(dev)
    if blur_sigma > 0:
        N, C, H, W = imgs.shape
        w = _gauss(float(blur_sigma), device=imgs.device)
        x = imgs.float().reshape(N * C, 1, H, W)
        x = F.conv2d(F.pad(x, (3, 3, 0, 0), mode="replicate"), w.view(1, 1, 1, -1))
        x = F.conv2d(F.pad(x, (0, 0, 3, 3), mode="replicate"), w.view(1, 1, -1, 1))
        imgs = x.reshape(N, C, H, W).round().clamp(0, 255).to(torch.uint8)
    return imgs
