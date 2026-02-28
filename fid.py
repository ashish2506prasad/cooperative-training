import os
import argparse
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Dataset
from torchvision.models import inception_v3, Inception_V3_Weights
from scipy import linalg
from tqdm import tqdm

class InceptionFeatureExtractor(nn.Module):
    """
    Wraps Inception-v3 to return 2048-dim pool features.
    Instantiate once and reuse across epochs to avoid reloading weights.
    """
    def __init__(self, device):
        super().__init__()
        model = inception_v3(weights=Inception_V3_Weights.DEFAULT)
        model.eval()
        model.fc          = nn.Identity()
        model.aux_logits  = False
        self.model  = model.to(device)
        self.device = device

    @torch.no_grad()
    def get_activations(self, dataloader_or_tensor, desc=""):
        """
        Accepts either:
          • a DataLoader  → iterates over (imgs, labels) or plain img batches
          • a Tensor      → single batch of images (B, C, H, W)
        Returns np.ndarray of shape (N, 2048).
        """
        self.model.eval()
        all_feats = []

        if isinstance(dataloader_or_tensor, torch.Tensor):
            batches = [dataloader_or_tensor]
            iterator = batches
        else:
            iterator = tqdm(dataloader_or_tensor, desc=desc, leave=False)

        for batch in iterator:
            imgs = batch[0] if isinstance(batch, (list, tuple)) else batch
            imgs = imgs.to(self.device)

            # Inception-v3 requires 299×299
            if imgs.shape[-1] != 299 or imgs.shape[-2] != 299:
                imgs = F.interpolate(imgs, size=(299, 299),
                                     mode="bilinear", align_corners=False)
            if imgs.shape[1] == 1:
                imgs = imgs.repeat(1, 3, 1, 1) 

            feats = self.model(imgs)            # (B, 2048)
            all_feats.append(feats.cpu().numpy())

        return np.concatenate(all_feats, axis=0)


def _compute_stats(acts: np.ndarray):
    return np.mean(acts, axis=0), np.cov(acts, rowvar=False)


def _frechet_distance(mu1, cov1, mu2, cov2, eps=1e-6):
    diff     = mu1 - mu2
    covmean, _ = linalg.sqrtm(cov1 @ cov2, disp=False)
    if not np.isfinite(covmean).all():
        offset  = np.eye(cov1.shape[0]) * eps
        covmean = linalg.sqrtm((cov1 + offset) @ (cov2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(cov1 + cov2 - 2.0 * covmean))


def compute_fid(
    inception:   InceptionFeatureExtractor,
    gen,
    fixed_noise: torch.Tensor,
    fixed_pdf:   torch.Tensor,
    real_mu:     np.ndarray,
    real_cov:    np.ndarray,
    device,
    batch_size:  int = 100,
) -> float:
    """
    Generates images from (fixed_noise, fixed_pdf) in mini-batches,
    extracts Inception features, and computes FID against cached real stats.
    """
    gen.eval()
    all_feats = []

    with torch.no_grad():
        for start in range(0, fixed_noise.size(0), batch_size):
            n_batch  = fixed_noise[start:start + batch_size]
            pdf_batch = fixed_pdf[start:start + batch_size]
            imgs     = gen(n_batch, pdf_batch)

            # Inception expects 3-channel images in [0, 1] or normalised
            if imgs.shape[1] == 1:                # grayscale → RGB
                imgs = imgs.repeat(1, 3, 1, 1)

            feats = inception.get_activations(imgs)
            all_feats.append(feats)

    fake_acts       = np.concatenate(all_feats, axis=0)
    fake_mu, fake_cov = _compute_stats(fake_acts)
    return _frechet_distance(real_mu, real_cov, fake_mu, fake_cov)


def cache_real_stats(
    inception:   InceptionFeatureExtractor,
    test_loader,
    cache_path:  str = "real_stats.npz",
) -> tuple:
    """
    Computes (and optionally caches) Inception statistics for the real dataset.
    On subsequent calls the .npz file is loaded directly to save time.
    """
    if os.path.exists(cache_path):
        print(f"[FID] Loading cached real stats from {cache_path}")
        d = np.load(cache_path)
        return d["mu"], d["cov"]

    print("[FID] Computing real dataset Inception statistics …")
    real_acts       = inception.get_activations(test_loader, desc="Real images")
    real_mu, real_cov = _compute_stats(real_acts)
    np.savez(cache_path, mu=real_mu, cov=real_cov)
    print(f"[FID] Saved real stats to {cache_path}")
    return real_mu, real_cov