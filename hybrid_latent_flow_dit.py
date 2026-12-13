"""
Hybrid Latent Flow DiT v1.0
Apple Silicon / PyTorch MPS implementation.

Pipeline:
STL-10 -> frozen Stable Diffusion VAE -> cached 4x12x12 latents
-> class-conditioned Flow Matching DiT -> EMA -> ODE sampling -> VAE decode.

Install:
    python -m pip install torch torchvision diffusers transformers accelerate safetensors pillow matplotlib

Run:
    python hybrid_latent_flow_dit.py

Notes:
- The VAE is pretrained and frozen. The DiT is trained from scratch.
- Uses FP32 by default for a conservative Apple MPS baseline.
- First run downloads STL-10 and stabilityai/sd-vae-ft-mse.
- The latent cache is tied to the VAE ID, image preprocessing, and scaling factor.
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, Tuple

# Set before importing torch. Unsupported MPS ops may fall back to CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, Subset
from torchvision import datasets, transforms
from torchvision.utils import save_image

from diffusers import AutoencoderKL


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

IMAGE_SIZE = 96
LATENT_CHANNELS = 4
LATENT_SIZE = IMAGE_SIZE // 8
VAE_ID = "stabilityai/sd-vae-ft-mse"

NUM_CLASSES = 10
NULL_CLASS = NUM_CLASSES

# Conservative default for Apple Silicon. Reduce to 8 if memory is tight.
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
VALIDATION_FRACTION = 0.10
NUM_WORKERS = 0

PATCH_SIZE = 2
EMBED_DIM = 256
NUM_HEADS = 8
NUM_LAYERS = 8
MLP_RATIO = 4

CFG_DROPOUT = 0.10
CFG_SCALE = 3.0
EMA_DECAY = 0.999

# Periodic preview uses a moderate number of steps to keep MPS runtime sensible.
PREVIEW_STEPS = 50
PREVIEW_EVERY = 5
FINAL_SAMPLE_STEPS = [10, 25, 50, 100]
SAMPLES_PER_CLASS = 2

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
CHECKPOINT_DIR = ROOT / "checkpoints"
OUTPUT_DIR = ROOT / "hybrid_flow_outputs"

for folder in (DATA_DIR, CACHE_DIR, CHECKPOINT_DIR, OUTPUT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

LATENT_CACHE = CACHE_DIR / "stl10_sdvae_latents_v1.pt"
CHECKPOINT_PATH = CHECKPOINT_DIR / "hybrid_latent_flow_dit_v1_latest.pt"
CONFIG_PATH = OUTPUT_DIR / "experiment_config.json"

CLASS_NAMES = [
    "airplane", "bird", "car", "cat", "deer",
    "dog", "horse", "monkey", "ship", "truck",
]


def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


DEVICE = choose_device()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


seed_everything(SEED)


# ============================================================
# 2. POSITION AND TIME EMBEDDINGS
# ============================================================

def sinusoidal_1d(dim: int, positions: torch.Tensor) -> torch.Tensor:
    if dim % 2 != 0:
        raise ValueError("sinusoidal_1d requires an even dimension")
    half = dim // 2
    omega = torch.arange(half, dtype=torch.float32)
    omega = 1.0 / (10000 ** (omega / max(half - 1, 1)))
    angles = torch.outer(positions.float(), omega)
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


def sinusoidal_2d(dim: int, grid_size: int) -> torch.Tensor:
    if dim % 4 != 0:
        raise ValueError("2D sinusoidal embedding dimension must be divisible by 4")
    coords = torch.arange(grid_size, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    emb_y = sinusoidal_1d(dim // 2, yy.reshape(-1))
    emb_x = sinusoidal_1d(dim // 2, xx.reshape(-1))
    return torch.cat([emb_y, emb_x], dim=-1).unsqueeze(0)


class TimeEmbedding(nn.Module):
    """Sinusoidal embedding for continuous t in [0, 1]."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        # Scale the unit interval to a useful range of sinusoidal phases.
        scaled_t = t.float() * 1000.0
        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        angles = scaled_t[:, None] * frequencies[None, :]
        emb = torch.cat([angles.sin(), angles.cos()], dim=-1)
        if self.dim % 2:
            emb = F.pad(emb, (0, 1))
        return emb


# ============================================================
# 3. TRANSFORMER BUILDING BLOCKS
# ============================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute variance in FP32 for numerical stability, then restore dtype.
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * (x * rms.to(dtype=x.dtype))


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate = nn.Linear(dim, hidden_dim, bias=False)
        self.value = nn.Linear(dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.value(x))


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        if dim % heads:
            raise ValueError("Embedding dimension must be divisible by heads")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(
            batch, tokens, 3, self.heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        # PyTorch SDPA selects an available backend on the current device.
        attended = F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=False
        )
        attended = attended.transpose(1, 2).reshape(batch, tokens, channels)
        return self.proj(attended)


class AdaLNZeroBlock(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.attention = MultiHeadSelfAttention(dim, heads)
        self.mlp = SwiGLU(dim, int(dim * MLP_RATIO))

        # Attention: shift, scale, gate. MLP: shift, scale, gate.
        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim),
        )
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = (
            self.modulation(condition).chunk(6, dim=-1)
        )

        h = self.norm1(x)
        h = h * (1 + scale_a[:, None, :]) + shift_a[:, None, :]
        x = x + gate_a[:, None, :] * self.attention(h)

        h = self.norm2(x)
        h = h * (1 + scale_m[:, None, :]) + shift_m[:, None, :]
        x = x + gate_m[:, None, :] * self.mlp(h)
        return x


# ============================================================
# 4. HYBRID LATENT FLOW DiT
# ============================================================

class HybridLatentFlowDiT(nn.Module):
    def __init__(self):
        super().__init__()
        if LATENT_SIZE % PATCH_SIZE:
            raise ValueError("LATENT_SIZE must be divisible by PATCH_SIZE")

        self.latent_channels = LATENT_CHANNELS
        self.latent_size = LATENT_SIZE
        self.patch_size = PATCH_SIZE
        self.grid_size = LATENT_SIZE // PATCH_SIZE
        self.patch_dim = LATENT_CHANNELS * PATCH_SIZE * PATCH_SIZE

        self.patch_embed = nn.Linear(self.patch_dim, EMBED_DIM)
        pos = sinusoidal_2d(EMBED_DIM, self.grid_size)
        self.register_buffer("pos_embed", pos, persistent=False)

        self.time_mlp = nn.Sequential(
            TimeEmbedding(EMBED_DIM),
            nn.Linear(EMBED_DIM, EMBED_DIM * 2),
            nn.SiLU(),
            nn.Linear(EMBED_DIM * 2, EMBED_DIM),
        )
        self.class_embed = nn.Embedding(NUM_CLASSES + 1, EMBED_DIM)

        self.blocks = nn.ModuleList([
            AdaLNZeroBlock(EMBED_DIM, NUM_HEADS)
            for _ in range(NUM_LAYERS)
        ])

        self.final_norm = RMSNorm(EMBED_DIM)
        self.final_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(EMBED_DIM, EMBED_DIM * 2),
        )
        nn.init.zeros_(self.final_modulation[-1].weight)
        nn.init.zeros_(self.final_modulation[-1].bias)

        self.output = nn.Linear(EMBED_DIM, self.patch_dim)
        # DiT-style zero initialization of the final velocity projection.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        p = self.patch_size
        x = x.reshape(b, c, h // p, p, w // p, p)
        x = x.permute(0, 2, 4, 1, 3, 5)
        return x.reshape(b, -1, self.patch_dim)

    def unpatchify(self, tokens: torch.Tensor) -> torch.Tensor:
        b = tokens.shape[0]
        p = self.patch_size
        g = self.grid_size
        c = self.latent_channels
        x = tokens.reshape(b, g, g, c, p, p)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        return x.reshape(b, c, self.latent_size, self.latent_size)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        tokens = self.patch_embed(self.patchify(x_t))
        tokens = tokens + self.pos_embed.to(device=tokens.device, dtype=tokens.dtype)

        condition = self.time_mlp(t) + self.class_embed(labels)
        for block in self.blocks:
            tokens = block(tokens, condition)

        shift, scale = self.final_modulation(condition).chunk(2, dim=-1)
        tokens = self.final_norm(tokens)
        tokens = tokens * (1 + scale[:, None, :]) + shift[:, None, :]
        velocity = self.output(tokens)
        return self.unpatchify(velocity)


# ============================================================
# 5. VAE AND LATENT CACHE
# ============================================================

def get_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


def load_vae() -> Tuple[AutoencoderKL, float]:
    print(f"Loading VAE: {VAE_ID}")
    vae = AutoencoderKL.from_pretrained(VAE_ID).to(DEVICE)
    vae.eval()
    vae.requires_grad_(False)
    scale = float(getattr(vae.config, "scaling_factor", 0.18215))
    print(f"VAE scaling factor: {scale}")
    return vae, scale


@torch.no_grad()
def build_or_load_latent_cache(
    vae: AutoencoderKL, scaling_factor: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    if LATENT_CACHE.exists():
        print(f"Loading latent cache: {LATENT_CACHE}")
        cache = torch.load(LATENT_CACHE, map_location="cpu", weights_only=True)
        cached_scale = float(cache.get("scaling_factor", -1.0))
        if (
            cache.get("vae_id") == VAE_ID
            and cache.get("image_size") == IMAGE_SIZE
            and abs(cached_scale - scaling_factor) < 1e-8
        ):
            latents = cache["latents"].float()
            labels = cache["labels"].long()
            expected = (LATENT_CHANNELS, LATENT_SIZE, LATENT_SIZE)
            if tuple(latents.shape[1:]) == expected:
                print("Loaded cached latents:", tuple(latents.shape))
                return latents, labels
        print("Cache metadata/shape mismatch; rebuilding cache.")

    dataset = datasets.STL10(
        root=str(DATA_DIR),
        split="train",
        download=False,
        transform=get_transform(),
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False,
    )

    latent_chunks = []
    label_chunks = []

    print("Encoding STL-10 training images into VAE latents...")
    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(DEVICE)
        posterior = vae.encode(images).latent_dist
        # Posterior mean makes the cache deterministic and reproducible.
        z = posterior.mean * scaling_factor
        latent_chunks.append(z.cpu().float())
        label_chunks.append(labels.cpu().long())

        if batch_idx % 25 == 0:
            print(f"  Encoded batch {batch_idx + 1}/{len(loader)}")

    latents = torch.cat(latent_chunks, dim=0)
    labels = torch.cat(label_chunks, dim=0)

    torch.save({
        "latents": latents,
        "labels": labels,
        "vae_id": VAE_ID,
        "image_size": IMAGE_SIZE,
        "scaling_factor": scaling_factor,
    }, LATENT_CACHE)

    print(f"Saved latent cache: {LATENT_CACHE}")
    print("Latent tensor:", tuple(latents.shape))
    return latents, labels


# ============================================================
# 6. DATA SPLIT AND DIAGNOSTICS
# ============================================================

def make_splits(
    latents: torch.Tensor, labels: torch.Tensor
) -> Tuple[TensorDataset, TensorDataset]:
    generator = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(len(latents), generator=generator)
    val_count = max(1, int(len(indices) * VALIDATION_FRACTION))
    val_indices = indices[:val_count]
    train_indices = indices[val_count:]

    train_ds = TensorDataset(latents[train_indices], labels[train_indices])
    val_ds = TensorDataset(latents[val_indices], labels[val_indices])
    return train_ds, val_ds


def save_latent_statistics(latents: torch.Tensor) -> None:
    z = latents.float()
    stats: Dict[str, object] = {
        "shape": list(z.shape),
        "mean": float(z.mean()),
        "std": float(z.std()),
        "min": float(z.min()),
        "max": float(z.max()),
        "channel_mean": z.mean(dim=(0, 2, 3)).tolist(),
        "channel_std": z.std(dim=(0, 2, 3)).tolist(),
    }
    path = OUTPUT_DIR / "latent_statistics.json"
    path.write_text(json.dumps(stats, indent=2))
    print("Latent statistics:", json.dumps(stats, indent=2))


@torch.no_grad()
def run_vae_reconstruction(
    vae: AutoencoderKL, scaling_factor: float
) -> None:
    dataset = datasets.STL10(
        root=str(DATA_DIR),
        split="train",
        download=False,
        transform=get_transform(),
    )
    images = torch.stack([dataset[i][0] for i in range(16)]).to(DEVICE)

    posterior = vae.encode(images).latent_dist
    z = posterior.mean
    reconstruction = vae.decode(z).sample

    original = (images.clamp(-1, 1) + 1) / 2
    reconstructed = (reconstruction.clamp(-1, 1) + 1) / 2
    comparison = torch.cat([original.cpu(), reconstructed.cpu()], dim=0)

    path = OUTPUT_DIR / "vae_reconstruction.png"
    save_image(comparison, path, nrow=4)
    mse = F.mse_loss(reconstructed.float(), original.float()).item()
    print(f"VAE reconstruction MSE: {mse:.6f}")
    print(f"Saved reconstruction grid: {path}")


# ============================================================
# 7. FLOW MATCHING OBJECTIVE
# ============================================================

def flow_matching_loss(
    model: nn.Module,
    x_data: torch.Tensor,
    labels: torch.Tensor,
    train: bool = True,
) -> torch.Tensor:
    batch = x_data.shape[0]
    noise = torch.randn_like(x_data)
    t = torch.rand(batch, device=x_data.device, dtype=torch.float32)
    t_view = t[:, None, None, None]

    # t=0 is data; t=1 is Gaussian noise.
    x_t = (1.0 - t_view) * x_data + t_view * noise
    target_velocity = noise - x_data

    model_labels = labels.clone()
    if train and CFG_DROPOUT > 0:
        dropped = torch.rand(batch, device=labels.device) < CFG_DROPOUT
        model_labels[dropped] = NULL_CLASS

    prediction = model(x_t, t, model_labels)
    return F.mse_loss(prediction.float(), target_velocity.float())


# ============================================================
# 8. EMA
# ============================================================

class EMA:
    def __init__(self, model: nn.Module, decay: float):
        self.model = copy.deepcopy(model).eval()
        self.decay = decay
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        ema_params = dict(self.model.named_parameters())
        model_params = dict(model.named_parameters())
        for name, ema_param in ema_params.items():
            ema_param.lerp_(model_params[name].detach(), 1.0 - self.decay)

        # Copy buffers (including any future non-parameter state) exactly.
        ema_buffers = dict(self.model.named_buffers())
        model_buffers = dict(model.named_buffers())
        for name, ema_buffer in ema_buffers.items():
            ema_buffer.copy_(model_buffers[name])


# ============================================================
# 9. VALIDATION AND CHECKPOINTING
# ============================================================

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    max_batches: int | None = None,
) -> float:
    model.eval()
    losses = []
    for batch_idx, (z, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        z = z.to(DEVICE)
        labels = labels.to(DEVICE, dtype=torch.long)
        loss = flow_matching_loss(model, z, labels, train=False)
        losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses)) if losses else float("nan")


def save_checkpoint(
    epoch: int,
    model: nn.Module,
    ema: EMA,
    optimizer: torch.optim.Optimizer,
    history: dict,
) -> None:
    payload = {
        "epoch": epoch,
        "model": model.state_dict(),
        "ema": ema.model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "history": history,
        "config": {
            "image_size": IMAGE_SIZE,
            "latent_channels": LATENT_CHANNELS,
            "latent_size": LATENT_SIZE,
            "patch_size": PATCH_SIZE,
            "embed_dim": EMBED_DIM,
            "heads": NUM_HEADS,
            "layers": NUM_LAYERS,
            "vae_id": VAE_ID,
            "objective": "linear_flow_matching_velocity",
        },
    }
    temporary_path = CHECKPOINT_PATH.with_suffix(".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(CHECKPOINT_PATH)
    print(f"Checkpoint saved: {CHECKPOINT_PATH}")


def load_checkpoint(
    model: nn.Module,
    ema: EMA,
    optimizer: torch.optim.Optimizer,
) -> Tuple[int, dict]:
    if not CHECKPOINT_PATH.exists():
        return 0, {"train_loss": [], "val_loss": []}

    print(f"Resuming checkpoint: {CHECKPOINT_PATH}")
    checkpoint = torch.load(
        CHECKPOINT_PATH, map_location=DEVICE, weights_only=True
    )
    model.load_state_dict(checkpoint["model"])
    ema.model.load_state_dict(checkpoint["ema"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    history = checkpoint.get(
        "history", {"train_loss": [], "val_loss": []}
    )
    return int(checkpoint["epoch"]), history


# ============================================================
# 10. FLOW SAMPLING + CLASSIFIER-FREE GUIDANCE
# ============================================================

@torch.no_grad()
def predict_velocity_cfg(
    model: nn.Module,
    x: torch.Tensor,
    t: torch.Tensor,
    labels: torch.Tensor,
    cfg_scale: float,
) -> torch.Tensor:
    if cfg_scale == 1.0:
        return model(x, t, labels)

    null_labels = torch.full_like(labels, NULL_CLASS)
    x_in = torch.cat([x, x], dim=0)
    t_in = torch.cat([t, t], dim=0)
    labels_in = torch.cat([labels, null_labels], dim=0)

    conditional, unconditional = model(x_in, t_in, labels_in).chunk(2, dim=0)
    return unconditional + cfg_scale * (conditional - unconditional)


@torch.no_grad()
def sample_latents(
    model: nn.Module,
    labels: torch.Tensor,
    steps: int,
    cfg_scale: float = CFG_SCALE,
    solver: str = "euler",
    initial_noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Integrate dx/dt = v(x,t) backwards from t=1 (noise) to t=0 (data).
    Euler and explicit Heun are supported.
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if solver not in {"euler", "heun"}:
        raise ValueError("solver must be 'euler' or 'heun'")

    model.eval()
    labels = labels.to(DEVICE, dtype=torch.long)
    batch = labels.shape[0]
    if initial_noise is None:
        x = torch.randn(
            batch, LATENT_CHANNELS, LATENT_SIZE, LATENT_SIZE,
            device=DEVICE, dtype=torch.float32
        )
    else:
        x = initial_noise.to(
            device=DEVICE,
            dtype=torch.float32
        ).clone()

    dt = -1.0 / steps
    for index in range(steps):
        t_now = 1.0 - index / steps
        t_next = 1.0 - (index + 1) / steps
        t = torch.full((batch,), t_now, device=DEVICE, dtype=torch.float32)

        velocity = predict_velocity_cfg(model, x, t, labels, cfg_scale)
        x_euler = x + dt * velocity

        if solver == "euler" or index == steps - 1:
            x = x_euler
        else:
            t2 = torch.full((batch,), t_next, device=DEVICE, dtype=torch.float32)
            velocity_next = predict_velocity_cfg(
                model, x_euler, t2, labels, cfg_scale
            )
            x = x + (dt * 0.5) * (velocity + velocity_next)

    return x


@torch.no_grad()
def decode_latents(
    vae: AutoencoderKL, latents: torch.Tensor, scaling_factor: float
) -> torch.Tensor:
    decoded = vae.decode(latents / scaling_factor).sample
    return (decoded.clamp(-1, 1) + 1) / 2


@torch.no_grad()
def save_class_grid(
    model: nn.Module,
    vae: AutoencoderKL,
    scaling_factor: float,
    epoch_label: str,
    steps: int,
    solver: str = "euler",
    initial_noise: torch.Tensor | None = None,
) -> Path:
    labels = torch.arange(NUM_CLASSES, device=DEVICE).repeat_interleave(
        SAMPLES_PER_CLASS
    )
    # Generate reproducible starting noise.
    generator = torch.Generator(device="cpu").manual_seed(SEED + 1234)

    initial_noise = torch.randn(
        len(labels),
        LATENT_CHANNELS,
        LATENT_SIZE,
        LATENT_SIZE,
        generator=generator,
        device="cpu",
        dtype=torch.float32,
    ).to(DEVICE)

    z = sample_latents(
        model,
        labels,
        steps=steps,
        solver=solver,
        initial_noise=initial_noise,
    )
    images = decode_latents(vae, z, scaling_factor)

    path = OUTPUT_DIR / f"samples_{epoch_label}_{solver}_{steps}steps.png"
    save_image(images.cpu(), path, nrow=SAMPLES_PER_CLASS)
    print(f"Saved samples: {path}")
    return path


# ============================================================
# 11. PLOTS
# ============================================================

def save_loss_plot(history: dict) -> None:
    if not history.get("train_loss"):
        return

    plt.figure(figsize=(9, 5))
    plt.plot(history["train_loss"], label="Train")
    if history.get("val_loss"):
        plt.plot(history["val_loss"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Flow matching velocity MSE")
    plt.title("Hybrid Latent Flow DiT training")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    path = OUTPUT_DIR / "loss_curve.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved loss curve: {path}")


# ============================================================
# 12. MAIN TRAINING
# ============================================================

def main() -> None:
    print("=" * 68)
    print("HYBRID LATENT FLOW DiT v1.0")
    print("=" * 68)
    print("Device:", DEVICE)
    if DEVICE.type == "mps":
        print("Apple Silicon MPS selected. Training in FP32.")
    elif DEVICE.type == "cpu":
        print("WARNING: MPS unavailable; running on CPU.")
    print(f"Batch size: {BATCH_SIZE} | Epochs: {EPOCHS}")
    print(f"Transformer: {NUM_LAYERS} layers, {EMBED_DIM} dim, {NUM_HEADS} heads")

    CONFIG_PATH.write_text(json.dumps({
        "device": str(DEVICE),
        "seed": SEED,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "layers": NUM_LAYERS,
        "embedding_dim": EMBED_DIM,
        "heads": NUM_HEADS,
        "objective": "linear_flow_matching_velocity",
        "vae": VAE_ID,
        "precision": "float32",
    }, indent=2))

    vae, scaling_factor = load_vae()
    run_vae_reconstruction(vae, scaling_factor)

    latents, labels = build_or_load_latent_cache(vae, scaling_factor)
    save_latent_statistics(latents)

    train_ds, val_ds = make_splits(latents, labels)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, drop_last=True, pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, drop_last=False, pin_memory=False,
    )

    model = HybridLatentFlowDiT().to(DEVICE)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable DiT parameters: {trainable:,}")

    ema = EMA(model, EMA_DECAY)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    start_epoch, history = load_checkpoint(model, ema, optimizer)
    if start_epoch >= EPOCHS:
        print("Checkpoint already reached configured EPOCHS.")
        print("Increase EPOCHS or move the checkpoint to start a fresh run.")
        return

    try:
        for epoch in range(start_epoch, EPOCHS):
            model.train()
            epoch_losses = []
            start_time = time.perf_counter()

            for batch_idx, (z, batch_labels) in enumerate(train_loader):
                z = z.to(DEVICE, dtype=torch.float32)
                batch_labels = batch_labels.to(DEVICE, dtype=torch.long)

                optimizer.zero_grad(set_to_none=True)
                loss = flow_matching_loss(
                    model, z, batch_labels, train=True
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
                ema.update(model)

                epoch_losses.append(float(loss.item()))

                if batch_idx % 25 == 0:
                    print(
                        f"Epoch {epoch + 1:03d}/{EPOCHS} "
                        f"| Batch {batch_idx + 1:03d}/{len(train_loader)} "
                        f"| Loss {loss.item():.5f}",
                        flush=True,
                    )

            train_loss = float(np.mean(epoch_losses))
            # Evaluate the EMA weights for a more stable validation trace.
            val_loss = evaluate(ema.model, val_loader)

            history.setdefault("train_loss", []).append(train_loss)
            history.setdefault("val_loss", []).append(val_loss)

            elapsed = (time.perf_counter() - start_time) / 60.0
            print(
                f"\nEpoch {epoch + 1}/{EPOCHS} complete "
                f"| train={train_loss:.6f} "
                f"| val(EMA)={val_loss:.6f} "
                f"| {elapsed:.2f} min",
                flush=True,
            )

            save_checkpoint(epoch + 1, model, ema, optimizer, history)
            save_loss_plot(history)

            if (epoch + 1) % PREVIEW_EVERY == 0:
                save_class_grid(
                    ema.model, vae, scaling_factor,
                    epoch_label=f"epoch{epoch + 1:03d}",
                    steps=PREVIEW_STEPS,
                    solver="euler",
                )

    except KeyboardInterrupt:
        print("\nInterrupted. Saving the latest checkpoint...")
        # History stores the total number of fully completed epochs.
        completed_epoch = len(history.get("train_loss", []))
        save_checkpoint(completed_epoch, model, ema, optimizer, history)
        print("You can rerun the same command to resume.")
        return

    print("\nTraining finished. Running final sampling comparison...")
    for steps in FINAL_SAMPLE_STEPS:
        save_class_grid(
            ema.model, vae, scaling_factor,
            epoch_label="final",
            steps=steps,
            solver="euler",
        )

    # Heun comparison at a moderate step count.
    save_class_grid(
        ema.model, vae, scaling_factor,
        epoch_label="final",
        steps=50,
        solver="heun",
    )

    print("\nExperiment completed.")
    print("Outputs:", OUTPUT_DIR.resolve())
    print("Checkpoint:", CHECKPOINT_PATH.resolve())


if __name__ == "__main__":
    main()
