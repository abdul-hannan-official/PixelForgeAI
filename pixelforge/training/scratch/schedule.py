"""DDPM noise schedule and samplers, written from scratch in plain PyTorch.

The big idea (Ho et al., 2020, "Denoising Diffusion Probabilistic Models")
---------------------------------------------------------------------------
**Forward process (adding noise).** Pick T steps (usually 1000). At step t we
mix the image with a little Gaussian noise; after T steps nothing but noise is
left. The amount added per step is ``beta_t``. A neat maths fact lets us jump
straight from the clean image x0 to any step t in one go:

    x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise

where ``alpha_t = 1 - beta_t`` and ``alpha_bar_t = alpha_1 * alpha_2 * ... * alpha_t``
("how much of the original signal survives"). alpha_bar goes from ≈1 (t=0,
clean) down to ≈0 (t=T, pure noise). That formula is :meth:`q_sample`.

**Training.** Pick a random t, noise an image with :meth:`q_sample`, and train
the network to predict the noise. Loss = mean squared error. That's it!

**Reverse process (generating).** Start from pure noise x_T and repeatedly ask
the network for the noise, then remove a bit of it:

* **DDPM** (ancestral) sampling walks back through *all* T steps, adding a
  little fresh noise each time. High quality, but 1000 network calls.
* **DDIM** sampling (Song et al., 2020) skips steps — e.g. 50 instead of 1000 —
  by jumping along the same path deterministically (``eta=0``). ``eta=1``
  makes it behave like DDPM again.

**Classifier-free guidance (CFG).** During training we sometimes hide the class
label (replace it with the "null class"). At sampling we run the model twice —
with the label and without — and push the prediction *away* from the
unconditional one:  ``eps = eps_uncond + w * (eps_cond - eps_uncond)``.
``w = 1`` means no guidance; ``w = 2..5`` gives images that match the class more
strongly (at some cost of variety).
"""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn


def make_betas(num_timesteps: int, kind: str = "linear") -> torch.Tensor:
    """Return the per-step noise amounts beta_1..beta_T (float64 for precision).

    * ``linear``: betas rise linearly from 1e-4 to 0.02 (original DDPM).
    * ``cosine``: Nichol & Dhariwal (2021). alpha_bar follows a cosine curve, so
      images are destroyed more gradually — often better for small images.
    """
    if kind == "linear":
        scale = 1000.0 / num_timesteps  # keep the same overall noise if T != 1000
        return torch.linspace(scale * 1e-4, scale * 0.02, num_timesteps, dtype=torch.float64)
    if kind == "cosine":
        s = 0.008
        steps = torch.arange(num_timesteps + 1, dtype=torch.float64) / num_timesteps
        alpha_bar = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        alpha_bar = alpha_bar / alpha_bar[0]
        betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
        return betas.clamp(max=0.999)
    raise ValueError(f"Unknown beta schedule {kind!r} (use 'linear' or 'cosine')")


def _extract(arr: torch.Tensor, t: torch.Tensor, ndim: int) -> torch.Tensor:
    """Pick ``arr[t]`` for each item of the batch and reshape to [B,1,1,1] so
    it broadcasts against images."""
    out = arr.to(t.device)[t].float()
    return out.reshape(-1, *([1] * (ndim - 1)))


class NoiseSchedule:
    """Holds all the precomputed constants and implements noising & sampling."""

    def __init__(self, num_timesteps: int = 1000, beta_schedule: str = "linear"):
        self.num_timesteps = num_timesteps
        self.beta_schedule = beta_schedule

        betas = make_betas(num_timesteps, beta_schedule)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)                       # alpha_bar_t
        alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float64), alphas_cumprod[:-1]])

        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.alphas_cumprod_prev = alphas_cumprod_prev
        self.sqrt_alphas_cumprod = alphas_cumprod.sqrt()
        self.sqrt_one_minus_alphas_cumprod = (1.0 - alphas_cumprod).sqrt()
        self.sqrt_recip_alphas_cumprod = (1.0 / alphas_cumprod).sqrt()
        self.sqrt_recipm1_alphas_cumprod = (1.0 / alphas_cumprod - 1).sqrt()

        # Posterior q(x_{t-1} | x_t, x0): the "true" distribution of the
        # slightly-less-noisy image, given the noisy one and the clean one.
        # Its mean is coef1 * x0 + coef2 * x_t, its variance is below.
        self.posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        # log of the variance; the t=0 entry is 0, so reuse t=1 to avoid log(0).
        self.posterior_log_variance_clipped = torch.log(
            torch.cat([self.posterior_variance[1:2], self.posterior_variance[1:]])
        )
        self.posterior_mean_coef1 = betas * alphas_cumprod_prev.sqrt() / (1.0 - alphas_cumprod)
        self.posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * alphas.sqrt() / (1.0 - alphas_cumprod)

    def config(self) -> dict:
        return {"num_timesteps": self.num_timesteps, "beta_schedule": self.beta_schedule}

    # ------------------------------------------------------------------ #
    # Forward process
    # ------------------------------------------------------------------ #
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        """Noise clean images ``x0`` to timestep ``t`` in one jump (see module doc)."""
        if noise is None:
            noise = torch.randn_like(x0)
        return (_extract(self.sqrt_alphas_cumprod, t, x0.ndim) * x0
                + _extract(self.sqrt_one_minus_alphas_cumprod, t, x0.ndim) * noise)

    def predict_x0_from_eps(self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """Invert q_sample: if we know the noise, we can recover the clean image."""
        return (_extract(self.sqrt_recip_alphas_cumprod, t, x_t.ndim) * x_t
                - _extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.ndim) * eps)

    # ------------------------------------------------------------------ #
    # Model call with classifier-free guidance
    # ------------------------------------------------------------------ #
    @staticmethod
    def model_eps(model: nn.Module, x: torch.Tensor, t: torch.Tensor,
                  y: torch.Tensor | None = None, guidance: float = 1.0) -> torch.Tensor:
        """Predict noise, applying CFG when a label is given and guidance != 1."""
        null = getattr(model, "null_class", None)
        if y is None or null is None or guidance == 1.0:
            return model(x, t, y).float()
        # Run conditional and unconditional in ONE batch (2x size) for speed.
        y_null = torch.full_like(y, null)
        eps = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, y_null])).float()
        eps_cond, eps_uncond = eps.chunk(2)
        return eps_uncond + guidance * (eps_cond - eps_uncond)

    # ------------------------------------------------------------------ #
    # Samplers
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def ddpm_sample(self, model: nn.Module, shape: tuple, y: torch.Tensor | None = None,
                    guidance: float = 1.0, generator: torch.Generator | None = None,
                    device: torch.device | str = "cpu",
                    progress: Callable[[int, int], None] | None = None) -> torch.Tensor:
        """Ancestral DDPM sampling through all T steps. Returns images in [-1, 1]."""
        x = torch.randn(shape, generator=generator).to(device)  # start: pure noise
        T = self.num_timesteps
        for i, step in enumerate(reversed(range(T))):
            t = torch.full((shape[0],), step, device=device, dtype=torch.long)
            eps = self.model_eps(model, x, t, y, guidance)
            # 1) Guess the clean image, clip it to the valid range [-1, 1].
            x0 = self.predict_x0_from_eps(x, t, eps).clamp(-1, 1)
            # 2) Mean of the slightly-less-noisy image (posterior mean).
            mean = (_extract(self.posterior_mean_coef1, t, x.ndim) * x0
                    + _extract(self.posterior_mean_coef2, t, x.ndim) * x)
            # 3) Add fresh noise (except at the very last step).
            if step > 0:
                noise = torch.randn(shape, generator=generator).to(device)
                log_var = _extract(self.posterior_log_variance_clipped, t, x.ndim)
                x = mean + torch.exp(0.5 * log_var) * noise
            else:
                x = mean
            if progress:
                progress(i + 1, T)
        return x.clamp(-1, 1)

    @torch.no_grad()
    def ddim_sample(self, model: nn.Module, shape: tuple, steps: int = 50, eta: float = 0.0,
                    y: torch.Tensor | None = None, guidance: float = 1.0,
                    generator: torch.Generator | None = None, device: torch.device | str = "cpu",
                    progress: Callable[[int, int], None] | None = None) -> torch.Tensor:
        """DDIM sampling with ``steps`` evenly spaced timesteps.

        For each pair (t → t_prev):
            x0_pred  = clean-image guess from the predicted noise
            x_prev   = sqrt(ab_prev) * x0_pred                (signal part)
                     + sqrt(1 - ab_prev - sigma²) * eps        (direction to x_t)
                     + sigma * fresh_noise                     (randomness; 0 if eta=0)
        """
        steps = max(1, min(steps, self.num_timesteps))
        # e.g. T=1000, steps=50 → [999, 979, ..., 19] (descending)
        timesteps = torch.linspace(self.num_timesteps - 1, 0, steps).round().long().tolist()
        x = torch.randn(shape, generator=generator).to(device)
        ac = self.alphas_cumprod
        for i, step in enumerate(timesteps):
            prev = timesteps[i + 1] if i + 1 < len(timesteps) else -1
            t = torch.full((shape[0],), step, device=device, dtype=torch.long)
            eps = self.model_eps(model, x, t, y, guidance)
            ab_t = float(ac[step])
            ab_prev = float(ac[prev]) if prev >= 0 else 1.0
            x0 = self.predict_x0_from_eps(x, t, eps).clamp(-1, 1)
            # Re-derive eps from the clipped x0 so both stay consistent.
            eps = (x - math.sqrt(ab_t) * x0) / math.sqrt(1 - ab_t)
            sigma = eta * math.sqrt((1 - ab_prev) / (1 - ab_t) * (1 - ab_t / ab_prev))
            dir_xt = math.sqrt(max(1 - ab_prev - sigma ** 2, 0.0)) * eps
            x = math.sqrt(ab_prev) * x0 + dir_xt
            if sigma > 0:
                x = x + sigma * torch.randn(shape, generator=generator).to(device)
            if progress:
                progress(i + 1, len(timesteps))
        return x.clamp(-1, 1)

    def sample(self, model: nn.Module, shape: tuple, sampler: str = "ddim", steps: int = 50,
               eta: float = 0.0, **kw) -> torch.Tensor:
        """Dispatch to ``ddim_sample`` or ``ddpm_sample`` (which always uses all T steps)."""
        sampler = sampler.lower()
        if sampler == "ddpm":
            return self.ddpm_sample(model, shape, **kw)
        if sampler == "ddim":
            return self.ddim_sample(model, shape, steps=steps, eta=eta, **kw)
        raise ValueError(f"Unknown sampler {sampler!r} (use 'ddim' or 'ddpm')")
