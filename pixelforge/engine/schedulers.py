"""Sampler (scheduler) registry for SD-style pipelines."""
from __future__ import annotations

from diffusers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    LCMScheduler,
    PNDMScheduler,
    UniPCMultistepScheduler,
)

# name -> (class, extra kwargs)
SAMPLERS: dict[str, tuple[type, dict]] = {
    "DPM++ 2M Karras": (DPMSolverMultistepScheduler, {"use_karras_sigmas": True}),
    "DPM++ 2M": (DPMSolverMultistepScheduler, {}),
    "Euler a": (EulerAncestralDiscreteScheduler, {}),
    "Euler": (EulerDiscreteScheduler, {}),
    "UniPC": (UniPCMultistepScheduler, {}),
    "DDIM": (DDIMScheduler, {}),
    "PNDM": (PNDMScheduler, {}),
    "LCM": (LCMScheduler, {}),
}

SAMPLER_NAMES = [n for n in SAMPLERS if n != "LCM"]


def make_scheduler(name: str, base_config):
    cls, kwargs = SAMPLERS.get(name, SAMPLERS["DPM++ 2M Karras"])
    return cls.from_config(base_config, **kwargs)
