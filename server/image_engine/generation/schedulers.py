"""Architecture-compatible scheduler construction.

Only schedulers that match each model's training objective are exposed:
SD 1.5 and PixArt-Alpha are epsilon-prediction DDPM models; Sana (flow matching)
and Würstchen (its own DDPM variant) keep their native schedulers.
"""

from __future__ import annotations

from typing import Any

from diffusers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    UniPCMultistepScheduler,
)

from ..core.exceptions import InvalidRequestError


def make_scheduler(model_key: str, name: str, base_config: Any) -> Any | None:
    """Return a new scheduler, or ``None`` to keep the pipeline's native scheduler."""
    if name in ("default", "native", ""):
        if model_key == "sd15":
            name = "dpmpp_2m_karras"
        else:
            return None
    if model_key == "sd15":
        table: dict[str, Any] = {
            "dpmpp_2m_karras": lambda: DPMSolverMultistepScheduler.from_config(
                base_config, use_karras_sigmas=True, algorithm_type="dpmsolver++"
            ),
            "euler": lambda: EulerDiscreteScheduler.from_config(base_config),
            "euler_a": lambda: EulerAncestralDiscreteScheduler.from_config(base_config),
            "ddim": lambda: DDIMScheduler.from_config(base_config),
            "unipc": lambda: UniPCMultistepScheduler.from_config(base_config),
        }
    elif model_key == "pixart":
        table = {
            "dpmpp_2m": lambda: DPMSolverMultistepScheduler.from_config(base_config),
            "euler": lambda: EulerDiscreteScheduler.from_config(base_config),
            "ddim": lambda: DDIMScheduler.from_config(base_config),
        }
    else:
        raise InvalidRequestError(f"{model_key} only supports its native scheduler")
    if name not in table:
        raise InvalidRequestError(f"Scheduler '{name}' is not compatible with {model_key}; choose from {sorted(table)}")
    return table[name]()
