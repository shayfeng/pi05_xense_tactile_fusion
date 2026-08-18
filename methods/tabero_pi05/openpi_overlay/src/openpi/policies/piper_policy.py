"""Piper single-arm robot policy transforms for openpi.

Maps Piper observations to the pi0/pi0.5 model's expected format.

Image slots (baseline, 3 images):
    base_0_rgb       <- front camera
    left_wrist_0_rgb <- wrist camera
    right_wrist_0_rgb <- zeros (masked out)

Image slots (separate_tactile, 5 images):
    base_0_rgb        <- front camera
    left_wrist_0_rgb  <- wrist camera
    right_wrist_0_rgb <- zeros (masked out, kept for structural consistency)
    tactile_left_rgb  <- left tactile sensor
    tactile_right_rgb <- right tactile sensor
"""

import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_piper_example() -> dict:
    """Creates a random input example for testing Piper policy inference."""
    return {
        "observation/image": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation/tactile_left_image": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation/tactile_right_image": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation/state": np.random.rand(7).astype(np.float32),
        "prompt": "pick up and place the disposable cup",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class PiperInputs(transforms.DataTransformFn):
    """Convert Piper observations to pi0/pi0.5 model input format.

    Used for both training (from LeRobot dataset) and inference (from openpi-client).
    """

    model_type: _model.ModelType
    separate_tactile: bool = False

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])

        images = {
            "base_0_rgb": base_image,
            "left_wrist_0_rgb": wrist_image,
            "right_wrist_0_rgb": np.zeros_like(base_image),
        }
        image_mask = {
            "base_0_rgb": np.True_,
            "left_wrist_0_rgb": np.True_,
            "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
        }

        if self.separate_tactile:
            tac_l_key = "observation/tactile_left_image"
            tac_r_key = "observation/tactile_right_image"
            images["tactile_left_rgb"] = _parse_image(data[tac_l_key]) if tac_l_key in data else np.zeros_like(base_image)
            images["tactile_right_rgb"] = _parse_image(data[tac_r_key]) if tac_r_key in data else np.zeros_like(base_image)
            image_mask["tactile_left_rgb"] = np.True_ if tac_l_key in data else np.False_
            image_mask["tactile_right_rgb"] = np.True_ if tac_r_key in data else np.False_

        inputs = {
            "state": data["observation/state"],
            "image": images,
            "image_mask": image_mask,
        }

        if "actions" in data:
            inputs["actions"] = data["actions"]

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class PiperOutputs(transforms.DataTransformFn):
    """Convert model output actions back to Piper's 7-dim action space.

    Piper action: [q1..q6 in rad, gripper in mm] = 7 dims.
    The model pads to 32 dims internally, so we truncate back to 7.
    """

    action_dim: int = 7

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :self.action_dim])}
