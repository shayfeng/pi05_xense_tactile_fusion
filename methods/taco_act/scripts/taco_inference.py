from __future__ import annotations

import cv2
import numpy as np
import torch

from paper1_taco.datasets import _TacOImageTransform, _to_tensor


class TacOInference:
    def __init__(self, checkpoint: dict, device: torch.device) -> None:
        self.checkpoint = checkpoint
        self.device = device
        config = checkpoint["config"]
        stats = checkpoint["normalization_stats"]
        self.visual_transform = _TacOImageTransform(config, training=False, modality="visual")
        self.tactile_transform = _TacOImageTransform(config, training=False, modality="tactile")
        self.state_mean = np.asarray(stats["state_mean"], dtype=np.float32)
        self.state_std = np.asarray(stats["state_std"], dtype=np.float32)
        self.action_mean = np.asarray(stats["action_mean"], dtype=np.float32)
        self.action_std = np.asarray(stats["action_std"], dtype=np.float32)

    def prepare(
        self,
        state_raw: np.ndarray,
        front_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        tactile_left_bgr: np.ndarray,
        tactile_right_bgr: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        visual = self.visual_transform(_to_tensor([wrist_rgb, front_rgb])).unsqueeze(0)
        tactile = self.tactile_transform(
            _to_tensor(
                [
                    cv2.cvtColor(tactile_left_bgr, cv2.COLOR_BGR2RGB),
                    cv2.cvtColor(tactile_right_bgr, cv2.COLOR_BGR2RGB),
                ]
            )
        ).unsqueeze(0)
        normalized_state = (state_raw - self.state_mean) / self.state_std
        state = torch.from_numpy(normalized_state.astype(np.float32)).unsqueeze(0)
        return visual.to(self.device), tactile.to(self.device), state.to(self.device)

    def prepare_vision(
        self,
        state_raw: np.ndarray,
        front_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        visual = self.visual_transform(_to_tensor([wrist_rgb, front_rgb])).unsqueeze(0)
        normalized_state = (state_raw - self.state_mean) / self.state_std
        state = torch.from_numpy(normalized_state.astype(np.float32)).unsqueeze(0)
        return visual.to(self.device), state.to(self.device)

    def predict_first_action(
        self,
        model: torch.nn.Module,
        visual: torch.Tensor,
        tactile: torch.Tensor | None,
        state: torch.Tensor,
    ) -> np.ndarray:
        amp_enabled = bool(self.checkpoint["config"]["runtime"]["amp"]) and self.device.type == "cuda"
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type,
            enabled=amp_enabled,
        ):
            prediction, posterior_mean, posterior_logvar = model(visual, tactile, state)
        if posterior_mean is not None or posterior_logvar is not None:
            raise RuntimeError("rollout unexpectedly used the CVAE posterior path")
        normalized_action = prediction[0, 0].float().cpu().numpy()
        action = normalized_action * self.action_std + self.action_mean
        if not np.isfinite(action).all():
            raise RuntimeError(f"policy produced a non-finite action: {action}")
        return action.astype(np.float32)
