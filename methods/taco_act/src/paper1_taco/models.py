from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class FrozenBatchNorm2d(nn.Module):
    """BatchNorm with fixed statistics, suitable for small robot-policy batches."""

    def __init__(self, channels: int):
        super().__init__()
        self.register_buffer("weight", torch.ones(channels))
        self.register_buffer("bias", torch.zeros(channels))
        self.register_buffer("running_mean", torch.zeros(channels))
        self.register_buffer("running_var", torch.ones(channels))

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        scale = self.weight * torch.rsqrt(self.running_var + 1.0e-5)
        bias = self.bias - self.running_mean * scale
        return tensor * scale.reshape(1, -1, 1, 1) + bias.reshape(1, -1, 1, 1)


def _replace_batch_norm(
    module: nn.Module,
    *,
    mode: str,
    features_per_group: int,
) -> nn.Module:
    """Replace ResNet BatchNorm without losing its initialized affine values."""

    for name, child in list(module.named_children()):
        if not isinstance(child, nn.BatchNorm2d):
            _replace_batch_norm(child, mode=mode, features_per_group=features_per_group)
            continue
        if mode == "frozen":
            replacement: nn.Module = FrozenBatchNorm2d(child.num_features)
            with torch.no_grad():
                replacement.weight.copy_(child.weight)
                replacement.bias.copy_(child.bias)
                replacement.running_mean.copy_(child.running_mean)
                replacement.running_var.copy_(child.running_var)
        elif mode == "group":
            groups = max(1, child.num_features // features_per_group)
            while child.num_features % groups:
                groups -= 1
            replacement = nn.GroupNorm(groups, child.num_features)
            with torch.no_grad():
                replacement.weight.copy_(child.weight)
                replacement.bias.copy_(child.bias)
        else:
            raise ValueError(f"unsupported normalization mode {mode!r}")
        setattr(module, name, replacement)
    return module


class TinySpatialEncoder(nn.Module):
    """Small test-only backbone selected by the smoke configuration."""

    out_channels = 128

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, self.out_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, self.out_channels),
            nn.GELU(),
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.network(tensor)


class ResNet18SpatialEncoder(nn.Module):
    out_channels = 512

    def __init__(
        self,
        *,
        imagenet_init: bool,
        normalization: str,
        features_per_group: int,
    ):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if imagenet_init else None
        backbone = resnet18(weights=weights)
        _replace_batch_norm(
            backbone,
            mode=normalization,
            features_per_group=features_per_group,
        )
        self.network = nn.Sequential(*list(backbone.children())[:-2])

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.network(tensor)


def _build_spatial_encoder(
    backbone: str,
    *,
    imagenet_init: bool,
    modality: str,
    features_per_group: int,
) -> nn.Module:
    if backbone == "tiny":
        return TinySpatialEncoder()
    if backbone != "resnet18":
        raise ValueError(f"unsupported backbone {backbone!r}; expected 'resnet18' or 'tiny'")
    normalization = "frozen" if modality == "visual" else "group"
    return ResNet18SpatialEncoder(
        imagenet_init=imagenet_init,
        normalization=normalization,
        features_per_group=features_per_group,
    )


def _sine_position_2d(
    height: int,
    width: int,
    dimension: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if dimension % 4:
        raise ValueError("model.hidden_dim must be divisible by 4")
    y, x = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    quarter = dimension // 4
    frequency = torch.arange(quarter, device=device, dtype=torch.float32)
    frequency = 1.0 / (10000 ** (frequency / max(quarter - 1, 1)))
    x_phase = x.reshape(-1, 1) * frequency.reshape(1, -1)
    y_phase = y.reshape(-1, 1) * frequency.reshape(1, -1)
    position = torch.cat(
        [x_phase.sin(), x_phase.cos(), y_phase.sin(), y_phase.cos()],
        dim=-1,
    )
    return position.to(dtype=dtype).unsqueeze(0)


def _stream_count(config: dict[str, Any], modality: str) -> int:
    dataset = config["dataset"]
    explicit = dataset.get(f"{modality}_streams")
    if explicit is not None:
        return len(explicit)
    streams = dataset.get("streams", {})
    prefix = "cam" if modality == "visual" else "tac"
    return sum(str(name).startswith(prefix) for name in streams)


class TacOACT(nn.Module):
    """Independent TacO-style ACT CVAE for Paper1.

    Both camera views share one visual encoder. B1 additionally shares one
    tactile encoder across the left and right tactile cameras. Spatial feature
    maps are fused as observation tokens before ACT's action-query decoder.
    """

    def __init__(self, config: dict[str, Any], variant: str):
        super().__init__()
        normalized_variant = variant.upper()
        if normalized_variant not in {"B0", "B1"}:
            raise ValueError("variant must be B0 or B1")
        self.variant = normalized_variant
        self.use_tactile = normalized_variant == "B1"

        model_config = config["model"]
        dataset_config = config["dataset"]
        self.state_dim = len(dataset_config["state_indices"])
        self.action_dim = len(dataset_config["action_indices"])
        self.chunk_size = int(model_config["chunk_size"])
        self.hidden_dim = int(model_config["hidden_dim"])
        self.latent_dim = int(model_config["latent_dim"])
        self.visual_count = _stream_count(config, "visual")
        configured_tactile_count = _stream_count(config, "tactile")
        self.tactile_count = configured_tactile_count if self.use_tactile else 0

        if self.visual_count != 2:
            raise ValueError(f"Paper1 TacO requires exactly two visual streams, got {self.visual_count}")
        if configured_tactile_count != 2:
            raise ValueError(
                f"Paper1 TacO configuration requires exactly two tactile streams, got {configured_tactile_count}"
            )
        if self.state_dim != self.action_dim:
            raise ValueError("TacO joint-position policy requires equal state and action dimensions")
        if self.chunk_size <= 0 or self.latent_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError("chunk_size, latent_dim, and hidden_dim must be positive")
        heads = int(model_config["nheads"])
        if heads <= 0 or self.hidden_dim % heads:
            raise ValueError("model.hidden_dim must be divisible by model.nheads")
        if self.hidden_dim % 4:
            raise ValueError("model.hidden_dim must be divisible by 4")

        features_per_group = int(model_config["group_norm_features_per_group"])
        if features_per_group <= 0:
            raise ValueError("model.group_norm_features_per_group must be positive")
        backbone = str(model_config["backbone"])
        self.visual_encoder = _build_spatial_encoder(
            backbone,
            imagenet_init=bool(model_config["imagenet_visual_init"]),
            modality="visual",
            features_per_group=features_per_group,
        )
        self.visual_projection = nn.Conv2d(
            self.visual_encoder.out_channels,
            self.hidden_dim,
            kernel_size=1,
        )
        if self.use_tactile:
            self.tactile_encoder: nn.Module | None = _build_spatial_encoder(
                backbone,
                imagenet_init=bool(model_config["imagenet_tactile_init"]),
                modality="tactile",
                features_per_group=features_per_group,
            )
            self.tactile_projection: nn.Module | None = nn.Conv2d(
                self.tactile_encoder.out_channels,
                self.hidden_dim,
                kernel_size=1,
            )
        else:
            # B0 contains no tactile parameters and rejects all tactile inputs.
            self.tactile_encoder = None
            self.tactile_projection = None

        total_streams = self.visual_count + self.tactile_count
        self.stream_embeddings = nn.Parameter(
            torch.empty(1, total_streams, self.hidden_dim, 1, 1)
        )

        dropout = float(model_config["dropout"])
        feedforward = int(model_config["dim_feedforward"])
        self.action_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=self.hidden_dim,
                nhead=heads,
                dim_feedforward=feedforward,
                dropout=dropout,
                activation="relu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=int(model_config["action_encoder_layers"]),
            norm=nn.LayerNorm(self.hidden_dim),
        )
        self.observation_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=self.hidden_dim,
                nhead=heads,
                dim_feedforward=feedforward,
                dropout=dropout,
                activation="relu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=int(model_config["observation_encoder_layers"]),
            norm=nn.LayerNorm(self.hidden_dim),
        )
        self.action_decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model=self.hidden_dim,
                nhead=heads,
                dim_feedforward=feedforward,
                dropout=dropout,
                activation="relu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=int(model_config["decoder_layers"]),
            norm=nn.LayerNorm(self.hidden_dim),
        )

        self.posterior_action_input = nn.Linear(self.action_dim, self.hidden_dim)
        self.posterior_state_input = nn.Linear(self.state_dim, self.hidden_dim)
        self.posterior_cls = nn.Parameter(torch.empty(1, 1, self.hidden_dim))
        self.posterior_positions = nn.Parameter(
            torch.empty(1, self.chunk_size + 2, self.hidden_dim)
        )
        self.latent_distribution = nn.Linear(self.hidden_dim, self.latent_dim * 2)
        self.latent_to_hidden = nn.Linear(self.latent_dim, self.hidden_dim)

        self.state_to_hidden = nn.Linear(self.state_dim, self.hidden_dim)
        self.state_position = nn.Parameter(torch.empty(1, 1, self.hidden_dim))
        self.latent_position = nn.Parameter(torch.empty(1, 1, self.hidden_dim))
        self.action_queries = nn.Parameter(
            torch.empty(1, self.chunk_size, self.hidden_dim)
        )
        self.action_head = nn.Linear(self.hidden_dim, self.action_dim)
        self._reset_learned_tokens()

    def _reset_learned_tokens(self) -> None:
        for parameter in (
            self.stream_embeddings,
            self.posterior_cls,
            self.posterior_positions,
            self.state_position,
            self.latent_position,
            self.action_queries,
        ):
            nn.init.normal_(parameter, std=0.02)

    def _validate_image_tensor(
        self,
        tensor: torch.Tensor,
        *,
        name: str,
        expected_streams: int,
        batch_size: int,
    ) -> None:
        if tensor.ndim != 5:
            raise ValueError(
                f"{name} must have shape [batch, streams, 3, height, width], got {tuple(tensor.shape)}"
            )
        if tensor.shape[0] != batch_size or tensor.shape[1] != expected_streams:
            raise ValueError(
                f"{name} must contain batch={batch_size} and streams={expected_streams}, "
                f"got {tuple(tensor.shape[:2])}"
            )
        if tensor.shape[2] != 3 or tensor.shape[3] <= 0 or tensor.shape[4] <= 0:
            raise ValueError(f"{name} must contain non-empty RGB images")

    def _posterior(
        self,
        state: torch.Tensor,
        actions: torch.Tensor | None,
        action_is_pad: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        batch_size = state.shape[0]
        if actions is None:
            if action_is_pad is not None:
                raise ValueError("action_is_pad must be None when actions are omitted")
            latent = state.new_zeros(batch_size, self.latent_dim)
            return self.latent_to_hidden(latent), None, None
        if action_is_pad is None:
            raise ValueError("action_is_pad is required when actions are provided")
        expected_actions = (batch_size, self.chunk_size, self.action_dim)
        expected_padding = (batch_size, self.chunk_size)
        if tuple(actions.shape) != expected_actions:
            raise ValueError(f"actions must have shape {expected_actions}, got {tuple(actions.shape)}")
        if tuple(action_is_pad.shape) != expected_padding or action_is_pad.dtype != torch.bool:
            raise ValueError(
                f"action_is_pad must be bool with shape {expected_padding}, "
                f"got dtype={action_is_pad.dtype}, shape={tuple(action_is_pad.shape)}"
            )

        cls = self.posterior_cls.expand(batch_size, -1, -1)
        state_token = self.posterior_state_input(state).unsqueeze(1)
        action_tokens = self.posterior_action_input(actions)
        tokens = torch.cat([cls, state_token, action_tokens], dim=1)
        tokens = tokens + self.posterior_positions
        prefix_padding = torch.zeros(batch_size, 2, dtype=torch.bool, device=state.device)
        padding = torch.cat([prefix_padding, action_is_pad], dim=1)
        encoded = self.action_encoder(tokens, src_key_padding_mask=padding)
        mean, log_variance = self.latent_distribution(encoded[:, 0]).chunk(2, dim=-1)
        if self.training:
            latent = mean + torch.exp(0.5 * log_variance) * torch.randn_like(mean)
        else:
            latent = mean
        return self.latent_to_hidden(latent), mean, log_variance

    def _encode_stream_batch(
        self,
        images: torch.Tensor,
        encoder: nn.Module,
        projection: nn.Module,
    ) -> list[torch.Tensor]:
        batch_size, streams, channels, height, width = images.shape
        features = encoder(images.reshape(batch_size * streams, channels, height, width))
        projected = projection(features)
        _, projected_channels, projected_height, projected_width = projected.shape
        projected = projected.reshape(
            batch_size,
            streams,
            projected_channels,
            projected_height,
            projected_width,
        )
        return [projected[:, stream_index] for stream_index in range(streams)]

    def _observation_tokens(
        self,
        visual: torch.Tensor,
        tactile: torch.Tensor | None,
        *,
        batch_size: int,
    ) -> torch.Tensor:
        self._validate_image_tensor(
            visual,
            name="visual",
            expected_streams=self.visual_count,
            batch_size=batch_size,
        )
        if self.variant == "B0":
            if tactile is not None:
                raise ValueError("B0 is vision-only and rejects tactile input")
        else:
            if tactile is None:
                raise ValueError("B1 requires both tactile image streams")
            self._validate_image_tensor(
                tactile,
                name="tactile",
                expected_streams=self.tactile_count,
                batch_size=batch_size,
            )

        feature_maps = self._encode_stream_batch(
            visual,
            self.visual_encoder,
            self.visual_projection,
        )
        if self.variant == "B1":
            assert tactile is not None
            assert self.tactile_encoder is not None
            assert self.tactile_projection is not None
            feature_maps.extend(
                self._encode_stream_batch(
                    tactile,
                    self.tactile_encoder,
                    self.tactile_projection,
                )
            )

        target_height = feature_maps[0].shape[-2]
        aligned: list[torch.Tensor] = []
        for stream_index, feature_map in enumerate(feature_maps):
            if feature_map.shape[-2] != target_height:
                feature_map = F.interpolate(
                    feature_map,
                    size=(target_height, feature_map.shape[-1]),
                    mode="bilinear",
                    align_corners=False,
                )
            aligned.append(feature_map + self.stream_embeddings[:, stream_index])
        fused = torch.cat(aligned, dim=-1)
        _, channels, height, width = fused.shape
        tokens = fused.flatten(2).transpose(1, 2)
        return tokens + _sine_position_2d(
            height,
            width,
            channels,
            device=fused.device,
            dtype=fused.dtype,
        )

    def forward(
        self,
        visual: torch.Tensor,
        tactile: torch.Tensor | None,
        state: torch.Tensor,
        actions: torch.Tensor | None = None,
        action_is_pad: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if state.ndim != 2 or state.shape[1] != self.state_dim:
            raise ValueError(
                f"state must have shape [batch, {self.state_dim}], got {tuple(state.shape)}"
            )
        latent, mean, log_variance = self._posterior(state, actions, action_is_pad)
        observation = self._observation_tokens(
            visual,
            tactile,
            batch_size=state.shape[0],
        )
        state_token = self.state_to_hidden(state).unsqueeze(1) + self.state_position
        latent_token = latent.unsqueeze(1) + self.latent_position
        memory = self.observation_encoder(
            torch.cat([latent_token, state_token, observation], dim=1)
        )
        queries = self.action_queries.expand(state.shape[0], -1, -1)
        decoded = self.action_decoder(queries, memory)
        return self.action_head(decoded), mean, log_variance


def policy_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    action_is_pad: torch.Tensor,
    mean: torch.Tensor | None,
    log_variance: torch.Tensor | None,
    *,
    kl_weight: float,
    loss_kind: str,
) -> dict[str, torch.Tensor]:
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError(
            "prediction and target must have the same [batch, chunk, action_dim] shape"
        )
    if action_is_pad.dtype != torch.bool or tuple(action_is_pad.shape) != tuple(target.shape[:2]):
        raise ValueError("action_is_pad must be bool with shape [batch, chunk]")
    if (mean is None) != (log_variance is None):
        raise ValueError("mean and log_variance must either both be tensors or both be None")

    if loss_kind == "l1":
        element_loss = torch.abs(prediction - target)
    elif loss_kind == "l2":
        element_loss = torch.square(prediction - target)
    elif loss_kind == "smooth_l1":
        element_loss = F.smooth_l1_loss(prediction, target, reduction="none")
    else:
        raise ValueError(f"unsupported policy loss {loss_kind!r}")

    valid = (~action_is_pad).unsqueeze(-1).expand_as(element_loss)
    valid_elements = valid.sum()
    if not bool(valid_elements):
        raise ValueError("policy loss received a batch with no valid action targets")
    reconstruction = element_loss.masked_select(valid).mean()
    l1_metric = torch.abs(prediction - target).masked_select(valid).mean()
    if mean is None:
        kl = reconstruction.new_zeros(())
    else:
        assert log_variance is not None
        if mean.shape != log_variance.shape or mean.ndim != 2:
            raise ValueError("mean and log_variance must have equal [batch, latent_dim] shapes")
        kl = (-0.5 * (1 + log_variance - mean.square() - log_variance.exp()).sum(dim=-1)).mean()
    return {
        "loss": reconstruction + float(kl_weight) * kl,
        "l1": l1_metric,
        "kl": kl,
    }


def build_policy(config: dict[str, Any], variant: str) -> TacOACT:
    return TacOACT(config, variant)


def optimizer_parameter_groups(
    model: TacOACT,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    visual_ids = {
        id(parameter) for parameter in model.visual_encoder.parameters() if parameter.requires_grad
    }
    tactile_ids = (
        {
            id(parameter)
            for parameter in model.tactile_encoder.parameters()
            if parameter.requires_grad
        }
        if model.tactile_encoder is not None
        else set()
    )
    if visual_ids & tactile_ids:
        raise RuntimeError("visual and tactile backbones unexpectedly share parameters")
    policy_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in visual_ids | tactile_ids
    ]
    visual_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) in visual_ids
    ]
    tactile_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) in tactile_ids
    ]
    groups: list[dict[str, Any]] = [
        {
            "name": "policy",
            "params": policy_parameters,
            "lr": float(config["training"]["learning_rate"]),
        },
        {
            "name": "visual_backbone",
            "params": visual_parameters,
            "lr": float(config["training"]["backbone_learning_rate"]),
        },
    ]
    if tactile_parameters:
        groups.append(
            {
                "name": "tactile_backbone",
                "params": tactile_parameters,
                "lr": float(config["training"]["tactile_backbone_learning_rate"]),
            }
        )
    assigned = [parameter for group in groups for parameter in group["params"]]
    expected = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if len(assigned) != len(expected) or len({id(parameter) for parameter in assigned}) != len(expected):
        raise RuntimeError("optimizer groups do not form an exact partition of trainable parameters")
    return groups
