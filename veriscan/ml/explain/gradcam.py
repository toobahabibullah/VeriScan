"""Grad-CAM for timm CNNs.

Grad-CAM (Selvaraju et al., 2017) weights the last convolutional feature maps
by the gradient of the predicted class score. The result is a coarse spatial map
of "where the model looked" — it explains the model, not the image's true
authenticity, and it is not pixel-accurate segmentation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class GradCAMError(RuntimeError):
    """Raised when a suitable feature layer cannot be used."""


@dataclass(frozen=True)
class GradCAMResult:
    heatmap: np.ndarray  # float32 (H, W) in [0, 1], same size as model input
    probabilities: np.ndarray  # float32 (num_classes,)
    class_index: int
    logits: np.ndarray


def resolve_target_layer(
    model: nn.Module, requested: str | None = None
) -> tuple[nn.Module, str]:
    """Pick the last spatial feature stage for common timm CNN families.

    Returns ``(module, qualified_name)``. Set ``explain.target_layer`` in YAML to
    override; the name must be a module path from ``model.named_modules()``.
    """
    if requested:
        try:
            module = model.get_submodule(requested)
        except AttributeError as exc:
            raise GradCAMError(
                f"explain.target_layer={requested!r} is not a module of "
                f"{type(model).__name__}"
            ) from exc
        return module, requested

    # EfficientNet/MobileNet-style timm models expose the final 1x1 conv.
    if hasattr(model, "conv_head"):
        return model.get_submodule("conv_head"), "conv_head"

    # ConvNeXt keeps its stages in a ModuleList.
    if hasattr(model, "stages") and len(getattr(model, "stages")) > 0:  # type: ignore[arg-type]
        name = f"stages.{len(model.stages) - 1}"  # type: ignore[attr-defined]
        return model.get_submodule(name), name

    # ResNet/ResNeSt/SE-ResNet.
    if hasattr(model, "layer4") and len(getattr(model, "layer4")) > 0:  # type: ignore[arg-type]
        name = f"layer4.{len(model.layer4) - 1}"  # type: ignore[attr-defined]
        return model.get_submodule(name), name

    # VGG/DenseNet/Inception-style ``features`` stack.
    if hasattr(model, "features") and len(getattr(model, "features")) > 0:  # type: ignore[arg-type]
        name = f"features.{len(model.features) - 1}"  # type: ignore[attr-defined]
        return model.get_submodule(name), name

    if hasattr(model, "blocks"):
        raise GradCAMError(
            f"{type(model).__name__} looks like a transformer: its block outputs are "
            "token sequences, not 4-D feature maps. Use a CNN backbone or set "
            "explain.target_layer to a 4-D feature module explicitly."
        )

    # Last-resort heuristic, documented because it can pick a shallow layer.
    last_conv: str | None = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            last_conv = name
    if last_conv:
        return model.get_submodule(last_conv), last_conv

    raise GradCAMError(
        f"No convolutional layer found in {type(model).__name__}; "
        "set explain.target_layer explicitly."
    )


class GradCAM:
    """Reusable Grad-CAM generator with a forward hook on ``target_layer``.

    Instances are not thread-safe (the hook stores state per forward pass).
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module, layer_name: str = "") -> None:
        self.model = model
        self.layer_name = layer_name
        self._activations: torch.Tensor | None = None
        self._hook = target_layer.register_forward_hook(self._capture)

    def _capture(self, _module: nn.Module, _inputs: Any, output: Any) -> None:
        if isinstance(output, (tuple, list)):
            output = output[0]
        if isinstance(output, torch.Tensor):
            self._activations = output

    def close(self) -> None:
        self._hook.remove()
        self._activations = None

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @torch.enable_grad()
    def __call__(
        self, image: torch.Tensor, class_index: int | None = None
    ) -> GradCAMResult:
        """Compute a heatmap for one preprocessed image ``(1, C, H, W)``."""
        if image.dim() != 4 or image.size(0) != 1:
            raise GradCAMError(f"Expected a (1, C, H, W) tensor, got {tuple(image.shape)}")

        self._activations = None
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image)

        probabilities = logits.detach().float().softmax(dim=1)[0]
        if class_index is None:
            class_index = int(probabilities.argmax().item())

        activations = self._activations
        if activations is None:
            raise GradCAMError(
                f"Target layer {self.layer_name!r} was not called during forward pass"
            )
        if activations.dim() != 4:
            raise GradCAMError(
                f"Target layer {self.layer_name!r} produced shape "
                f"{tuple(activations.shape)}; Grad-CAM needs (B, C, H, W)."
            )
        if not activations.requires_grad:
            raise GradCAMError(
                "Activations do not require gradients; run Grad-CAM on a model with "
                "trainable parameters (or an input with requires_grad=True)."
            )

        score = logits[0, class_index]
        gradients = torch.autograd.grad(score, activations)[0]
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activations).sum(dim=1))[0]

        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        heatmap = cv2.resize(
            cam.detach().cpu().numpy().astype(np.float32),
            (image.shape[-1], image.shape[-2]),
            interpolation=cv2.INTER_LINEAR,
        )
        return GradCAMResult(
            heatmap=np.clip(heatmap, 0.0, 1.0).astype(np.float32),
            probabilities=probabilities.cpu().numpy(),
            class_index=int(class_index),
            logits=logits.detach().float().cpu().numpy()[0],
        )
