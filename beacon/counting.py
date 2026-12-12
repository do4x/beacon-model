"""Run the official ZIP Nano checkpoint on BGR video frames."""

import importlib
import sys
import tempfile
from pathlib import Path
from threading import Lock
from types import ModuleType

import cv2
import numpy as np
import torch

from .counting_assets import extract_ebc, prepare_counter_assets

_PACKAGE = "_beacon_zip_nano"
_IMPORT_LOCK = Lock()
_INPUT_STRIDE = 32
_RGB_MEAN = (0.48145466, 0.4578275, 0.40821073)
_RGB_STD = (0.26862954, 0.26130258, 0.27577711)


def _ebc_model_class(source: Path) -> type[torch.nn.Module]:
    # Load EBC in its own namespace. Upstream's top-level model package imports
    # training and CLIP dependencies that this MobileNet variant never uses.
    module_name = f"{_PACKAGE}.ebc"
    with _IMPORT_LOCK:
        if module_name in sys.modules:
            return sys.modules[module_name].EBC
        with tempfile.TemporaryDirectory(dir=source.parent) as runtime:
            extract_ebc(source, Path(runtime))
            package = ModuleType(_PACKAGE)
            package.__path__ = [runtime]
            sys.modules[_PACKAGE] = package
            try:
                return importlib.import_module(module_name).EBC
            except Exception:
                for name in tuple(sys.modules):
                    if name == _PACKAGE or name.startswith(f"{_PACKAGE}."):
                        del sys.modules[name]
                raise


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    requested = torch.device(device)
    if requested.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"Requested device {device} is unavailable")
    if requested.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError(f"Requested device {device} is unavailable")
    if requested.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported device {device}; use auto, cpu, cuda, or mps")
    return requested


class ZipCounter:
    name = "zip_nano_nwpu"

    def __init__(self, model: torch.nn.Module, device: torch.device) -> None:
        self.device = str(device)
        self._model = model.to(device).eval()
        self._mean = torch.tensor(_RGB_MEAN, dtype=torch.float32, device=device).view(3, 1, 1)
        self._std = torch.tensor(_RGB_STD, dtype=torch.float32, device=device).view(3, 1, 1)

    @torch.inference_mode()
    def predict(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return original-frame x, y and expected people mass for each ZIP block."""
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8:
            raise ValueError("ZIP requires a uint8 BGR frame with three channels")
        height, width = frame_bgr.shape[:2]
        if height == 0 or width == 0:
            raise ValueError("ZIP requires a nonempty frame")

        aligned_height = max(_INPUT_STRIDE, round(height / _INPUT_STRIDE) * _INPUT_STRIDE)
        aligned_width = max(_INPUT_STRIDE, round(width / _INPUT_STRIDE) * _INPUT_STRIDE)
        image = frame_bgr
        if (height, width) != (aligned_height, aligned_width):
            image = cv2.resize(image, (aligned_width, aligned_height), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(device=self.device, dtype=torch.float32) / 255.0
        normalized = (tensor - self._mean) / self._std
        mass = self._model(normalized.unsqueeze(0))[0, 0].cpu().numpy()
        if not np.isfinite(mass).all() or (mass < 0).any():
            raise RuntimeError("ZIP produced invalid count mass")

        # Transform block centers back to the camera frame without resampling
        # their masses. Summing the returned masses gives the original count.
        rows, columns = mass.shape
        x = np.clip((np.arange(columns) + 0.5) * (width / columns) - 0.5, 0, width - 1)
        y = np.clip((np.arange(rows) + 0.5) * (height / rows) - 0.5, 0, height - 1)
        grid_x, grid_y = np.meshgrid(x, y)
        return np.column_stack((grid_x.ravel(), grid_y.ravel(), mass.ravel()))


def load_counter(cache_dir: Path, device: str = "auto") -> ZipCounter:
    """Load the pinned pretrained ZIP counter, selecting a local accelerator when available."""
    selected_device = _resolve_device(device)
    source, checkpoint_path = prepare_counter_assets(cache_dir)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = _ebc_model_class(source)(**checkpoint["config"])
    model.load_state_dict(checkpoint["weights"], strict=True)
    return ZipCounter(model, selected_device)
