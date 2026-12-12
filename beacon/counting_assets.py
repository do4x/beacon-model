"""Pinned upstream source and published weights for ZIP Nano."""

import hashlib
import os
import tarfile
import tempfile
import zipfile
from collections.abc import Iterable
from pathlib import Path
from urllib.request import urlopen

ZIP_REVISION = "bb52b33151ed9a5a31d46ef47513b2ceeaf6de29"
SOURCE_URL = f"https://codeload.github.com/Yiming-M/ZIP/tar.gz/{ZIP_REVISION}"
SOURCE_SHA256 = "b2641da248ed4e3607b7949c7a54c106d531b980443bedc04b7f5a03b83476bf"
WEIGHTS_URL = "https://github.com/Yiming-M/ZIP/releases/download/weights_nwpu/ebc_n.zip"
WEIGHTS_SHA256 = "765fba0d2980d4625d16713d6d1f5fdf451900ef2e61fef4464dafe8df977dbe"
CHECKPOINT_SHA256 = "30474977b7979394469802b0b5e57476391252c86a1e5fd3248aa255d28d817e"


def _verified(path: Path, checksum: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as asset:
        return hashlib.file_digest(asset, "sha256").hexdigest() == checksum


def _write_verified(chunks: Iterable[bytes], path: Path, max_bytes: int, checksum: str) -> None:
    digest = hashlib.sha256()
    size = 0
    output = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temporary_path = Path(output.name)
    try:
        with output:
            for chunk in chunks:
                size += len(chunk)
                if size > max_bytes:
                    raise ValueError(f"{path.name} exceeds its {max_bytes:,}-byte limit")
                output.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != checksum:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _download(path: Path, url: str, max_bytes: int, checksum: str) -> None:
    if _verified(path, checksum):
        return
    with urlopen(url, timeout=30) as response:
        _write_verified(iter(lambda: response.read(1024 * 1024), b""), path, max_bytes, checksum)


def prepare_counter_assets(cache_dir: Path) -> tuple[Path, Path]:
    """Return verified source and checkpoint paths, downloading missing assets."""
    model_dir = cache_dir / "zip"
    model_dir.mkdir(parents=True, exist_ok=True)
    source = model_dir / "source.tar.gz"
    checkpoint = model_dir / "best_mae.pth"
    _download(source, SOURCE_URL, 2_000_000, SOURCE_SHA256)
    if not _verified(checkpoint, CHECKPOINT_SHA256):
        release = model_dir / "ebc_n.zip"
        _download(release, WEIGHTS_URL, 40_000_000, WEIGHTS_SHA256)
        with zipfile.ZipFile(release) as archive, archive.open("best_mae.pth") as weights:
            _write_verified(
                iter(lambda: weights.read(1024 * 1024), b""),
                checkpoint,
                14_000_000,
                CHECKPOINT_SHA256,
            )
    return source, checkpoint


def extract_ebc(source: Path, package_dir: Path) -> None:
    """Extract the pinned EBC model files and disable redundant backbone download."""
    for package in ("ebc", "utils"):
        (package_dir / package).mkdir()
    model_prefix = f"ZIP-{ZIP_REVISION}/models/"
    with tarfile.open(source, "r:gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.startswith(model_prefix):
                continue
            module = member.name[len(model_prefix):].split("/")
            if len(module) != 2 or module[0] not in {"ebc", "utils"}:
                continue
            if Path(module[1]).suffix != ".py":
                continue
            original = archive.extractfile(member)
            if original is None:
                raise ValueError(f"Missing source content in {member.name}")
            with original:
                (package_dir / module[0] / module[1]).write_bytes(original.read())

    backbone = package_dir / "ebc" / "timm_models.py"
    original = backbone.read_text(encoding="utf-8")
    imagenet_weights = "create_model(model_name, pretrained=True, features_only=True"
    if original.count(imagenet_weights) != 1:
        raise ValueError("Pinned ZIP backbone initializer did not match")
    # The checkpoint already contains all encoder tensors, loaded with strict=True.
    backbone.write_text(
        original.replace(imagenet_weights, "create_model(model_name, pretrained=False, features_only=True", 1),
        encoding="utf-8",
    )
