"""Persist per-dataset selection identity before any output can be reused."""
from __future__ import annotations

import json
from pathlib import Path

from .config import Config, ConfigError, DatasetConfig
from .wds import atomic_json

SELECTION_MARKER = ".selection.json"


def webp_sampling_signature(ds: DatasetConfig) -> dict | None:
    if ds.webp_sampling is None:
        return None
    return {
        "algorithm": "webp-encoding-sha256-v1",
        "lossy_keep_fraction": ds.webp_sampling.lossy_keep_fraction,
        "seed": ds.webp_sampling.seed,
    }


def selection_signature(ds: DatasetConfig, identity: dict | None) -> dict | None:
    sampling = webp_sampling_signature(ds)
    if identity is None and sampling is None:
        return None
    return {
        "whitelist": identity,
        "repo_id": ds.repo_id,
        **({"bucket": ds.bucket} if ds.bucket else {}),
        "revision": ds.revision,
        "format": ds.format,
        "local_source": str(Path(ds.path).absolute()) if ds.path else "",
        "image_dir": ds.image_dir,
        "index_glob": ds.whitelist.index_glob if ds.whitelist else "",
        "archive_template": ds.whitelist.archive_template if ds.whitelist else "",
        "allow_patterns": list(ds.allow_patterns),
        **({"id_modulus": ds.whitelist.id_modulus}
           if ds.whitelist and ds.whitelist.id_modulus else {}),
        **({"webp_sampling": sampling} if sampling is not None else {}),
        **({"files": [vars(entry) for entry in ds.files],
            "file_list": vars(ds.file_list) if ds.file_list else None}
           if sampling is not None and (ds.files or ds.file_list) else {}),
    }


def validate_dataset_selection(
    ds: DatasetConfig, target: Path, identity: dict | None,
) -> None:
    expected = selection_signature(ds, identity)
    marker = target / SELECTION_MARKER
    if marker.exists():
        try:
            actual = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(f"dataset {ds.name!r}: unreadable selection marker {marker}") from exc
        if actual != expected:
            raise ConfigError(
                f"dataset {ds.name!r}: whitelist/sampling/source selection changed; "
                "use a fresh dataset output and work directory"
            )
    elif expected is not None and target.exists() and any(target.iterdir()):
        policy = "sampling" if ds.webp_sampling is not None else "whitelist"
        raise ConfigError(
            f"dataset {ds.name!r}: existing output has no {policy} provenance; "
            "use a fresh dataset output and work directory"
        )


def validate_selection_targets(cfg: Config, identities: dict[str, dict]) -> None:
    for ds in cfg.datasets:
        validate_dataset_selection(ds, cfg.runtime.data_dir / ds.name, identities.get(ds.name))


def prepare_dataset_selection(
    ds: DatasetConfig, target: Path, identity: dict | None,
) -> None:
    validate_dataset_selection(ds, target, identity)
    signature = selection_signature(ds, identity)
    if signature is not None and not (target / SELECTION_MARKER).exists():
        target.mkdir(parents=True, exist_ok=True)
        atomic_json(target / SELECTION_MARKER, signature)
