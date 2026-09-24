from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable
import re

try:
    from architecture import (
        infer_block_count_from_checkpoint_keys,
        remap_checkpoint_key,
    )
except ImportError:
    from .architecture import (
        infer_block_count_from_checkpoint_keys,
        remap_checkpoint_key,
    )


ProgressCallback = Callable[[str, int, int], None]


@dataclass(slots=True)
class MergeStage:
    path: Path
    net_block_alphas: dict[int, float]
    llm_adapter_block_alphas: dict[int, float]
    unlayered_alpha: float = 0.5


@dataclass(slots=True)
class MergeOptions:
    base_path: Path
    output_path: Path
    stages: list[MergeStage]
    keep_dtype: bool = True
    include_new_keys: bool = False
    skip_ema: bool = True
    output_key_format: str = "net"
    metadata_title: str = "AnimaCPBlockMergeGUI"


@dataclass(slots=True)
class WeightedCheckpointInput:
    path: Path
    weight: float


@dataclass(slots=True)
class WeightedMergeOptions:
    inputs: list[WeightedCheckpointInput]
    output_path: Path
    keep_dtype: bool = True
    skip_ema: bool = True
    output_key_format: str = "net"


@dataclass(slots=True)
class KeyConversionOptions:
    input_path: Path
    output_path: Path
    output_key_format: str = "net"


class MergeError(RuntimeError):
    pass


def convert_checkpoint_keys(
    options: KeyConversionOptions,
    progress: ProgressCallback | None = None,
) -> None:
    """Save a checkpoint with only its diffusion-model key prefix converted."""
    if progress is None:
        progress = lambda _message, _done, _total: None
    if not options.input_path.exists():
        raise MergeError(f"Checkpoint does not exist: {options.input_path}")
    checkpoint = _load_checkpoint(
        options.input_path,
        progress,
        "Loading checkpoint",
    )
    progress("Converting checkpoint keys", 0, 1)
    output_tensors = _normalize_tensors_for_output(
        checkpoint.tensors,
        options.output_key_format,
    )
    _save_checkpoint(
        options.output_path,
        output_tensors,
        checkpoint.metadata,
    )
    progress("Done", 1, 1)


def _remap_checkpoint_tensors(
    tensors: dict,
    source_count: int,
    target_count: int,
) -> dict:
    """
    Remap checkpoint tensor keys from the source Anima architecture
    into the target Anima architecture.

    The target architecture is normally the architecture of the base
    checkpoint.

    28 -> 40:
        net.blocks.2 -> net.blocks.3

    28 -> 40:
        net.blocks.27 -> net.blocks.39

    40 -> 28:
        net.blocks.2 -> omitted

    Non-block keys are preserved unchanged.
    """
    remapped = {}

    for source_key, tensor in tensors.items():
        target_key = remap_checkpoint_key(
            source_key,
            source_count,
            target_count,
        )

        if target_key is None:
            continue

        if target_key in remapped:
            raise MergeError(
                "Checkpoint key collision during 28/40 remapping: "
                f"{source_key} -> {target_key}"
            )

        remapped[target_key] = tensor

    return remapped


def merge_checkpoints_weighted(
    options: WeightedMergeOptions,
    progress: ProgressCallback | None = None,
) -> None:
    if progress is None:
        progress = lambda _message, _done, _total: None

    active_inputs = [
        item
        for item in options.inputs
        if item.weight > 0.0 or item == options.inputs[0]
    ]

    if len(active_inputs) < 2:
        raise MergeError("At least two checkpoints are required.")

    for item in active_inputs:
        if not item.path.exists():
            raise MergeError(
                f"Checkpoint does not exist: {item.path}"
            )

    loaded = []
    metadata = {}

    for index, item in enumerate(active_inputs, start=1):
        checkpoint = _load_checkpoint(
            item.path,
            progress,
            f"Loading CP{index}",
        )

        if index == 1:
            metadata = dict(checkpoint.metadata)

        loaded.append((item, checkpoint))

    metadata["anima_cp_merge_gui"] = _weighted_metadata_summary(
        active_inputs,
        options.output_key_format,
    )

    # The first checkpoint defines the output architecture.
    base = loaded[0][1]

    base_block_count = infer_block_count_from_checkpoint_keys(
        base.keys()
    )

    # Convert every input into the coordinate system of CP1.
    mapped_loaded = []

    for item, checkpoint in loaded:
        source_block_count = infer_block_count_from_checkpoint_keys(
            checkpoint.keys()
        )

        mapped_tensors = _remap_checkpoint_tensors(
            checkpoint.tensors,
            source_block_count,
            base_block_count,
        )

        mapped_loaded.append(
            (
                item,
                checkpoint,
                mapped_tensors,
            )
        )

    result = dict(base.tensors)

    total = len(base.tensors) + 1
    done = 0

    for key, base_tensor in base.tensors.items():
        done += 1

        if options.skip_ema and _is_ema_key(key):
            continue

        if not _is_unet_key(key):
            continue

        merged = _weighted_tensor_for_key(
            key,
            mapped_loaded,
            options.keep_dtype,
        )

        if merged is not None:
            result[key] = merged

        if done % 25 == 0:
            progress(
                "Weighted checkpoint merge",
                done,
                total,
            )

    progress(
        "Saving",
        total - 1,
        total,
    )

    output_tensors = _normalize_tensors_for_output(
        result,
        options.output_key_format,
    )

    _save_checkpoint(
        options.output_path,
        output_tensors,
        metadata,
    )

    progress(
        "Done",
        total,
        total,
    )


def merge_checkpoints(
    options: MergeOptions,
    progress: ProgressCallback | None = None,
) -> None:
    if not options.base_path.exists():
        raise MergeError(
            f"Base checkpoint does not exist: {options.base_path}"
        )

    if not options.stages:
        raise MergeError(
            "At least one merge stage is required."
        )

    for stage in options.stages:
        if not stage.path.exists():
            raise MergeError(
                f"Merge checkpoint does not exist: {stage.path}"
            )

    if progress is None:
        progress = lambda _message, _done, _total: None

    base = _load_checkpoint(
        options.base_path,
        progress,
        "Loading base",
    )

    # The base checkpoint defines the output architecture.
    base_block_count = infer_block_count_from_checkpoint_keys(
        base.keys()
    )

    result = dict(base.tensors)
    metadata = dict(base.metadata)

    metadata["anima_cp_merge_gui"] = _metadata_summary(
        options
    )

    total_steps = (
        sum(
            _key_count(stage.path)
            for stage in options.stages
        )
        + 1
    )

    done = 0

    for stage_index, stage in enumerate(
        options.stages,
        start=1,
    ):
        source = _load_checkpoint(
            stage.path,
            progress,
            f"Loading stage {stage_index}",
        )

        source_block_count = infer_block_count_from_checkpoint_keys(
            source.keys()
        )

        # Convert the source checkpoint into the base checkpoint's
        # architecture before doing any key lookup or block-strength
        # lookup.
        mapped_source = _remap_checkpoint_tensors(
            source.tensors,
            source_block_count,
            base_block_count,
        )

        for key in list(mapped_source.keys()):
            done += 1

            if options.skip_ema and _is_ema_key(key):
                continue

            if not _is_unet_key(key):
                continue

            # The key has already been remapped to the BASE architecture.
            # Therefore the block alpha belongs to the target block.
            alpha = _stage_alpha_for_key(
                stage,
                key,
            )

            if alpha <= 0.0:
                continue

            source_tensor = mapped_source[key]

            if key not in result:
                if options.include_new_keys:
                    result[key] = source_tensor
                continue

            base_tensor = result[key]

            if (
                getattr(base_tensor, "shape", None)
                != getattr(source_tensor, "shape", None)
            ):
                continue

            result[key] = _blend_tensor(
                base_tensor,
                source_tensor,
                alpha,
                options.keep_dtype,
            )

            if done % 25 == 0:
                progress(
                    f"Stage {stage_index}: "
                    f"{Path(stage.path).name}",
                    done,
                    total_steps,
                )

    progress(
        "Saving",
        total_steps - 1,
        total_steps,
    )

    output_tensors = _normalize_tensors_for_output(
        result,
        options.output_key_format,
    )

    _save_checkpoint(
        options.output_path,
        output_tensors,
        metadata,
    )

    progress(
        "Done",
        total_steps,
        total_steps,
    )


class _Checkpoint:
    def __init__(
        self,
        path: Path,
        tensors: dict,
        metadata: dict[str, str] | None = None,
    ) -> None:
        self.path = path
        self.tensors = tensors
        self.metadata = metadata or {}

    def keys(self) -> Iterable[str]:
        return self.tensors.keys()


def _load_checkpoint(
    path: Path,
    progress: ProgressCallback,
    label: str,
) -> _Checkpoint:
    suffix = path.suffix.lower()

    progress(
        f"{label}: {path.name}",
        0,
        1,
    )

    if suffix != ".safetensors":
        raise MergeError(
            f"Only .safetensors checkpoints are supported: {path}"
        )

    try:
        from safetensors.torch import safe_open
    except ImportError as exc:
        raise MergeError(
            "safetensors is not installed. "
            "Run: pip install -r requirements.txt"
        ) from exc

    tensors = {}
    metadata: dict[str, str] = {}

    with safe_open(
        str(path),
        framework="pt",
        device="cpu",
    ) as opened:
        metadata = opened.metadata() or {}
        keys = list(opened.keys())

        for index, key in enumerate(
            keys,
            start=1,
        ):
            normalized_key = _normalize_key_to_net(key)

            if normalized_key in tensors:
                raise MergeError(
                    f"Key collision after normalization: "
                    f"{key} -> {normalized_key}"
                )

            tensors[normalized_key] = opened.get_tensor(key)

            if index % 100 == 0:
                progress(
                    f"{label}: {path.name}",
                    index,
                    len(keys),
                )

    return _Checkpoint(
        path,
        tensors,
        metadata,
    )


def _save_checkpoint(
    path: Path,
    tensors: dict,
    metadata: dict[str, str],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    suffix = path.suffix.lower()

    if suffix != ".safetensors":
        raise MergeError(
            f"Output path must end with .safetensors: {path}"
        )

    try:
        from safetensors.torch import save_file
    except ImportError as exc:
        raise MergeError(
            "safetensors is not installed. "
            "Run: pip install -r requirements.txt"
        ) from exc

    save_file(
        tensors,
        str(path),
        metadata=metadata,
    )


def _blend_tensor(
    base_tensor,
    source_tensor,
    alpha: float,
    keep_dtype: bool,
):
    alpha = max(
        0.0,
        min(
            1.0,
            float(alpha),
        ),
    )

    if not getattr(
        base_tensor,
        "is_floating_point",
        lambda: False,
    )():
        return (
            source_tensor
            if alpha >= 1.0
            else base_tensor
        )

    import torch

    original_dtype = base_tensor.dtype

    merged = torch.lerp(
        base_tensor.to(torch.float32),
        source_tensor.to(torch.float32),
        alpha,
    )

    if keep_dtype:
        return merged.to(original_dtype)

    return merged


def _weighted_tensor_for_key(
    key: str,
    loaded,
    keep_dtype: bool,
):
    import torch

    # loaded entries are:
    # (WeightedCheckpointInput, _Checkpoint, mapped_tensors)
    base_tensor = loaded[0][2].get(key)

    if (
        base_tensor is None
        or not getattr(
            base_tensor,
            "is_floating_point",
            lambda: False,
        )()
    ):
        return base_tensor

    merged = None
    used_weight = 0.0

    for item, _checkpoint, mapped_tensors in loaded:
        tensor = mapped_tensors.get(key)

        if (
            tensor is None
            or getattr(tensor, "shape", None)
            != getattr(base_tensor, "shape", None)
        ):
            continue

        weight = max(
            0.0,
            float(item.weight),
        )

        if weight <= 0.0:
            continue

        weighted = (
            tensor.to(torch.float32)
            * weight
        )

        merged = (
            weighted
            if merged is None
            else merged + weighted
        )

        used_weight += weight

    if (
        merged is None
        or used_weight <= 0.0
    ):
        return base_tensor

    if abs(used_weight - 1.0) > 1e-6:
        merged = merged / used_weight

    return (
        merged.to(base_tensor.dtype)
        if keep_dtype
        else merged
    )


def _is_unet_key(
    key: str,
) -> bool:
    lowered = key.lower()

    if any(
        token in lowered
        for token in (
            "cond_stage_model",
            "text_model",
            "clip_l",
            "clip_g",
            "conditioner",
        )
    ):
        return False

    if any(
        token in lowered
        for token in (
            "first_stage_model",
            "vae.",
            "decoder.",
            "encoder.",
        )
    ):
        return False

    return (
        lowered.startswith(
            "model.diffusion_model."
        )
        or lowered.startswith(
            "diffusion_model."
        )
        or ".diffusion_model." in lowered
        or lowered.startswith("net.")
    )


def _normalize_key_to_net(
    key: str,
) -> str:
    if key.startswith(
        "model.diffusion_model."
    ):
        return (
            "net."
            + key[
                len("model.diffusion_model.") :
            ]
        )

    if key.startswith(
        "diffusion_model."
    ):
        return (
            "net."
            + key[
                len("diffusion_model.") :
            ]
        )

    return key


def _normalize_tensors_for_output(
    tensors: dict,
    output_key_format: str,
) -> dict:
    if output_key_format == "net":
        return tensors

    if output_key_format != "model.diffusion_model":
        raise MergeError(
            f"Unsupported output key format: {output_key_format}"
        )

    normalized = {}

    for key, value in tensors.items():
        normalized_key = _normalize_key_to_model_diffusion(
            key
        )

        if normalized_key in normalized:
            raise MergeError(
                "Key collision after output normalization: "
                f"{key} -> {normalized_key}"
            )

        normalized[normalized_key] = value

    return normalized


def _normalize_key_to_model_diffusion(
    key: str,
) -> str:
    if key.startswith("net."):
        return (
            "model.diffusion_model."
            + key[
                len("net.") :
            ]
        )

    if key.startswith("diffusion_model."):
        return "model." + key

    return key


def _stage_alpha_for_key(
    stage: MergeStage,
    key: str,
) -> float:
    block = _dit_block_index(key)

    if block is None:
        return stage.unlayered_alpha

    block_kind, block_index = block

    if block_kind == "net_blocks":
        return stage.net_block_alphas.get(
            block_index,
            0.0,
        )

    if block_kind == "llm_adapter_blocks":
        return stage.llm_adapter_block_alphas.get(
            block_index,
            0.0,
        )

    return 0.0


def _dit_block_index(
    key: str,
) -> tuple[str, int] | None:
    lowered = key.lower()

    match = re.search(
        r"^net\.blocks\.(\d+)(?:\.|$)",
        lowered,
    )

    if match:
        return (
            "net_blocks",
            int(match.group(1)),
        )

    match = re.search(
        r"^model\.diffusion_model\.blocks\.(\d+)(?:\.|$)",
        lowered,
    )

    if match:
        return (
            "net_blocks",
            int(match.group(1)),
        )

    match = re.search(
        r"^net\.llm_adapter\.blocks\.(\d+)(?:\.|$)",
        lowered,
    )

    if match:
        return (
            "llm_adapter_blocks",
            int(match.group(1)),
        )

    match = re.search(
        r"^model\.diffusion_model\.llm_adapter\.blocks\.(\d+)(?:\.|$)",
        lowered,
    )

    if match:
        return (
            "llm_adapter_blocks",
            int(match.group(1)),
        )

    match = re.search(
        r"(?:^|\.)double_blocks\.(\d+)(?:\.|$)",
        lowered,
    )

    if match:
        return (
            "net_blocks",
            int(match.group(1)),
        )

    match = re.search(
        r"(?:^|\.)single_blocks\.(\d+)(?:\.|$)",
        lowered,
    )

    if match:
        return (
            "llm_adapter_blocks",
            int(match.group(1)),
        )

    return None


def _is_ema_key(
    key: str,
) -> bool:
    lowered = key.lower()

    return (
        lowered.startswith("model_ema.")
        or ".model_ema." in lowered
        or lowered.startswith("ema.")
    )


def _key_count(
    path: Path,
) -> int:
    try:
        from safetensors.torch import safe_open
    except ImportError:
        return 500

    with safe_open(
        str(path),
        framework="pt",
        device="cpu",
    ) as opened:
        return len(
            list(opened.keys())
        )


def _metadata_summary(
    options: MergeOptions,
) -> str:
    parts = [
        f"base={options.base_path.name}"
    ]

    parts.append(
        f"output_key_format={options.output_key_format}"
    )

    for index, stage in enumerate(
        options.stages,
        start=1,
    ):
        parts.append(
            f"{index}:{stage.path.name},"
            f"net_blocks={_alpha_map_text(stage.net_block_alphas)},"
            f"llm_adapter_blocks={_alpha_map_text(stage.llm_adapter_block_alphas)},"
            f"unlayered={stage.unlayered_alpha:.4f}"
        )

    return " | ".join(parts)


def _weighted_metadata_summary(
    inputs: list[WeightedCheckpointInput],
    output_key_format: str,
) -> str:
    parts = [
        f"output_key_format={output_key_format}"
    ]

    for index, item in enumerate(
        inputs,
        start=1,
    ):
        parts.append(
            f"cp{index}={item.path.name},"
            f"weight={item.weight:.4f}"
        )

    return " | ".join(parts)


def _alpha_map_text(
    values: dict[int, float],
) -> str:
    return ",".join(
        f"{index}:{alpha:.3f}"
        for index, alpha in sorted(
            values.items()
        )
    )