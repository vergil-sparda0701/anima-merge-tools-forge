from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

try:
    from lora_tools import detect_lora_group
    from merge_engine import (
        MergeError,
        _normalize_key_to_model_diffusion,
        _normalize_key_to_net,
    )
    from architecture import (
        infer_block_count_from_checkpoint_keys,
        infer_block_count_from_lora_keys,
        map_block_index,
        remap_lora_key,
    )
except ImportError:
    from .lora_tools import detect_lora_group
    from .merge_engine import (
        MergeError,
        _normalize_key_to_model_diffusion,
        _normalize_key_to_net,
    )
    from .architecture import (
        infer_block_count_from_checkpoint_keys,
        infer_block_count_from_lora_keys,
        map_block_index,
        remap_lora_key,
    )


ProgressCallback = Callable[[str, int, int], None]


@dataclass(slots=True)
class LoraMergeInput:
    path: Path
    strengths: dict[int, float]


@dataclass(slots=True)
class LoraMergeOptions:
    loras: list[LoraMergeInput]
    output_path: Path


@dataclass(slots=True)
class CheckpointLoraOptions:
    checkpoint_path: Path
    lora_path: Path
    output_path: Path
    block_strengths: dict[int, float]
    output_key_format: str = "net"
    keep_dtype: bool = True


@dataclass(slots=True)
class NpLoraOptions:
    content: LoraMergeInput
    style: LoraMergeInput
    output_path: Path
    mu: float = 0.5


def _remap_lora_tensors(
    tensors: dict,
    source_count: int,
    target_count: int,
) -> dict:
    """
    Convert LoRA tensor keys from the source Anima architecture into
    the target Anima architecture.

    28 -> 40:
        block 2 becomes block 3

    40 -> 28:
        inserted 40-block layers have no 28-block equivalent and are
        omitted.

    Non-block LoRA keys are preserved unchanged.
    """
    remapped = {}

    for source_key, tensor in tensors.items():
        target_key = remap_lora_key(
            source_key,
            source_count,
            target_count,
        )

        if target_key is None:
            continue

        if target_key in remapped:
            raise MergeError(
                "LoRA key collision during 28/40 remapping: "
                f"{source_key} -> {target_key}"
            )

        remapped[target_key] = tensor

    return remapped


def _lora_strength_for_key(
    key: str,
    strengths: dict[int, float],
    source_count: int | None = None,
    target_count: int | None = None,
) -> float:
    """
    Resolve a block strength while preserving the user's strength map
    in the source LoRA's architecture.

    Example:

        source = 28
        target = 40
        target block = 3

    corresponds to:

        source block = 2

    so a 28-block strength[2] is used, not strength[3].
    """
    group, index = detect_lora_group(key)

    if group != "net_blocks" or index is None:
        return 1.0

    source_index = index

    if (
        source_count is not None
        and target_count is not None
        and source_count != target_count
    ):
        source_index = _target_block_to_source_block(
            index,
            source_count,
            target_count,
        )

        if source_index is None:
            return 0.0

    return strengths.get(
        source_index,
        0.0,
    )


def _target_block_to_source_block(
    target_index: int,
    source_count: int,
    target_count: int,
) -> int | None:
    """
    Convert a target-architecture block index back into the source
    architecture so the source LoRA's block-strength map remains valid.
    """
    if source_count == target_count:
        return target_index

    return map_block_index(
        target_index,
        target_count,
        source_count,
    )


def merge_loras(
    options: LoraMergeOptions,
    progress: ProgressCallback | None = None,
) -> None:
    if progress is None:
        progress = lambda _message, _done, _total: None

    if len(options.loras) < 2:
        raise MergeError(
            "Select at least two LoRAs."
        )

    for index, item in enumerate(
        options.loras,
        start=1,
    ):
        _validate_safetensors(
            item.path,
            f"LoRA {index}",
        )

    _validate_output(
        options.output_path
    )

    loaded_loras = []
    metadata = {}

    for index, item in enumerate(
        options.loras,
        start=1,
    ):
        tensors, loaded_metadata = _load_safetensors(
            item.path,
            progress,
            f"Loading LoRA {index}",
        )

        if index == 1:
            metadata = loaded_metadata

        source_count = infer_block_count_from_lora_keys(
            tensors.keys()
        )

        loaded_loras.append(
            (
                item,
                tensors,
                source_count,
            )
        )

    # The first LoRA defines the architecture of the output LoRA.
    target_count = loaded_loras[0][2]

    mapped_loras = []

    for item, tensors, source_count in loaded_loras:
        mapped_tensors = _remap_lora_tensors(
            tensors,
            source_count,
            target_count,
        )

        mapped_loras.append(
            (
                item,
                mapped_tensors,
                source_count,
            )
        )

    result = {}

    metadata = dict(metadata)

    metadata["anima_lora_merge"] = ";".join(
        f"lora{index}={item.path.name}"
        for index, item in enumerate(
            options.loras,
            start=1,
        )
    )

    lora_modules = [
        (
            item,
            _collect_lora_modules(tensors),
            source_count,
        )
        for item, tensors, source_count in mapped_loras
    ]

    module_keys = sorted(
        set().union(
            *(
                set(modules)
                for _item, modules, _source_count
                in lora_modules
            )
        )
    )

    processed_keys = set()

    total = len(module_keys) + 1

    for done, module_key in enumerate(
        module_keys,
        start=1,
    ):
        merged = _merge_lora_module_full(
            module_key,
            lora_modules,
            target_count,
        )

        if merged:
            for part, tensor in merged.items():
                key = _join_lora_key(
                    module_key,
                    part,
                )

                result[key] = tensor
                processed_keys.add(key)

        if done % 10 == 0:
            progress(
                "Merging LoRA modules",
                done,
                total,
            )

    all_keys = sorted(
        set().union(
            *(
                set(tensors)
                for _item, tensors, _source_count
                in mapped_loras
            )
        )
    )

    for done, key in enumerate(
        all_keys,
        start=1,
    ):
        if key in processed_keys:
            continue

        merged = _merge_lora_key(
            key,
            [
                (item, tensors, source_count)
                for item, tensors, source_count
                in mapped_loras
            ],
            target_count,
        )

        if merged is not None:
            result[key] = merged

        if done % 25 == 0:
            progress(
                "Merging LoRAs",
                done,
                total,
            )

    progress(
        "Saving LoRA",
        total - 1,
        total,
    )

    _save_safetensors(
        options.output_path,
        result,
        metadata,
    )

    progress(
        "Done",
        total,
        total,
    )


def merge_loras_np(
    options: NpLoraOptions,
    progress: ProgressCallback | None = None,
) -> None:
    """
    Fuse one content LoRA and one style LoRA using NP-LoRA soft
    projection.

    Both LoRAs are first converted into the content LoRA's architecture.
    """

    if progress is None:
        progress = lambda _message, _done, _total: None

    if options.mu < 0.0:
        raise MergeError(
            "NP-LoRA projection mu must be non-negative."
        )

    _validate_safetensors(
        options.content.path,
        "NP-LoRA content",
    )

    _validate_safetensors(
        options.style.path,
        "NP-LoRA style",
    )

    _validate_output(
        options.output_path
    )

    content_tensors, content_metadata = _load_safetensors(
        options.content.path,
        progress,
        "Loading NP content LoRA",
    )

    style_tensors, _style_metadata = _load_safetensors(
        options.style.path,
        progress,
        "Loading NP style LoRA",
    )

    content_count = infer_block_count_from_lora_keys(
        content_tensors.keys()
    )

    style_count = infer_block_count_from_lora_keys(
        style_tensors.keys()
    )

    # Content LoRA defines the NP-LoRA output architecture.
    target_count = content_count

    content_tensors = _remap_lora_tensors(
        content_tensors,
        content_count,
        target_count,
    )

    style_tensors = _remap_lora_tensors(
        style_tensors,
        style_count,
        target_count,
    )

    content_modules = _collect_lora_modules(
        content_tensors
    )

    style_modules = _collect_lora_modules(
        style_tensors
    )

    module_keys = sorted(
        set(content_modules)
        | set(style_modules)
    )

    result = {}

    processed_keys = set()

    total = len(module_keys) + 1

    for done, module_key in enumerate(
        module_keys,
        start=1,
    ):
        merged = _merge_lora_module_np(
            module_key,
            content_modules.get(module_key),
            style_modules.get(module_key),
            options.content.strengths,
            options.style.strengths,
            options.mu,
            content_count,
            style_count,
            target_count,
        )

        if merged:
            for part, tensor in merged.items():
                key = _join_lora_key(
                    module_key,
                    part,
                )

                result[key] = tensor
                processed_keys.add(key)

        if done % 10 == 0:
            progress(
                "NP-LoRA projection",
                done,
                total,
            )

    loaded_loras = [
        (
            options.content,
            content_tensors,
            content_count,
        ),
        (
            options.style,
            style_tensors,
            style_count,
        ),
    ]

    all_keys = sorted(
        set(content_tensors)
        | set(style_tensors)
    )

    for key in all_keys:
        if key in processed_keys:
            continue

        merged = _merge_lora_key(
            key,
            loaded_loras,
            target_count,
        )

        if merged is not None:
            result[key] = merged

    metadata = dict(
        content_metadata
    )

    metadata["anima_lora_np_merge"] = (
        f"content={options.content.path.name};"
        f"style={options.style.path.name};"
        f"mu={options.mu:.6g}"
    )

    progress(
        "Saving NP-LoRA",
        total - 1,
        total,
    )

    _save_safetensors(
        options.output_path,
        result,
        metadata,
    )

    progress(
        "Done",
        total,
        total,
    )


def _merge_lora_key(
    key: str,
    loaded_loras,
    target_count: int,
):
    merged = None
    expected_shape = None

    for item, tensors, source_count in loaded_loras:
        tensor = tensors.get(key)

        if tensor is None:
            continue

        strength = _lora_strength_for_key(
            key,
            item.strengths,
            source_count,
            target_count,
        )

        if expected_shape is None:
            expected_shape = getattr(
                tensor,
                "shape",
                None,
            )
        elif (
            getattr(
                tensor,
                "shape",
                None,
            )
            != expected_shape
        ):
            continue

        weighted = (
            tensor
            if strength == 1.0
            else tensor * strength
        )

        merged = (
            weighted.to("cpu")
            if merged is None
            else merged + weighted.to("cpu")
        )

    return merged


def _merge_lora_module_full(
    module_key: str,
    lora_modules,
    target_count: int,
):
    import torch

    down_parts = []
    up_parts = []

    first_dtype = None

    out_features = None
    in_features = None

    total_rank = 0

    for item, modules, source_count in lora_modules:
        module = modules.get(
            module_key
        )

        if (
            not module
            or "lora_down" not in module
            or "lora_up" not in module
        ):
            continue

        strength = _lora_strength_for_key(
            module_key,
            item.strengths,
            source_count,
            target_count,
        )

        if strength <= 0.0:
            continue

        down = module["lora_down"]
        up = module["lora_up"]

        if (
            len(down.shape) != 2
            or len(up.shape) != 2
        ):
            continue

        rank = int(
            down.shape[0]
        )

        if (
            rank <= 0
            or int(up.shape[1]) != rank
        ):
            continue

        if out_features is None:
            out_features = int(
                up.shape[0]
            )

            in_features = int(
                down.shape[1]
            )

            first_dtype = up.dtype

        elif (
            int(up.shape[0])
            != out_features
            or int(down.shape[1])
            != in_features
        ):
            continue

        alpha_tensor = module.get(
            "alpha"
        )

        alpha = (
            float(alpha_tensor.item())
            if alpha_tensor is not None
            and hasattr(
                alpha_tensor,
                "item",
            )
            else float(rank)
        )

        scale = (
            float(strength)
            * alpha
            / float(rank)
        )

        down_parts.append(
            down.to("cpu")
        )

        up_parts.append(
            up.to("cpu")
            * scale
        )

        total_rank += rank

    if (
        not down_parts
        or not up_parts
        or total_rank <= 0
    ):
        return None

    down_out = torch.cat(
        down_parts,
        dim=0,
    )

    up_out = torch.cat(
        up_parts,
        dim=1,
    )

    if first_dtype is not None:
        down_out = down_out.to(
            first_dtype
        )

        up_out = up_out.to(
            first_dtype
        )

    alpha_out = torch.tensor(
        float(total_rank),
        dtype=torch.float32,
    )

    return {
        "lora_down": down_out,
        "lora_up": up_out,
        "alpha": alpha_out,
    }


def _merge_lora_module_np(
    module_key: str,
    content_module: dict[str, object] | None,
    style_module: dict[str, object] | None,
    content_strengths: dict[int, float],
    style_strengths: dict[int, float],
    mu: float,
    content_count: int,
    style_count: int,
    target_count: int,
):
    """
    Apply NP-LoRA Eq. 19 using QR(A_style.T), equivalent to style-update SVD.

    Content and style strengths remain expressed in their respective
    source architectures even after their tensor keys have been mapped
    into the target architecture.
    """
    import torch

    if (
        not content_module
        and not style_module
    ):
        return None

    content_strength = _lora_strength_for_key(
        module_key,
        content_strengths,
        content_count,
        target_count,
    )

    style_strength = _lora_strength_for_key(
        module_key,
        style_strengths,
        style_count,
        target_count,
    )

    if (
        not content_module
        or content_strength <= 0.0
    ):
        return _single_lora_module(
            style_module,
            style_strength,
        )

    if (
        not style_module
        or style_strength <= 0.0
    ):
        return _single_lora_module(
            content_module,
            content_strength,
        )

    if (
        "lora_down" not in content_module
        or "lora_up" not in content_module
    ):
        return _single_lora_module(
            style_module,
            style_strength,
        )

    if (
        "lora_down" not in style_module
        or "lora_up" not in style_module
    ):
        return _single_lora_module(
            content_module,
            content_strength,
        )

    content_down = content_module[
        "lora_down"
    ]

    content_up = content_module[
        "lora_up"
    ]

    style_down = style_module[
        "lora_down"
    ]

    style_up = style_module[
        "lora_up"
    ]

    if any(
        len(tensor.shape) != 2
        for tensor in (
            content_down,
            content_up,
            style_down,
            style_up,
        )
    ):
        return _single_lora_module(
            style_module,
            style_strength,
        )

    if (
        content_down.shape[0]
        != content_up.shape[1]
        or style_down.shape[0]
        != style_up.shape[1]
    ):
        return _single_lora_module(
            style_module,
            style_strength,
        )

    if (
        content_down.shape[1]
        != style_down.shape[1]
        or content_up.shape[0]
        != style_up.shape[0]
    ):
        return _single_lora_module(
            style_module,
            style_strength,
        )

    # QR(A_style.T) spans the same right-singular subspace as
    # B_style @ A_style.
    style_basis, _ = torch.linalg.qr(
        style_down.to(
            torch.float32
        ).transpose(
            0,
            1,
        ),
        mode="reduced",
    )

    attenuation = (
        float(mu)
        / (
            1.0
            + float(mu)
        )
    )

    content_down_float = (
        content_down.to(
            torch.float32
        )
    )

    content_down_projected = (
        content_down_float
        - attenuation
        * (
            (
                content_down_float
                @ style_basis
            )
            @ style_basis.transpose(
                0,
                1,
            )
        )
    )

    content_scale = _lora_module_scale(
        content_module,
        content_strength,
    )

    style_scale = _lora_module_scale(
        style_module,
        style_strength,
    )

    total_rank = int(
        content_down.shape[0]
        + style_down.shape[0]
    )

    output_dtype = style_up.dtype

    return {
        "lora_down": torch.cat(
            (
                style_down.to(
                    torch.float32
                ),
                content_down_projected,
            ),
            dim=0,
        ).to(
            output_dtype
        ),
        "lora_up": torch.cat(
            (
                style_up.to(
                    torch.float32
                )
                * style_scale,
                content_up.to(
                    torch.float32
                )
                * content_scale,
            ),
            dim=1,
        ).to(
            output_dtype
        ),
        "alpha": torch.tensor(
            float(total_rank),
            dtype=torch.float32,
        ),
    }


def _single_lora_module(
    module: dict[str, object] | None,
    strength: float,
):
    import torch

    if (
        not module
        or strength <= 0.0
        or "lora_down" not in module
        or "lora_up" not in module
    ):
        return None

    down = module[
        "lora_down"
    ]

    up = module[
        "lora_up"
    ]

    if (
        len(down.shape) != 2
        or len(up.shape) != 2
        or down.shape[0]
        != up.shape[1]
    ):
        return None

    rank = int(
        down.shape[0]
    )

    return {
        "lora_down": down,
        "lora_up": (
            up
            * _lora_module_scale(
                module,
                strength,
            )
        ),
        "alpha": torch.tensor(
            float(rank),
            dtype=torch.float32,
        ),
    }


def _lora_module_scale(
    module: dict[str, object],
    strength: float,
) -> float:
    down = module[
        "lora_down"
    ]

    rank = int(
        down.shape[0]
    )

    alpha_tensor = module.get(
        "alpha"
    )

    alpha = (
        float(alpha_tensor.item())
        if alpha_tensor is not None
        and hasattr(
            alpha_tensor,
            "item",
        )
        else float(rank)
    )

    return (
        float(strength)
        * alpha
        / float(rank)
    )


def apply_lora_to_checkpoint(
    options: CheckpointLoraOptions,
    progress: ProgressCallback | None = None,
) -> None:
    if progress is None:
        progress = lambda _message, _done, _total: None

    _validate_safetensors(
        options.checkpoint_path,
        "Checkpoint",
    )

    _validate_safetensors(
        options.lora_path,
        "LoRA",
    )

    _validate_output(
        options.output_path
    )

    checkpoint, metadata = _load_safetensors(
        options.checkpoint_path,
        progress,
        "Loading checkpoint",
        normalize_keys_to_net=True,
    )

    lora_tensors, _lora_metadata = _load_safetensors(
        options.lora_path,
        progress,
        "Loading LoRA",
    )

    checkpoint_count = infer_block_count_from_checkpoint_keys(
        checkpoint.keys()
    )

    lora_count = infer_block_count_from_lora_keys(
        lora_tensors.keys()
    )

    # Remap the LoRA into the checkpoint architecture before
    # looking up target tensors.
    lora_tensors = _remap_lora_tensors(
        lora_tensors,
        lora_count,
        checkpoint_count,
    )

    modules = _collect_lora_modules(
        lora_tensors
    )

    metadata = dict(
        metadata
    )

    metadata["anima_lora_apply"] = (
        f"lora={options.lora_path.name};"
        f"output_key_format={options.output_key_format};"
        f"checkpoint_blocks={checkpoint_count};"
        f"lora_blocks={lora_count}"
    )

    total = len(modules) + 1

    for done, (
        module_key,
        module,
    ) in enumerate(
        modules.items(),
        start=1,
    ):
        group, index = detect_lora_group(
            module_key
        )

        if (
            group != "net_blocks"
            or index is None
        ):
            continue

        strength = _lora_strength_for_key(
            module_key,
            options.block_strengths,
            lora_count,
            checkpoint_count,
        )

        if strength <= 0.0:
            continue

        target_key = (
            _lora_module_to_checkpoint_key(
                module_key
            )
        )

        if (
            not target_key
            or target_key not in checkpoint
        ):
            continue

        if (
            "lora_down" not in module
            or "lora_up" not in module
        ):
            continue

        delta = _lora_delta(
            module,
            checkpoint[target_key],
            strength,
        )

        if delta is None:
            continue

        original_dtype = (
            checkpoint[
                target_key
            ].dtype
        )

        merged = (
            checkpoint[target_key].to(
                delta.dtype
            )
            + delta
        )

        checkpoint[target_key] = (
            merged.to(
                original_dtype
            )
            if options.keep_dtype
            else merged
        )

        if done % 10 == 0:
            progress(
                f"Applying LoRA: "
                f"{options.lora_path.name}",
                done,
                total,
            )

    output_tensors = _normalize_output_keys(
        checkpoint,
        options.output_key_format,
    )

    progress(
        "Saving checkpoint",
        total - 1,
        total,
    )

    _save_safetensors(
        options.output_path,
        output_tensors,
        metadata,
    )

    progress(
        "Done",
        total,
        total,
    )


def _collect_lora_modules(
    tensors: dict,
) -> dict[str, dict[str, object]]:
    modules: dict[
        str,
        dict[str, object],
    ] = {}

    for key, tensor in tensors.items():
        module_key, part = _split_lora_key(
            key
        )

        if (
            not module_key
            or not part
        ):
            continue

        modules.setdefault(
            module_key,
            {},
        )[part] = tensor

    return modules


def _split_lora_key(
    key: str,
) -> tuple[str | None, str | None]:
    suffixes = {
        ".lora_down.weight": "lora_down",
        ".lora_up.weight": "lora_up",
        ".alpha": "alpha",
    }

    for suffix, part in suffixes.items():
        if key.endswith(suffix):
            return (
                key[
                    :-len(suffix)
                ],
                part,
            )

    return None, None


def _join_lora_key(
    module_key: str,
    part: str,
) -> str:
    suffixes = {
        "lora_down": ".lora_down.weight",
        "lora_up": ".lora_up.weight",
        "alpha": ".alpha",
    }

    return (
        module_key
        + suffixes[part]
    )


def _lora_module_to_checkpoint_key(
    module_key: str,
) -> str | None:
    if not module_key.startswith(
        "lora_unet_"
    ):
        return None

    raw = module_key[
        len("lora_unet_") :
    ]

    parts = raw.split("_")

    if (
        len(parts) < 3
        or parts[0] != "blocks"
    ):
        return None

    block = parts[1]

    rest = "_".join(
        parts[2:]
    )

    replacements = {
        "cross_attn_k_proj":
            "cross_attn.k_proj",
        "cross_attn_q_proj":
            "cross_attn.q_proj",
        "cross_attn_v_proj":
            "cross_attn.v_proj",
        "cross_attn_output_proj":
            "cross_attn.output_proj",
        "self_attn_k_proj":
            "self_attn.k_proj",
        "self_attn_q_proj":
            "self_attn.q_proj",
        "self_attn_v_proj":
            "self_attn.v_proj",
        "self_attn_output_proj":
            "self_attn.output_proj",
        "mlp_layer1":
            "mlp.layer1",
        "mlp_layer2":
            "mlp.layer2",
    }

    if rest not in replacements:
        return None

    return (
        f"net.blocks.{block}."
        f"{replacements[rest]}.weight"
    )


def _lora_delta(
    module: dict[str, object],
    target_tensor,
    strength: float,
):
    import torch

    down = module[
        "lora_down"
    ].to(
        torch.float32
    )

    up = module[
        "lora_up"
    ].to(
        torch.float32
    )

    if (
        len(down.shape) != 2
        or len(up.shape) != 2
        or len(target_tensor.shape) != 2
    ):
        return None

    if (
        up.shape[1]
        != down.shape[0]
    ):
        return None

    delta = up @ down

    if (
        tuple(delta.shape)
        != tuple(
            target_tensor.shape
        )
    ):
        return None

    rank = down.shape[0]

    alpha_tensor = module.get(
        "alpha"
    )

    alpha = (
        float(
            alpha_tensor.item()
        )
        if alpha_tensor is not None
        and hasattr(
            alpha_tensor,
            "item",
        )
        else float(rank)
    )

    return delta * (
        float(strength)
        * alpha
        / float(rank)
    )


def _load_safetensors(
    path: Path,
    progress: ProgressCallback,
    label: str,
    normalize_keys_to_net: bool = False,
) -> tuple[dict, dict[str, str]]:
    from safetensors import safe_open

    tensors = {}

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
            out_key = (
                _normalize_key_to_net(key)
                if normalize_keys_to_net
                else key
            )

            if out_key in tensors:
                raise MergeError(
                    "Key collision after normalization: "
                    f"{key} -> {out_key}"
                )

            tensors[out_key] = (
                opened.get_tensor(key)
            )

            if index % 100 == 0:
                progress(
                    f"{label}: {path.name}",
                    index,
                    len(keys),
                )

    return (
        tensors,
        metadata,
    )


def _save_safetensors(
    path: Path,
    tensors: dict,
    metadata: dict[str, str],
) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_file(
        tensors,
        str(path),
        metadata=metadata,
    )


def _normalize_output_keys(
    tensors: dict,
    output_key_format: str,
) -> dict:
    if output_key_format == "net":
        return tensors

    if output_key_format != "model.diffusion_model":
        raise MergeError(
            "Unsupported output key format: "
            f"{output_key_format}"
        )

    result = {}

    for key, value in tensors.items():
        out_key = (
            _normalize_key_to_model_diffusion(
                key
            )
        )

        if out_key in result:
            raise MergeError(
                "Key collision after output normalization: "
                f"{key} -> {out_key}"
            )

        result[out_key] = value

    return result


def _validate_safetensors(
    path: Path,
    label: str,
) -> None:
    if path.suffix.lower() != ".safetensors":
        raise MergeError(
            f"{label} must be .safetensors: {path}"
        )

    if not path.exists():
        raise MergeError(
            f"{label} does not exist: {path}"
        )


def _validate_output(
    path: Path,
) -> None:
    if path.suffix.lower() != ".safetensors":
        raise MergeError(
            f"Output must be .safetensors: {path}"
        )