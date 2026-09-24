from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

try:
    from architecture import infer_block_count_from_lora_keys
except ImportError:
    from .architecture import infer_block_count_from_lora_keys



MAIN_BLOCK_PATTERNS = [
    re.compile(r"^lora_unet[._]blocks[._](\d+)(?:[._]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[._])net[._]blocks[._](\d+)(?:[._]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[._])model[._]diffusion_model[._]blocks[._](\d+)(?:[._]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[._])diffusion_model[._]blocks[._](\d+)(?:[._]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[._])blocks[._](\d+)(?:[._]|$)", re.IGNORECASE),
]

LORA_SIDE_PATTERNS = [
    ("down", re.compile(r"(?:^|[._])lora_down(?:[._]|$)", re.IGNORECASE)),
    ("up", re.compile(r"(?:^|[._])lora_up(?:[._]|$)", re.IGNORECASE)),
    ("alpha", re.compile(r"(?:^|[._])alpha(?:[._]|$)", re.IGNORECASE)),
    ("hada_w1_a", re.compile(r"(?:^|[._])hada_w1_a(?:[._]|$)", re.IGNORECASE)),
    ("hada_w1_b", re.compile(r"(?:^|[._])hada_w1_b(?:[._]|$)", re.IGNORECASE)),
    ("hada_w2_a", re.compile(r"(?:^|[._])hada_w2_a(?:[._]|$)", re.IGNORECASE)),
    ("hada_w2_b", re.compile(r"(?:^|[._])hada_w2_b(?:[._]|$)", re.IGNORECASE)),
    ("other", re.compile(r".*")),
]

LORA_LAYER_TYPES = ("self_attn", "cross_attn", "mlp")


def detect_lora_group(key: str) -> tuple[str, int | None]:
    normalized = key.replace("-", "_")
    if not _is_unet_lora_key(normalized):
        return "other", None
    for pattern in MAIN_BLOCK_PATTERNS:
        match = pattern.search(normalized)
        if match:
            return "net_blocks", int(match.group(1))
    return "other", None


def detect_lora_layer(key: str) -> str:
    normalized = key.replace("-", "_").lower()
    for layer in LORA_LAYER_TYPES:
        if layer in normalized:
            return layer
    return "other"


def inspect_lora(path: Path, max_examples: int = 8, with_shapes: bool = True) -> dict:
    from safetensors import safe_open

    _validate_lora_path(path)
    groups: dict[str, dict] = {}
    top_prefixes: Counter[str] = Counter()
    lora_sides: Counter[str] = Counter()
    total = 0

    with safe_open(str(path), framework="pt", device="cpu") as opened:
        metadata = opened.metadata() or {}
        for key in opened.keys():
            total += 1
            top_prefixes[_top_prefix(key)] += 1
            side = _detect_lora_side(key)
            lora_sides[side] += 1
            group, index = detect_lora_group(key)
            label = _group_label(group, index)
            item = groups.setdefault(
                label,
                {
                    "group": group,
                    "index": index,
                    "key_count": 0,
                    "lora_sides": Counter(),
                    "modules": Counter(),
                    "shapes": Counter(),
                    "dtypes": Counter(),
                    "examples": [],
                },
            )
            item["key_count"] += 1
            item["lora_sides"][side] += 1
            item["modules"][_module_guess(key)] += 1
            if with_shapes:
                tensor = opened.get_tensor(key)
                item["shapes"][_shape_text(list(tensor.shape))] += 1
                item["dtypes"][str(tensor.dtype).replace("torch.", "")] += 1
            if len(item["examples"]) < max_examples:
                item["examples"].append(key)

    serial_groups = {}
    for label, item in sorted(groups.items(), key=lambda pair: _sort_key(pair[1])):
        serial_groups[label] = {
            "group": item["group"],
            "index": item["index"],
            "key_count": item["key_count"],
            "lora_sides": dict(item["lora_sides"].most_common()),
            "top_modules": dict(item["modules"].most_common(20)),
            "top_shapes": dict(item["shapes"].most_common(10)),
            "dtypes": dict(item["dtypes"].most_common()),
            "examples": item["examples"],
        }

    return {
        "lora": str(path),
        "total_keys": total,
        "metadata_keys": sorted(metadata.keys()),
        "metadata_summary": summarize_lora_metadata(metadata),
        "metadata": dict(sorted(metadata.items())),
        "top_prefixes": dict(top_prefixes.most_common(30)),
        "lora_sides": dict(lora_sides.most_common()),
        "groups": serial_groups,
    }


def format_lora_report(report: dict, metadata_value_max: int | None = 900) -> str:
    lines = [
        f"LoRA: {report['lora']}",
        f"Total keys: {report['total_keys']}",
        "",
        "Metadata Summary:",
    ]
    lines.extend(_format_metadata_summary(report.get("metadata_summary", {}), indent="  "))
    lines.extend(["", f"Metadata keys: {len(report.get('metadata_keys', []))}"])
    for key in report.get("metadata_keys", []):
        lines.append(f"  - {key}")
    if report.get("metadata"):
        lines.extend(["", "Metadata values:"])
        for key, value in report["metadata"].items():
            lines.append(f"  {key}: {_short_value(value, metadata_value_max)}")
    lines.extend([
        "",
        "Top prefixes:",
    ])
    for prefix, count in report["top_prefixes"].items():
        lines.append(f"  {prefix}: {count}")

    lines.extend(["", "LoRA tensor kinds:"])
    for side, count in report["lora_sides"].items():
        lines.append(f"  {side}: {count}")

    lines.extend(["", "Groups:"])
    for label, item in report["groups"].items():
        lines.append(f"  {label}: keys={item['key_count']}")
        if item["lora_sides"]:
            lines.append("    kinds: " + ", ".join(f"{k}:{v}" for k, v in item["lora_sides"].items()))
        if item["top_modules"]:
            lines.append("    modules: " + ", ".join(f"{k}:{v}" for k, v in list(item["top_modules"].items())[:8]))
        if item["top_shapes"]:
            lines.append("    shapes: " + ", ".join(f"{k}:{v}" for k, v in list(item["top_shapes"].items())[:6]))
        if item["examples"]:
            lines.append("    examples:")
            for key in item["examples"]:
                lines.append(f"      - {key}")

    return "\n".join(lines)


def read_lora_metadata(path: Path) -> dict[str, str]:
    from safetensors import safe_open

    _validate_lora_path(path)
    with safe_open(str(path), framework="pt", device="cpu") as opened:
        return dict(opened.metadata() or {})


def summarize_lora_metadata(metadata: dict) -> dict:
    summary = {
        "title": _metadata_get(metadata, "modelspec.title", "ss_output_name"),
        "architecture": _metadata_get(metadata, "modelspec.architecture"),
        "date": _metadata_get(metadata, "modelspec.date"),
        "resolution": _metadata_get(metadata, "modelspec.resolution"),
        "base_model": _metadata_get(metadata, "ss_sd_model_name", "ss_base_model_version"),
        "vae": _metadata_get(metadata, "ss_vae_name"),
        "network_module": _metadata_get(metadata, "ss_network_module"),
        "network_dim": _metadata_get(metadata, "ss_network_dim"),
        "network_alpha": _metadata_get(metadata, "ss_network_alpha"),
        "network_args": _metadata_get(metadata, "ss_network_args"),
        "epochs": _metadata_get(metadata, "ss_num_epochs", "ss_epoch"),
        "steps": _metadata_get(metadata, "ss_steps", "ss_max_train_steps"),
        "images": _metadata_get(metadata, "ss_num_train_images"),
        "batch_size": _metadata_batch_size(metadata),
        "learning_rate": _metadata_get(metadata, "ss_learning_rate"),
        "scheduler": _metadata_get(metadata, "ss_lr_scheduler"),
        "optimizer": _metadata_get(metadata, "ss_optimizer"),
        "precision": _metadata_get(metadata, "ss_mixed_precision"),
        "seed": _metadata_get(metadata, "ss_seed"),
        "dataset_dirs": _metadata_dataset_dirs(metadata),
        "top_tags": _metadata_top_tags(metadata, limit=20),
        "metadata_key_count": len(metadata),
    }
    return {key: value for key, value in summary.items() if value not in (None, "", [], {})}


def filter_lora_blocks(
    input_path: Path,
    output_path: Path,
    drop_blocks: set[int],
    drop_layers: set[str] | None = None,
) -> dict:
    from safetensors import safe_open
    from safetensors.torch import save_file

    _validate_lora_path(input_path)
    if output_path.suffix.lower() != ".safetensors":
        raise ValueError(f"Output must be .safetensors: {output_path}")
    drop_layers = {layer for layer in (drop_layers or set()) if layer in LORA_LAYER_TYPES}
    if not drop_blocks and not drop_layers:
        raise ValueError("Select at least one block or layer to drop.")

    kept = {}
    dropped_count = Counter()
    kept_count = Counter()
    dropped_examples = []

    with safe_open(str(input_path), framework="pt", device="cpu") as opened:
        metadata = dict(opened.metadata() or {})
        for key in opened.keys():
            group, index = detect_lora_group(key)
            layer = detect_lora_layer(key)
            block_matches = group == "net_blocks" and (not drop_blocks or index in drop_blocks)
            layer_matches = not drop_layers or layer in drop_layers
            should_drop = block_matches and layer_matches
            tensor = opened.get_tensor(key)
            if should_drop:
                dropped_count[_group_layer_label(group, index, layer)] += 1
                if len(dropped_examples) < 100:
                    dropped_examples.append(key)
            else:
                kept[key] = tensor
                kept_count[_group_layer_label(group, index, layer)] += 1

    metadata["anima_lora_block_filter"] = (
        f"drop_unet_blocks={_format_blocks(drop_blocks)};"
        f"drop_layers={','.join(sorted(drop_layers))}"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(kept, str(output_path), metadata=metadata)
    return {
        "input": str(input_path),
        "output": str(output_path),
        "kept_tensors": len(kept),
        "dropped_tensors": sum(dropped_count.values()),
        "kept_groups": dict(sorted(kept_count.items())),
        "dropped_groups": dict(sorted(dropped_count.items())),
        "dropped_examples": dropped_examples,
    }


def format_filter_report(report: dict) -> str:
    lines = [
        f"Input: {report['input']}",
        f"Output: {report['output']}",
        f"Kept tensors: {report['kept_tensors']}",
        f"Dropped tensors: {report['dropped_tensors']}",
        "",
        "Dropped groups:",
    ]
    if report["dropped_groups"]:
        for label, count in report["dropped_groups"].items():
            lines.append(f"  {label}: {count}")
    else:
        lines.append("  none")
    lines.append("")
    lines.append("Kept groups:")
    for label, count in report["kept_groups"].items():
        lines.append(f"  {label}: {count}")
    if report["dropped_examples"]:
        lines.extend(["", "Dropped key examples:"])
        for key in report["dropped_examples"][:12]:
            lines.append(f"  - {key}")
    return "\n".join(lines)


def _lora_block_count(path: Path) -> int:
    from safetensors import safe_open

    _validate_lora_path(path)
    with safe_open(str(path), framework="pt", device="cpu") as opened:
        return infer_block_count_from_lora_keys(opened.keys())


def analyze_lora_strengths(path: Path) -> dict:
    """Return a descriptive block/layer tensor-norm report for one UNet LoRA."""
    metadata = read_lora_metadata(path)
    block_count = _lora_block_count(path)
    block_norms = analyze_lora_block_norms(path)
    layer_norms = analyze_lora_layer_norms(path)
    block_layer_norms = analyze_lora_block_layer_norms(path)
    positive_norms = [value for value in block_norms.values() if value > 0.0]
    mean_norm = sum(positive_norms) / len(positive_norms) if positive_norms else 0.0
    relative_strengths = {
        index: (block_norms.get(index, 0.0) / mean_norm * 100.0 if mean_norm > 0.0 else 0.0)
        for index in range(block_count)
    }
    item = {
        "path": str(path),
        "metadata_keys": sorted(metadata.keys()),
        "metadata_summary": summarize_lora_metadata(metadata),
        "metadata": dict(sorted(metadata.items())),
        "block_count": block_count,
        "mean_norm": mean_norm,
        "active_blocks": sum(1 for value in block_norms.values() if value > 0.0),
        "block_norms": block_norms,
        "layer_norms": layer_norms,
        "block_layer_norms": {str(block): layers for block, layers in block_layer_norms.items()},
        "relative_strengths": relative_strengths,
    }
    return {"mode": "single", "loras": [item]}


def format_lora_strength_report(report: dict, metadata_value_max: int | None = 400) -> str:
    lines = [
        "LoRA Tensor Strength Analysis",
        f"Timestamp: {report.get('timestamp', '')}",
        f"Source: {report.get('source', '')}",
        f"Mode: {report.get('mode', 'single')}",
        "",
        "Method: block and layer strength are calculated from LoRA delta tensor norms.",
        "",
    ]
    for lora_index, item in enumerate(report.get("loras", []), start=1):
        path = Path(item.get("path", ""))
        lines.extend(
            [
                f"LoRA {lora_index}: {path.name}",
                f"  Path: {item.get('path', '')}",
                f"  Mean active block norm: {item.get('mean_norm', 0.0):.6g}",
                f"  Block architecture: {item.get('block_count', 28)} blocks",
                "",
                "  Metadata Summary:",
            ]
        )
        lines.extend(
            _format_metadata_summary(
                item.get("metadata_summary", {}),
                indent="    ",
                metadata_value_max=metadata_value_max,
            )
        )
        if item.get("metadata"):
            lines.extend(["", "  Metadata values:"])
            for key, value in item["metadata"].items():
                lines.append(f"    {key}: {_short_value(value, metadata_value_max)}")
        lines.extend(
            [
                "",
                "  Blocks:",
            ]
        )
        block_norms = item.get("block_norms", {})
        layer_norms = item.get("layer_norms", {})
        block_layer_norms = item.get("block_layer_norms", {})
        relative_strengths = item.get("relative_strengths", {})
        top_blocks = _top_items(relative_strengths, limit=5)
        top_layers = _top_items(layer_norms, limit=3)
        if top_blocks:
            lines.append(
                "  Strong blocks: "
                + ", ".join(f"block {int(index):02d} {float(value):.0f}% {_strength_label(float(value))}" for index, value in top_blocks)
            )
        if top_layers:
            total_layer_norm = sum(float(value) for _layer, value in top_layers)
            layer_summary = []
            for layer, norm in top_layers:
                share = float(norm) / total_layer_norm * 100.0 if total_layer_norm > 0.0 else 0.0
                layer_summary.append(f"{layer} {share:.0f}%")
            lines.append("  Strong layers: " + ", ".join(layer_summary))
        lines.extend(["", "  Layer Overview:"])
        max_layer_norm = max((float(layer_norms.get(layer, 0.0)) for layer in LORA_LAYER_TYPES), default=0.0)
        for layer in LORA_LAYER_TYPES:
            norm = float(layer_norms.get(layer, 0.0))
            percent = norm / max_layer_norm * 100.0 if max_layer_norm > 0.0 else 0.0
            lines.append(f"    {layer:<10} {_bar(percent)} {percent:5.1f}% norm={norm:.6g}")
        lines.append("")
        lines.append("  Block Overview:")
        for block_index in range(int(item.get("block_count", 28))):
            norm = float(block_norms.get(block_index, 0.0))
            relative = float(relative_strengths.get(block_index, 0.0))
            lines.append(
                f"    block {block_index:02d} {_bar(min(relative, 250.0) / 2.5)} "
                f"{_strength_label(relative):>10} relative={relative:6.1f}% norm={norm:.6g}"
            )
            layer_values = block_layer_norms.get(str(block_index), {})
            max_block_layer = max((float(layer_values.get(layer, 0.0)) for layer in LORA_LAYER_TYPES), default=0.0)
            lines.append(
                "      "
                + ", ".join(
                    f"{layer}:{_mini_bar(float(layer_values.get(layer, 0.0)), max_block_layer)}"
                    for layer in LORA_LAYER_TYPES
                )
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def _top_items(values: dict, limit: int) -> list[tuple[object, float]]:
    return sorted(
        ((key, float(value)) for key, value in values.items() if float(value) > 0.0),
        key=lambda item: item[1],
        reverse=True,
    )[:limit]


def _format_metadata_summary(
    summary: dict,
    indent: str = "",
    metadata_value_max: int | None = 400,
) -> list[str]:
    if not summary:
        return [f"{indent}none"]
    lines = []
    ordered_keys = [
        "title",
        "architecture",
        "date",
        "resolution",
        "base_model",
        "vae",
        "network_module",
        "network_dim",
        "network_alpha",
        "network_args",
        "epochs",
        "steps",
        "images",
        "batch_size",
        "learning_rate",
        "scheduler",
        "optimizer",
        "precision",
        "seed",
        "dataset_dirs",
        "top_tags",
        "metadata_key_count",
    ]
    for key in ordered_keys:
        if key not in summary:
            continue
        value = summary[key]
        if key == "top_tags" and isinstance(value, list):
            lines.append(f"{indent}{key}: " + ", ".join(f"{tag}:{count}" for tag, count in value))
        elif key == "dataset_dirs" and isinstance(value, dict):
            parts = []
            for name, data in value.items():
                if isinstance(data, dict):
                    details = ", ".join(f"{k}={v}" for k, v in data.items())
                    parts.append(f"{name} ({details})")
                else:
                    parts.append(f"{name} ({data})")
            lines.append(f"{indent}{key}: " + "; ".join(parts))
        else:
            lines.append(f"{indent}{key}: {_short_value(value, metadata_value_max)}")
    return lines or [f"{indent}none"]


def _metadata_get(metadata: dict, *keys: str):
    for key in keys:
        value = metadata.get(key)
        if value not in (None, "", "None"):
            return value
    return None


def _metadata_batch_size(metadata: dict):
    value = _metadata_get(metadata, "ss_train_batch_size", "ss_batch_size")
    if value is not None:
        return value
    datasets = _load_json_metadata(metadata.get("ss_datasets"))
    if isinstance(datasets, list) and datasets:
        first = datasets[0]
        if isinstance(first, dict):
            return first.get("batch_size_per_device") or first.get("batch_size")
    return None


def _metadata_dataset_dirs(metadata: dict) -> dict:
    dirs = _load_json_metadata(metadata.get("ss_dataset_dirs"))
    if isinstance(dirs, dict):
        return dirs
    datasets = _load_json_metadata(metadata.get("ss_datasets"))
    if isinstance(datasets, list):
        result = {}
        for index, dataset in enumerate(datasets, start=1):
            if not isinstance(dataset, dict):
                continue
            result[f"dataset_{index}"] = {
                key: dataset.get(key)
                for key in ("num_train_images", "num_reg_images", "resolution", "enable_bucket")
                if key in dataset
            }
        return result
    return {}


def _metadata_top_tags(metadata: dict, limit: int) -> list[tuple[str, int]]:
    counter: Counter[str] = Counter()
    value = _load_json_metadata(metadata.get("ss_tag_frequency"))
    if value is not None:
        _collect_tag_counts(value, counter)
    else:
        _collect_tag_counts(_load_json_metadata(metadata.get("ss_datasets")), counter)
    return counter.most_common(limit)


def _collect_tag_counts(value, counter: Counter[str]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, int):
                counter[str(key)] += item
            elif isinstance(item, dict):
                _collect_tag_counts(item, counter)
            elif isinstance(item, list):
                for child in item:
                    _collect_tag_counts(child, counter)
    elif isinstance(value, list):
        for item in value:
            _collect_tag_counts(item, counter)


def _load_json_metadata(value):
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return None


def _short_value(value, max_chars: int | None) -> str:
    text = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
    text = text.replace("\r", "\\r").replace("\n", "\\n")
    if max_chars is None:
        return text
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def _strength_label(relative: float) -> str:
    if relative >= 180.0:
        return "VERY HIGH"
    if relative >= 130.0:
        return "HIGH"
    if relative >= 80.0:
        return "MID"
    if relative > 0.0:
        return "LOW"
    return "NONE"


def _bar(percent: float, width: int = 24) -> str:
    value = max(0.0, min(100.0, float(percent)))
    filled = int(round(width * value / 100.0))
    return "[" + "#" * filled + "." * (width - filled) + "]"


def _mini_bar(value: float, max_value: float, width: int = 8) -> str:
    percent = float(value) / float(max_value) * 100.0 if max_value > 0.0 else 0.0
    return _bar(percent, width)


def analyze_lora_block_norms(path: Path) -> dict[int, float]:
    block_layer_norms = analyze_lora_block_layer_norms(path)
    return {block: sum(layers.values()) for block, layers in block_layer_norms.items()}


def analyze_lora_layer_norms(path: Path) -> dict[str, float]:
    block_layer_norms = analyze_lora_block_layer_norms(path)
    layer_norms: dict[str, float] = defaultdict(float)
    for layers in block_layer_norms.values():
        for layer, norm in layers.items():
            layer_norms[layer] += norm
    return dict(layer_norms)


def analyze_lora_block_layer_norms(path: Path) -> dict[int, dict[str, float]]:
    from safetensors import safe_open

    _validate_lora_path(path)
    modules: dict[str, dict] = defaultdict(dict)
    with safe_open(str(path), framework="pt", device="cpu") as opened:
        for key in opened.keys():
            module_key, part = _split_lora_key(key)
            if module_key and part:
                modules[module_key][part] = opened.get_tensor(key)

    block_layer_norms: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for module_key, module in modules.items():
        group, block_index = detect_lora_group(module_key)
        if group != "net_blocks" or block_index is None:
            continue
        layer = detect_lora_layer(module_key)
        if layer not in LORA_LAYER_TYPES:
            continue
        if "lora_down" not in module or "lora_up" not in module:
            continue
        norm = _module_delta_norm(module)
        if norm > 0.0:
            block_layer_norms[block_index][layer] += norm
    return {block: dict(layers) for block, layers in block_layer_norms.items()}


def _validate_lora_path(path: Path) -> None:
    if path.suffix.lower() != ".safetensors":
        raise ValueError(f"Input must be .safetensors: {path}")
    if not path.exists():
        raise ValueError(f"LoRA not found: {path}")


def _split_lora_key(key: str) -> tuple[str | None, str | None]:
    suffixes = {
        ".lora_down.weight": "lora_down",
        ".lora_up.weight": "lora_up",
        ".alpha": "alpha",
    }
    for suffix, part in suffixes.items():
        if key.endswith(suffix):
            return key[: -len(suffix)], part
    return None, None


def _module_delta_norm(module: dict) -> float:
    import torch

    down = module["lora_down"].to(torch.float32)
    up = module["lora_up"].to(torch.float32)
    if len(down.shape) != 2 or len(up.shape) != 2:
        return 0.0
    if up.shape[1] != down.shape[0]:
        return 0.0
    rank = down.shape[0]
    if rank <= 0:
        return 0.0
    alpha_tensor = module.get("alpha")
    alpha = float(alpha_tensor.item()) if alpha_tensor is not None and hasattr(alpha_tensor, "item") else float(rank)
    delta = up @ down
    return float(torch.linalg.vector_norm(delta * (alpha / float(rank))).item())


def _is_unet_lora_key(key: str) -> bool:
    lowered = key.lower()
    return lowered.startswith("lora_unet_") or lowered.startswith("lora_unet.")


def _detect_lora_side(key: str) -> str:
    for label, pattern in LORA_SIDE_PATTERNS:
        if pattern.search(key):
            return label
    return "other"


def _module_guess(key: str) -> str:
    normalized = key.replace("-", "_")
    for marker in (
        "lora_down",
        "lora_up",
        "alpha",
        "hada_w1_a",
        "hada_w1_b",
        "hada_w2_a",
        "hada_w2_b",
    ):
        pos = normalized.lower().find(marker)
        if pos >= 0:
            return normalized[:pos].rstrip("._")
    return normalized.rsplit(".", 1)[0]


def _top_prefix(key: str) -> str:
    if "." in key:
        return key.split(".", 1)[0]
    if "_" in key:
        return key.split("_", 1)[0]
    return key


def _group_label(group: str, index: int | None) -> str:
    if index is None:
        return group
    return f"{group}.{index}"


def _group_layer_label(group: str, index: int | None, layer: str) -> str:
    label = _group_label(group, index)
    if layer and layer != "other":
        return f"{label}.{layer}"
    return label


def _sort_key(item: dict) -> tuple[int, int, str]:
    order = {
        "net_blocks": 0,
        "llm_adapter_blocks": 1,
        "unlayered": 2,
        "other": 3,
    }
    index = item["index"] if item["index"] is not None else -1
    return order.get(item["group"], 99), index, item["group"]


def _shape_text(shape: list[int]) -> str:
    return "[" + ",".join(str(size) for size in shape) + "]"


def _format_blocks(blocks: set[int]) -> str:
    return ",".join(str(index) for index in sorted(blocks))
