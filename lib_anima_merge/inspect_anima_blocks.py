from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


BLOCK_PATTERNS = [
    ("net_blocks", re.compile(r"^net\.blocks\.(\d+)(?:\.|$)", re.IGNORECASE)),
    ("net_blocks", re.compile(r"^model\.diffusion_model\.blocks\.(\d+)(?:\.|$)", re.IGNORECASE)),
    ("llm_adapter_blocks", re.compile(r"^net\.llm_adapter\.blocks\.(\d+)(?:\.|$)", re.IGNORECASE)),
    (
        "llm_adapter_blocks",
        re.compile(r"^model\.diffusion_model\.llm_adapter\.blocks\.(\d+)(?:\.|$)", re.IGNORECASE),
    ),
    ("double_blocks", re.compile(r"(?:^|\.)double_blocks\.(\d+)(?:\.|$)", re.IGNORECASE)),
    ("single_blocks", re.compile(r"(?:^|\.)single_blocks\.(\d+)(?:\.|$)", re.IGNORECASE)),
    ("input_blocks", re.compile(r"(?:^|\.)input_blocks\.(\d+)(?:\.|$)", re.IGNORECASE)),
    ("middle_block", re.compile(r"(?:^|\.)middle_block\.(\d+)?(?:\.|$)", re.IGNORECASE)),
    ("output_blocks", re.compile(r"(?:^|\.)output_blocks\.(\d+)(?:\.|$)", re.IGNORECASE)),
    ("transformer_blocks", re.compile(r"(?:^|\.)transformer_blocks\.(\d+)(?:\.|$)", re.IGNORECASE)),
    ("blocks", re.compile(r"(?:^|\.)blocks\.(\d+)(?:\.|$)", re.IGNORECASE)),
    ("layers", re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)", re.IGNORECASE)),
]

TEXT_TOKENS = ("cond_stage_model", "text_model", "clip_l", "clip_g", "conditioner")
VAE_TOKENS = ("first_stage_model", "vae.", "decoder.", "encoder.")
DIFFUSION_TOKENS = ("model.diffusion_model.", "diffusion_model.", ".diffusion_model.", "net.")


@dataclass
class BlockInfo:
    kind: str
    index: int | None
    key_count: int = 0
    tensor_count: int = 0
    element_count: int = 0
    dtypes: Counter[str] = field(default_factory=Counter)
    shapes: Counter[str] = field(default_factory=Counter)
    modules: Counter[str] = field(default_factory=Counter)
    examples: list[str] = field(default_factory=list)

    def add(self, key: str, shape: list[int] | None, dtype: str | None, max_examples: int) -> None:
        self.key_count += 1
        self.tensor_count += 1
        if dtype:
            self.dtypes[dtype] += 1
        if shape is not None:
            self.shapes[_shape_text(shape)] += 1
            count = 1
            for size in shape:
                count *= size
            self.element_count += count
        self.modules[_module_suffix(key, self.kind, self.index)] += 1
        if len(self.examples) < max_examples:
            self.examples.append(key)


def main() -> None:
    args = _parse_args()
    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")

    keys = list(_iter_checkpoint_keys(checkpoint, args.with_shapes))
    report = _build_report(checkpoint, keys, args.max_examples)

    if args.json:
        text = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            Path(args.output).write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
        return

    text = _format_report(report)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect Anima/DiT checkpoint key structure and summarize mergeable blocks."
    )
    parser.add_argument("checkpoint", help="Path to a .safetensors checkpoint")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    parser.add_argument("--output", "-o", help="Write report to this path")
    parser.add_argument("--max-examples", type=int, default=5, help="Example keys per block")
    parser.add_argument(
        "--with-shapes",
        action="store_true",
        help="Read tensors to include shape/dtype summaries",
    )
    return parser.parse_args()


def _iter_checkpoint_keys(path: Path, with_shapes: bool) -> Iterable[tuple[str, list[int] | None, str | None]]:
    suffix = path.suffix.lower()
    if suffix != ".safetensors":
        raise SystemExit(f"Only .safetensors checkpoints are supported: {path}")

    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as opened:
        for key in opened.keys():
            if with_shapes:
                tensor = opened.get_tensor(key)
                yield key, list(tensor.shape), str(tensor.dtype).replace("torch.", "")
            else:
                yield key, None, None


def _build_report(
    checkpoint: Path,
    entries: list[tuple[str, list[int] | None, str | None]],
    max_examples: int,
) -> dict:
    blocks: dict[tuple[str, int | None], BlockInfo] = {}
    top_prefixes: Counter[str] = Counter()
    non_diffusion: Counter[str] = Counter()
    diffusion_unmatched: list[str] = []
    other_examples: list[str] = []

    for key, shape, dtype in entries:
        top_prefixes[key.split(".", 1)[0]] += 1
        family = _key_family(key)
        if family != "diffusion":
            non_diffusion[family] += 1
            if len(other_examples) < max_examples:
                other_examples.append(key)
            continue

        block = _detect_block(key)
        if block is None:
            if len(diffusion_unmatched) < max_examples:
                diffusion_unmatched.append(key)
            block_key = ("unlayered_diffusion", None)
        else:
            block_key = block

        info = blocks.setdefault(block_key, BlockInfo(kind=block_key[0], index=block_key[1]))
        info.add(key, shape, dtype, max_examples)

    sorted_blocks = sorted(blocks.values(), key=lambda item: (item.kind, -1 if item.index is None else item.index))
    block_groups: dict[str, list[dict]] = defaultdict(list)
    for block in sorted_blocks:
        block_groups[block.kind].append(_block_to_dict(block))

    return {
        "checkpoint": str(checkpoint),
        "total_keys": len(entries),
        "top_prefixes": dict(top_prefixes.most_common(30)),
        "non_diffusion_counts": dict(non_diffusion),
        "block_groups": dict(block_groups),
        "diffusion_unmatched_examples": diffusion_unmatched,
        "other_examples": other_examples,
    }


def _detect_block(key: str) -> tuple[str, int | None] | None:
    for kind, pattern in BLOCK_PATTERNS:
        match = pattern.search(key)
        if match:
            value = match.group(1)
            return kind, int(value) if value is not None else None
    return None


def _key_family(key: str) -> str:
    lowered = key.lower()
    if any(token in lowered for token in TEXT_TOKENS):
        return "text"
    if any(token in lowered for token in VAE_TOKENS):
        return "vae"
    if lowered.startswith("net."):
        return "diffusion"
    if lowered.startswith(DIFFUSION_TOKENS[0]) or lowered.startswith(DIFFUSION_TOKENS[1]) or DIFFUSION_TOKENS[2] in lowered:
        return "diffusion"
    return "other"


def _block_to_dict(block: BlockInfo) -> dict:
    return {
        "kind": block.kind,
        "index": block.index,
        "key_count": block.key_count,
        "element_count": block.element_count,
        "dtypes": dict(block.dtypes.most_common()),
        "top_shapes": dict(block.shapes.most_common(10)),
        "top_modules": dict(block.modules.most_common(20)),
        "examples": block.examples,
    }


def _format_report(report: dict) -> str:
    lines = [
        f"Checkpoint: {report['checkpoint']}",
        f"Total keys: {report['total_keys']}",
        "",
        "Top prefixes:",
    ]
    for prefix, count in report["top_prefixes"].items():
        lines.append(f"  {prefix}: {count}")

    lines.extend(["", "Non-diffusion counts:"])
    for family, count in report["non_diffusion_counts"].items():
        lines.append(f"  {family}: {count}")

    lines.extend(["", "Diffusion block groups:"])
    for kind, blocks in report["block_groups"].items():
        indices = [block["index"] for block in blocks if block["index"] is not None]
        if indices:
            lines.append(f"  {kind}: {len(indices)} blocks ({min(indices)}-{max(indices)})")
        else:
            lines.append(f"  {kind}: {len(blocks)} group")
        for block in blocks:
            label = "*" if block["index"] is None else str(block["index"])
            lines.append(
                f"    {kind}.{label}: keys={block['key_count']}, elements={block['element_count']}"
            )
            if block["top_modules"]:
                module_text = ", ".join(f"{name}:{count}" for name, count in list(block["top_modules"].items())[:8])
                lines.append(f"      modules: {module_text}")
            if block["top_shapes"]:
                shape_text = ", ".join(f"{name}:{count}" for name, count in list(block["top_shapes"].items())[:5])
                lines.append(f"      shapes: {shape_text}")
            if block["examples"]:
                lines.append("      examples:")
                for example in block["examples"]:
                    lines.append(f"        - {example}")

    if report["diffusion_unmatched_examples"]:
        lines.extend(["", "Unmatched diffusion examples:"])
        for key in report["diffusion_unmatched_examples"]:
            lines.append(f"  - {key}")

    if report.get("other_examples"):
        lines.extend(["", "Other examples:"])
        for key in report["other_examples"]:
            lines.append(f"  - {key}")

    return "\n".join(lines)


def _module_suffix(key: str, kind: str, index: int | None) -> str:
    if index is None:
        return key.rsplit(".", 1)[-1]
    marker_by_kind = {
        "net_blocks": f"net.blocks.{index}.",
        "model_net_blocks": f"model.diffusion_model.blocks.{index}.",
        "llm_adapter_blocks": f"net.llm_adapter.blocks.{index}.",
        "model_llm_adapter_blocks": f"model.diffusion_model.llm_adapter.blocks.{index}.",
    }
    lowered = key.lower()
    candidates = [marker_by_kind.get(kind, f"{kind}.{index}.")]
    if kind == "net_blocks":
        candidates.append(marker_by_kind["model_net_blocks"])
    if kind == "llm_adapter_blocks":
        candidates.append(marker_by_kind["model_llm_adapter_blocks"])
    for marker in candidates:
        pos = lowered.find(marker.lower())
        if pos >= 0:
            return key[pos + len(marker) :]
    return key.rsplit(".", 1)[-1]


def _shape_text(shape: list[int]) -> str:
    return "[" + ",".join(str(size) for size in shape) + "]"


if __name__ == "__main__":
    main()
