from __future__ import annotations

import re
from collections.abc import Iterable


OLD_BLOCK_COUNT = 28
NEW_BLOCK_COUNT = 40

# Official Anima-2.9B expansion layout.
# These are the NEW 40-block positions that did not exist in the original
# 28-block Anima.
INSERTED_40_BLOCKS = (
    2,
    5,
    8,
    11,
    14,
    17,
    21,
    24,
    27,
    30,
    33,
    36,
)

# Original 28 blocks, expressed as their positions in the 40-block model.
OLD_TO_NEW_40 = tuple(
    index
    for index in range(NEW_BLOCK_COUNT)
    if index not in INSERTED_40_BLOCKS
)

NEW_TO_OLD_28 = {
    new_index: old_index
    for old_index, new_index in enumerate(OLD_TO_NEW_40)
}


def map_block_index(
    index: int,
    source_count: int,
    target_count: int,
) -> int | None:
    """
    Map a net.blocks index between the original 28-block Anima architecture
    and the expanded 40-block Anima-2.9B architecture.

    Returns None when the source block has no equivalent in the target
    architecture (for example, 40-block inserted block 2 -> 28-block).
    """
    index = int(index)

    if source_count == target_count:
        if 0 <= index < target_count:
            return index
        return None

    if source_count == OLD_BLOCK_COUNT and target_count == NEW_BLOCK_COUNT:
        if 0 <= index < OLD_BLOCK_COUNT:
            return OLD_TO_NEW_40[index]
        return None

    if source_count == NEW_BLOCK_COUNT and target_count == OLD_BLOCK_COUNT:
        return NEW_TO_OLD_28.get(index)

    raise ValueError(
        f"Unsupported Anima block mapping: {source_count} -> {target_count}"
    )


def infer_block_count_from_checkpoint_keys(keys: Iterable[str]) -> int:
    """
    Infer the main Anima DiT block count from checkpoint keys.

    Full 40-block checkpoints contain net.blocks.39.
    Full original checkpoints top out at net.blocks.27.
    """
    max_index = -1
    pattern = re.compile(
        r"(?:^|\.)(?:net\.)?blocks\.(\d+)(?:\.|$)",
        re.IGNORECASE,
    )

    for key in keys:
        match = pattern.search(key)
        if match:
            max_index = max(max_index, int(match.group(1)))

    if max_index >= NEW_BLOCK_COUNT - 1:
        return NEW_BLOCK_COUNT

    if max_index >= 0:
        return OLD_BLOCK_COUNT

    raise ValueError("Could not find any Anima net.blocks.* keys.")


def infer_block_count_from_lora_keys(keys: Iterable[str]) -> int:
    """
    Infer the intended Anima LoRA architecture.

    A LoRA containing any block index 28-39 is definitely a 40-block LoRA.
    Otherwise it is treated as a 28-block LoRA.

    This is necessarily heuristic because a native 40-block LoRA could
    theoretically only contain lower-numbered blocks.
    """
    max_index = -1
    pattern = re.compile(
        r"(?:^|[._])blocks[._](\d+)(?:[._]|$)",
        re.IGNORECASE,
    )

    for key in keys:
        match = pattern.search(key.replace("-", "_"))
        if match:
            max_index = max(max_index, int(match.group(1)))

    if max_index >= OLD_BLOCK_COUNT:
        return NEW_BLOCK_COUNT

    if max_index >= 0:
        return OLD_BLOCK_COUNT

    raise ValueError("Could not find any Anima blocks in LoRA keys.")


def remap_lora_module_key(
    module_key: str,
    source_count: int,
    target_count: int,
) -> str | None:
    """
    Remap the block number embedded in a LoRA module key.

    Example:
        lora_unet_blocks_2_self_attn_q_proj
          28 -> 40
        becomes
        lora_unet_blocks_3_self_attn_q_proj
    """
    normalized = module_key.replace("-", "_")

    patterns = (
        re.compile(r"^(lora_unet[._]blocks[._])(\d+)(.*)$", re.IGNORECASE),
        re.compile(r"^(.*?blocks[._])(\d+)(.*)$", re.IGNORECASE),
    )

    for pattern in patterns:
        match = pattern.match(normalized)
        if not match:
            continue

        mapped = map_block_index(
            int(match.group(2)),
            source_count,
            target_count,
        )
        if mapped is None:
            return None

        return f"{match.group(1)}{mapped}{match.group(3)}"

    return module_key


def remap_lora_key(
    key: str,
    source_count: int,
    target_count: int,
) -> str | None:
    """
    Remap a complete LoRA tensor key, preserving .lora_down/.lora_up/.alpha.
    """
    suffixes = (
        ".lora_down.weight",
        ".lora_up.weight",
        ".alpha",
    )

    for suffix in suffixes:
        if key.endswith(suffix):
            module_key = key[: -len(suffix)]
            mapped = remap_lora_module_key(
                module_key,
                source_count,
                target_count,
            )
            if mapped is None:
                return None
            return mapped + suffix

    return key


def describe_mapping(source_count: int, target_count: int) -> str:
    if source_count == target_count:
        return f"{source_count} -> {target_count}: identity"

    if source_count == OLD_BLOCK_COUNT and target_count == NEW_BLOCK_COUNT:
        return (
            "28 -> 40: "
            + ", ".join(
                f"{old}->{new}"
                for old, new in enumerate(OLD_TO_NEW_40)
            )
        )

    if source_count == NEW_BLOCK_COUNT and target_count == OLD_BLOCK_COUNT:
        return (
            "40 -> 28: "
            + ", ".join(
                f"{new}->{old}"
                for new, old in sorted(NEW_TO_OLD_28.items())
            )
            + "; inserted 40-blocks are dropped"
        )

    raise ValueError(
        f"Unsupported Anima block mapping: {source_count} -> {target_count}"
    )
def remap_checkpoint_key(
    key: str,
    source_count: int,
    target_count: int,
) -> str | None:
    """
    Remap an Anima checkpoint tensor key between the 28-block and
    40-block architectures.

    Handles both:
        net.blocks.N
        net.llm_adapter.blocks.N

    Non-block keys are returned unchanged.
    """
    patterns = (
        re.compile(
            r"^(net\.blocks\.)(\d+)(.*)$",
            re.IGNORECASE,
        ),
        re.compile(
            r"^(model\.diffusion_model\.blocks\.)(\d+)(.*)$",
            re.IGNORECASE,
        ),
        re.compile(
            r"^(net\.llm_adapter\.blocks\.)(\d+)(.*)$",
            re.IGNORECASE,
        ),
        re.compile(
            r"^(model\.diffusion_model\.llm_adapter\.blocks\.)(\d+)(.*)$",
            re.IGNORECASE,
        ),
    )

    for pattern in patterns:
        match = pattern.match(key)
        if not match:
            continue

        mapped = map_block_index(
            int(match.group(2)),
            source_count,
            target_count,
        )

        if mapped is None:
            return None

        return f"{match.group(1)}{mapped}{match.group(3)}"

    return key
