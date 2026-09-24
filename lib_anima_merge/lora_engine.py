"""Anima Merge Tools — Forge Neo extension.

Ports AnimaCPBlockMergeGUI (a standalone Tkinter app for merging Anima
DiT/UNet checkpoints and LoRAs) into a WebUI tab for stable-diffusion-webui
Forge Neo. All merge math lives, unchanged, in ``lib_anima_merge`` (a copy of
the original engine modules); this file only adds a Gradio front end and
wires it to that engine using background-thread progress reporting.
"""

from __future__ import annotations

import queue
import sys
import threading
import traceback
from pathlib import Path

import gradio as gr

# ---------------------------------------------------------------------------
# Make the bundled engine modules importable. They are plain, tkinter-free
# Python modules that import each other with bare names (e.g.
# ``from lora_tools import detect_lora_group``), so we add their folder to
# sys.path instead of turning them into a sub-package. This also keeps the
# SSR-Merge subprocess self-relaunch (``python ssr_anima.py --run-ssr-json``)
# working exactly as it did in the original tool.
# ---------------------------------------------------------------------------
_EXTENSION_ROOT = Path(__file__).resolve().parent.parent
_LIB_DIR = _EXTENSION_ROOT / "lib_anima_merge"
if str(_LIB_DIR) not in sys.path:
    sys.path.insert(0, str(_LIB_DIR))

from merge_engine import (  # noqa: E402
    KeyConversionOptions,
    MergeError,
    MergeOptions,
    MergeStage,
    WeightedCheckpointInput,
    WeightedMergeOptions,
    convert_checkpoint_keys,
    merge_checkpoints,
    merge_checkpoints_weighted,
)
from lora_engine import (  # noqa: E402
    CheckpointLoraOptions,
    LoraMergeInput,
    LoraMergeOptions,
    NpLoraOptions,
    apply_lora_to_checkpoint,
    merge_loras,
    merge_loras_np,
)
from lora_tools import (  # noqa: E402
    LORA_LAYER_TYPES,
    analyze_lora_strengths,
    filter_lora_blocks,
    format_filter_report,
    format_lora_report,
    format_lora_strength_report,
    inspect_lora,
)
from ssr_anima import (  # noqa: E402
    SsrAnimaError,
    SsrAnimaInput,
    SsrAnimaOptions,
    merge_anima_loras_ssr_subprocess,
)

try:
    from modules import script_callbacks
except ImportError:  # allows quick standalone testing outside the webui
    script_callbacks = None


# ---------------------------------------------------------------------------
# Anima architecture sizes
#
# The original Anima checkpoint has 28 net blocks.
# Anima-2.9B expands this to 40 net blocks.
#
# The backend architecture mapper in lib_anima_merge handles the actual
# 28 <-> 40 correspondence. The UI exposes all 40 possible net blocks so
# the same extension can work with either architecture.
# ---------------------------------------------------------------------------
NET_BLOCK_COUNT = 40
LLM_ADAPTER_BLOCK_COUNT = 6

KNOWN_ERRORS = (
    MergeError,
    SsrAnimaError,
    ValueError,
    FileNotFoundError,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _percent_to_alpha(value: float) -> float:
    return max(0.0, min(1.0, float(value) / 100.0))


def _percent_to_strength(value: float) -> float:
    return max(0.0, float(value) / 100.0)


def _require_path(text: str, label: str) -> Path:
    text = (text or "").strip()
    if not text:
        raise ValueError(f"{label} is required.")
    return Path(text)


def run_with_progress(fn, /, **kwargs):
    """Run an engine function in a background thread and stream status text.

    The wrapped engine functions all accept ``progress: Callable[[str, int,
    int], None] | None``. We hand them a callback that pushes updates onto a
    queue, and yield formatted strings from here so a Gradio Textbox can be
    updated live while a merge is running.
    """

    events: "queue.Queue[tuple]" = queue.Queue()

    def progress(message: str, done: int, total: int) -> None:
        events.put(("progress", message, done, total))

    def worker() -> None:
        try:
            fn(progress=progress, **kwargs)
            events.put(("done", None))
        except KNOWN_ERRORS as exc:
            events.put(("error", str(exc)))
        except Exception:  # pragma: no cover - surfaced to the UI
            events.put(("error", traceback.format_exc(limit=6)))

    thread = threading.Thread(
        target=worker,
        daemon=True,
    )
    thread.start()

    log_lines: list[str] = []

    while True:
        kind, *rest = events.get()

        if kind == "progress":
            message, done, total = rest
            line = (
                f"[{done}/{total}] {message}"
                if total
                else str(message)
            )

            if not log_lines or log_lines[-1] != line:
                log_lines.append(line)

            yield "\n".join(
                log_lines[-25:]
            )

        elif kind == "done":
            log_lines.append("Done.")
            yield "\n".join(
                log_lines[-25:]
            )
            return

        else:
            log_lines.append(
                f"ERROR: {rest[0]}"
            )
            yield "\n".join(
                log_lines[-25:]
            )
            return


def _block_slider_row(
    count: int,
    label_prefix: str,
    default: float,
    maximum: float,
    columns: int = 4,
):
    """Build ``count`` percent sliders arranged in a compact grid."""

    sliders: list[gr.Slider] = []

    with gr.Row():
        for col_start in range(
            0,
            count,
            columns,
        ):
            with gr.Column(min_width=110):
                for index in range(
                    col_start,
                    min(
                        col_start + columns,
                        count,
                    ),
                ):
                    sliders.append(
                        gr.Slider(
                            label=f"{label_prefix} {index}",
                            minimum=0,
                            maximum=maximum,
                            step=1,
                            value=default,
                        )
                    )

    return sliders


def _alpha_map(
    sliders_values: list[float],
) -> dict[int, float]:
    return {
        index: _percent_to_alpha(value)
        for index, value in enumerate(
            sliders_values
        )
    }


def _strength_map(
    sliders_values: list[float],
) -> dict[int, float]:
    return {
        index: _percent_to_strength(value)
        for index, value in enumerate(
            sliders_values
        )
    }


def _uniform_strength_map(
    percent: float,
    count: int = NET_BLOCK_COUNT,
) -> dict[int, float]:
    value = _percent_to_strength(percent)

    return {
        index: value
        for index in range(count)
    }


def _uniform_alpha_map(
    percent: float,
    count: int = NET_BLOCK_COUNT,
) -> dict[int, float]:
    value = _percent_to_alpha(percent)

    return {
        index: value
        for index in range(count)
    }


# ---------------------------------------------------------------------------
# Tab 1: Checkpoint Merge
# ---------------------------------------------------------------------------
def _checkpoint_merge_tab():
    gr.Markdown(
        "Merge Anima DiT/UNet checkpoints. **Simple** blends up to three "
        "checkpoints with one weight each. **Hierarchical** blends exactly "
        "two checkpoints (base + merge) with a ratio per `net.blocks` / "
        "`net.llm_adapter.blocks` index."
    )

    mode = gr.Radio(
        ["Simple", "Hierarchical"],
        value="Simple",
        label="Mode",
    )

    with gr.Row():
        cp1 = gr.Textbox(
            label="Checkpoint 1 (base)",
            placeholder="path\\to\\base.safetensors",
        )
        cp2 = gr.Textbox(
            label="Checkpoint 2 (merge)",
            placeholder="path\\to\\merge.safetensors",
        )
        cp3 = gr.Textbox(
            label="Checkpoint 3 (optional, Simple only)",
            placeholder="",
        )

    output_path = gr.Textbox(
        label="Output path",
        placeholder="path\\to\\output.safetensors",
    )

    with gr.Row():
        keep_dtype = gr.Checkbox(
            value=True,
            label="Keep original dtype",
        )
        skip_ema = gr.Checkbox(
            value=True,
            label="Skip EMA keys",
        )
        include_new_keys = gr.Checkbox(
            value=False,
            label="Include new keys from merge CP (Hierarchical)",
        )
        output_diffusion = gr.Checkbox(
            value=False,
            label="Save keys as model.diffusion_model.*",
        )

    with gr.Group(
        visible=True
    ) as simple_group:
        gr.Markdown(
            "**Simple weights** "
            "(normalized automatically, don't need to sum to 100)."
        )

        with gr.Row():
            cp1_weight = gr.Slider(
                0,
                100,
                value=50,
                step=1,
                label="CP1 weight %",
            )
            cp2_weight = gr.Slider(
                0,
                100,
                value=50,
                step=1,
                label="CP2 weight %",
            )
            cp3_weight = gr.Slider(
                0,
                100,
                value=0,
                step=1,
                label="CP3 weight %",
            )

    with gr.Group(
        visible=False
    ) as hier_group:
        gr.Markdown(
            "**0% = CP1 (base) / 100% = CP2 (merge)**"
        )

        with gr.Accordion(
            "net.blocks 0-39",
            open=True,
        ):
            net_sliders = _block_slider_row(
                NET_BLOCK_COUNT,
                "block",
                50.0,
                100.0,
            )

        with gr.Accordion(
            "net.llm_adapter.blocks 0-5 + unlayered",
            open=False,
        ):
            adapter_sliders = _block_slider_row(
                LLM_ADAPTER_BLOCK_COUNT,
                "adapter",
                0.0,
                100.0,
            )
            unlayered_slider = gr.Slider(
                0,
                100,
                value=50,
                step=1,
                label="unlayered",
            )

    def _toggle_mode(selected):
        is_simple = selected == "Simple"

        return (
            gr.update(visible=is_simple),
            gr.update(visible=not is_simple),
        )

    mode.change(
        _toggle_mode,
        inputs=mode,
        outputs=[
            simple_group,
            hier_group,
        ],
    )

    run_button = gr.Button(
        "Start Checkpoint Merge",
        variant="primary",
    )

    status = gr.Textbox(
        label="Status",
        lines=10,
        interactive=False,
    )

    def _run(
        mode_,
        cp1_,
        cp2_,
        cp3_,
        output_,
        keep_dtype_,
        skip_ema_,
        include_new_keys_,
        output_diffusion_,
        cp1_w,
        cp2_w,
        cp3_w,
        unlayered_,
        *rest,
    ):
        try:
            output_key_format = (
                "model.diffusion_model"
                if output_diffusion_
                else "net"
            )

            output = _require_path(
                output_,
                "Output path",
            )

            if mode_ == "Simple":
                base = _require_path(
                    cp1_,
                    "Checkpoint 1",
                )

                merge_ = _require_path(
                    cp2_,
                    "Checkpoint 2",
                )

                inputs = [
                    WeightedCheckpointInput(
                        base,
                        _percent_to_alpha(cp1_w),
                    ),
                    WeightedCheckpointInput(
                        merge_,
                        _percent_to_alpha(cp2_w),
                    ),
                ]

                if (cp3_ or "").strip():
                    inputs.append(
                        WeightedCheckpointInput(
                            Path(cp3_.strip()),
                            _percent_to_alpha(cp3_w),
                        )
                    )

                options = WeightedMergeOptions(
                    inputs=inputs,
                    output_path=output,
                    keep_dtype=keep_dtype_,
                    skip_ema=skip_ema_,
                    output_key_format=output_key_format,
                )

                yield from run_with_progress(
                    merge_checkpoints_weighted,
                    options=options,
                )

            else:
                net_values = rest[
                    :NET_BLOCK_COUNT
                ]

                adapter_values = rest[
                    NET_BLOCK_COUNT:
                    NET_BLOCK_COUNT
                    + LLM_ADAPTER_BLOCK_COUNT
                ]

                base = _require_path(
                    cp1_,
                    "Checkpoint 1 (base)",
                )

                merge_ = _require_path(
                    cp2_,
                    "Checkpoint 2 (merge)",
                )

                stage = MergeStage(
                    path=merge_,
                    net_block_alphas=_alpha_map(
                        list(net_values)
                    ),
                    llm_adapter_block_alphas=_alpha_map(
                        list(adapter_values)
                    ),
                    unlayered_alpha=_percent_to_alpha(
                        unlayered_
                    ),
                )

                options = MergeOptions(
                    base_path=base,
                    output_path=output,
                    stages=[stage],
                    keep_dtype=keep_dtype_,
                    include_new_keys=include_new_keys_,
                    skip_ema=skip_ema_,
                    output_key_format=output_key_format,
                )

                yield from run_with_progress(
                    merge_checkpoints,
                    options=options,
                )

        except KNOWN_ERRORS as exc:
            yield f"ERROR: {exc}"

    run_button.click(
        _run,
        inputs=[
            mode,
            cp1,
            cp2,
            cp3,
            output_path,
            keep_dtype,
            skip_ema,
            include_new_keys,
            output_diffusion,
            cp1_weight,
            cp2_weight,
            cp3_weight,
            unlayered_slider,
            *net_sliders,
            *adapter_sliders,
        ],
        outputs=status,
    )


# ---------------------------------------------------------------------------
# Tab 2: LoRA Merge
# ---------------------------------------------------------------------------
def _lora_slot(title: str):
    with gr.Accordion(
        title,
        open=True,
    ):
        path = gr.Textbox(
            label="LoRA path",
            placeholder="path\\to\\lora.safetensors",
        )

        with gr.Group() as simple_group:
            strength = gr.Slider(
                0,
                200,
                value=100,
                step=1,
                label="Strength %",
            )

        with gr.Group(
            visible=False
        ) as hier_group:
            block_sliders = _block_slider_row(
                NET_BLOCK_COUNT,
                "block",
                100.0,
                200.0,
            )

    return (
        path,
        strength,
        simple_group,
        hier_group,
        block_sliders,
    )


def _lora_merge_tab():
    gr.Markdown(
        "Merge two or three UNet LoRAs globally or per "
        "`net.blocks` index."
    )

    mode = gr.Radio(
        ["Simple", "Hierarchical"],
        value="Simple",
        label="Mode",
    )

    output_path = gr.Textbox(
        label="Output path",
        placeholder="path\\to\\merged_lora.safetensors",
    )

    path1, strength1, simple1, hier1, blocks1 = _lora_slot(
        "LoRA 1"
    )

    path2, strength2, simple2, hier2, blocks2 = _lora_slot(
        "LoRA 2"
    )

    path3, strength3, simple3, hier3, blocks3 = _lora_slot(
        "LoRA 3 (optional)"
    )

    def _toggle_mode(selected):
        is_simple = selected == "Simple"

        upd = gr.update(
            visible=is_simple
        )

        upd_h = gr.update(
            visible=not is_simple
        )

        return (
            upd,
            upd_h,
            upd,
            upd_h,
            upd,
            upd_h,
        )

    mode.change(
        _toggle_mode,
        inputs=mode,
        outputs=[
            simple1,
            hier1,
            simple2,
            hier2,
            simple3,
            hier3,
        ],
    )

    run_button = gr.Button(
        "Start LoRA Merge",
        variant="primary",
    )

    status = gr.Textbox(
        label="Status",
        lines=10,
        interactive=False,
    )

    def _run(
        mode_,
        output_,
        p1,
        s1,
        p2,
        s2,
        p3,
        s3,
        *rest,
    ):
        try:
            b1 = rest[
                :NET_BLOCK_COUNT
            ]

            b2 = rest[
                NET_BLOCK_COUNT:
                2 * NET_BLOCK_COUNT
            ]

            b3 = rest[
                2 * NET_BLOCK_COUNT:
                3 * NET_BLOCK_COUNT
            ]

            output = _require_path(
                output_,
                "Output path",
            )

            loras: list[LoraMergeInput] = []

            for (
                path_text,
                simple_value,
                block_values,
            ) in (
                (p1, s1, b1),
                (p2, s2, b2),
                (p3, s3, b3),
            ):
                if not (path_text or "").strip():
                    continue

                strengths = (
                    _uniform_strength_map(
                        simple_value
                    )
                    if mode_ == "Simple"
                    else _strength_map(
                        list(block_values)
                    )
                )

                loras.append(
                    LoraMergeInput(
                        Path(path_text.strip()),
                        strengths,
                    )
                )

            if len(loras) < 2:
                raise ValueError(
                    "Select at least two LoRAs "
                    "(LoRA 1 and LoRA 2 paths are required)."
                )

            options = LoraMergeOptions(
                loras=loras,
                output_path=output,
            )

            yield from run_with_progress(
                merge_loras,
                options=options,
            )

        except KNOWN_ERRORS as exc:
            yield f"ERROR: {exc}"

    run_button.click(
        _run,
        inputs=[
            mode,
            output_path,
            path1,
            strength1,
            path2,
            strength2,
            path3,
            strength3,
            *blocks1,
            *blocks2,
            *blocks3,
        ],
        outputs=status,
    )


# ---------------------------------------------------------------------------
# Tab 3: NP-LoRA
# ---------------------------------------------------------------------------
def _np_lora_tab():
    gr.Markdown(
        "Fuse exactly one **Content** LoRA and one **Style** LoRA using "
        "null-space projection so the style LoRA's update avoids overwriting "
        "directions the content LoRA already uses."
    )

    output_path = gr.Textbox(
        label="Output path",
        placeholder="path\\to\\np_lora.safetensors",
    )

    mu = gr.Slider(
        0,
        5,
        value=0.5,
        step=0.01,
        label="Projection mu",
    )

    (
        content_path,
        content_strength,
        content_simple,
        content_hier,
        content_blocks,
    ) = _lora_slot("Content LoRA")

    (
        style_path,
        style_strength,
        style_simple,
        style_hier,
        style_blocks,
    ) = _lora_slot("Style LoRA")

    mode = gr.Radio(
        ["Simple", "Hierarchical"],
        value="Simple",
        label="Strength mode",
    )

    def _toggle_mode(selected):
        is_simple = selected == "Simple"

        upd = gr.update(
            visible=is_simple
        )

        upd_h = gr.update(
            visible=not is_simple
        )

        return (
            upd,
            upd_h,
            upd,
            upd_h,
        )

    mode.change(
        _toggle_mode,
        inputs=mode,
        outputs=[
            content_simple,
            content_hier,
            style_simple,
            style_hier,
        ],
    )

    run_button = gr.Button(
        "Start NP-LoRA Merge",
        variant="primary",
    )

    status = gr.Textbox(
        label="Status",
        lines=10,
        interactive=False,
    )

    def _run(
        output_,
        mu_,
        mode_,
        c_path,
        c_strength,
        s_path,
        s_strength,
        *rest,
    ):
        try:
            c_blocks = rest[
                :NET_BLOCK_COUNT
            ]

            s_blocks = rest[
                NET_BLOCK_COUNT:
                2 * NET_BLOCK_COUNT
            ]

            output = _require_path(
                output_,
                "Output path",
            )

            content = _require_path(
                c_path,
                "Content LoRA path",
            )

            style = _require_path(
                s_path,
                "Style LoRA path",
            )

            if mode_ == "Simple":
                content_strengths = (
                    _uniform_strength_map(
                        c_strength
                    )
                )

                style_strengths = (
                    _uniform_strength_map(
                        s_strength
                    )
                )

            else:
                content_strengths = _strength_map(
                    list(c_blocks)
                )

                style_strengths = _strength_map(
                    list(s_blocks)
                )

            options = NpLoraOptions(
                content=LoraMergeInput(
                    content,
                    content_strengths,
                ),
                style=LoraMergeInput(
                    style,
                    style_strengths,
                ),
                output_path=output,
                mu=float(mu_),
            )

            yield from run_with_progress(
                merge_loras_np,
                options=options,
            )

        except KNOWN_ERRORS as exc:
            yield f"ERROR: {exc}"

    run_button.click(
        _run,
        inputs=[
            output_path,
            mu,
            mode,
            content_path,
            content_strength,
            style_path,
            style_strength,
            *content_blocks,
            *style_blocks,
        ],
        outputs=status,
    )


# ---------------------------------------------------------------------------
# Tab 4: LoRA Analyze
# ---------------------------------------------------------------------------
def _lora_analyze_tab():
    gr.Markdown(
        "Inspect a LoRA's metadata / key layout, or analyze its "
        "per-block, per-layer strengths."
    )

    lora_path = gr.Textbox(
        label="LoRA path",
        placeholder="path\\to\\lora.safetensors",
    )

    with gr.Row():
        inspect_button = gr.Button(
            "Inspect metadata / keys"
        )

        strength_button = gr.Button(
            "Analyze block/layer strengths"
        )

    report = gr.Textbox(
        label="Report",
        lines=28,
        interactive=False,
    )

    def _inspect(path_text):
        try:
            path = _require_path(
                path_text,
                "LoRA path",
            )

            return format_lora_report(
                inspect_lora(path)
            )

        except KNOWN_ERRORS as exc:
            return f"ERROR: {exc}"

    def _strengths(path_text):
        try:
            path = _require_path(
                path_text,
                "LoRA path",
            )

            return format_lora_strength_report(
                analyze_lora_strengths(path)
            )

        except KNOWN_ERRORS as exc:
            return f"ERROR: {exc}"

    inspect_button.click(
        _inspect,
        inputs=lora_path,
        outputs=report,
    )

    strength_button.click(
        _strengths,
        inputs=lora_path,
        outputs=report,
    )


# ---------------------------------------------------------------------------
# Tab 5: Checkpoint + LoRA
# ---------------------------------------------------------------------------
def _checkpoint_lora_tab():
    gr.Markdown(
        "Bake a UNet LoRA into an Anima checkpoint, globally or per "
        "`net.blocks` index."
    )

    checkpoint_path = gr.Textbox(
        label="Checkpoint path",
        placeholder="path\\to\\checkpoint.safetensors",
    )

    lora_path = gr.Textbox(
        label="LoRA path",
        placeholder="path\\to\\lora.safetensors",
    )

    output_path = gr.Textbox(
        label="Output path",
        placeholder="path\\to\\output.safetensors",
    )

    with gr.Row():
        keep_dtype = gr.Checkbox(
            value=True,
            label="Keep original dtype",
        )

        output_diffusion = gr.Checkbox(
            value=False,
            label="Save keys as model.diffusion_model.*",
        )

    mode = gr.Radio(
        ["Simple", "Hierarchical"],
        value="Simple",
        label="Mode",
    )

    with gr.Group(
        visible=True
    ) as simple_group:
        strength = gr.Slider(
            0,
            200,
            value=100,
            step=1,
            label="Strength %",
        )

    with gr.Group(
        visible=False
    ) as hier_group:
        block_sliders = _block_slider_row(
            NET_BLOCK_COUNT,
            "block",
            100.0,
            200.0,
        )

    def _toggle_mode(selected):
        is_simple = selected == "Simple"

        return (
            gr.update(visible=is_simple),
            gr.update(visible=not is_simple),
        )

    mode.change(
        _toggle_mode,
        inputs=mode,
        outputs=[
            simple_group,
            hier_group,
        ],
    )

    run_button = gr.Button(
        "Apply LoRA to Checkpoint",
        variant="primary",
    )

    status = gr.Textbox(
        label="Status",
        lines=10,
        interactive=False,
    )

    def _run(
        checkpoint_,
        lora_,
        output_,
        keep_dtype_,
        output_diffusion_,
        mode_,
        strength_,
        *block_values,
    ):
        try:
            output_key_format = (
                "model.diffusion_model"
                if output_diffusion_
                else "net"
            )

            checkpoint = _require_path(
                checkpoint_,
                "Checkpoint path",
            )

            lora = _require_path(
                lora_,
                "LoRA path",
            )

            output = _require_path(
                output_,
                "Output path",
            )

            block_strengths = (
                _uniform_alpha_map(
                    strength_
                )
                if mode_ == "Simple"
                else _alpha_map(
                    list(block_values)
                )
            )

            options = CheckpointLoraOptions(
                checkpoint_path=checkpoint,
                lora_path=lora,
                output_path=output,
                block_strengths=block_strengths,
                output_key_format=output_key_format,
                keep_dtype=keep_dtype_,
            )

            yield from run_with_progress(
                apply_lora_to_checkpoint,
                options=options,
            )

        except KNOWN_ERRORS as exc:
            yield f"ERROR: {exc}"

    run_button.click(
        _run,
        inputs=[
            checkpoint_path,
            lora_path,
            output_path,
            keep_dtype,
            output_diffusion,
            mode,
            strength,
            *block_sliders,
        ],
        outputs=status,
    )


# ---------------------------------------------------------------------------
# Tab 6: LoRA Block Filter
# ---------------------------------------------------------------------------
def _lora_block_filter_tab():
    gr.Markdown(
        "Remove selected `net.blocks.N` tensors (and/or layer types) "
        "from a LoRA and save a new file."
    )

    lora_path = gr.Textbox(
        label="Input LoRA path",
        placeholder="path\\to\\lora.safetensors",
    )

    output_path = gr.Textbox(
        label="Output LoRA path",
        placeholder="path\\to\\filtered_lora.safetensors",
    )

    block_choices = gr.CheckboxGroup(
        choices=[
            str(i)
            for i in range(
                NET_BLOCK_COUNT
            )
        ],
        label="Blocks to drop",
    )

    layer_choices = gr.CheckboxGroup(
        choices=list(
            LORA_LAYER_TYPES
        ),
        label=(
            "Layer types to drop "
            "(applies to selected blocks; leave blocks empty "
            "to drop everywhere)"
        ),
    )

    run_button = gr.Button(
        "Filter LoRA",
        variant="primary",
    )

    report = gr.Textbox(
        label="Report",
        lines=16,
        interactive=False,
    )

    def _run(
        lora_,
        output_,
        blocks_,
        layers_,
    ):
        try:
            input_path = _require_path(
                lora_,
                "Input LoRA path",
            )

            output = _require_path(
                output_,
                "Output LoRA path",
            )

            drop_blocks = {
                int(value)
                for value in (blocks_ or [])
            }

            drop_layers = set(
                layers_ or []
            )

            result = filter_lora_blocks(
                input_path,
                output,
                drop_blocks,
                drop_layers,
            )

            return format_filter_report(
                result
            )

        except KNOWN_ERRORS as exc:
            return f"ERROR: {exc}"

    run_button.click(
        _run,
        inputs=[
            lora_path,
            output_path,
            block_choices,
            layer_choices,
        ],
        outputs=report,
    )


# ---------------------------------------------------------------------------
# Tab 7: Checkpoint Key Conversion
# ---------------------------------------------------------------------------
def _key_conversion_tab():
    gr.Markdown(
        "Convert a checkpoint's UNet key prefixes without merging "
        "or changing any tensor values."
    )

    input_path = gr.Textbox(
        label="Input checkpoint path",
        placeholder="path\\to\\checkpoint.safetensors",
    )

    output_path = gr.Textbox(
        label="Output checkpoint path",
        placeholder="path\\to\\converted.safetensors",
    )

    output_format = gr.Radio(
        [
            "net.*",
            "model.diffusion_model.*",
        ],
        value="net.*",
        label="Output key format",
    )

    run_button = gr.Button(
        "Convert Keys",
        variant="primary",
    )

    status = gr.Textbox(
        label="Status",
        lines=8,
        interactive=False,
    )

    def _run(
        input_,
        output_,
        format_,
    ):
        try:
            input_path_ = _require_path(
                input_,
                "Input checkpoint path",
            )

            output_path_ = _require_path(
                output_,
                "Output checkpoint path",
            )

            output_key_format = (
                "net"
                if format_ == "net.*"
                else "model.diffusion_model"
            )

            options = KeyConversionOptions(
                input_path=input_path_,
                output_path=output_path_,
                output_key_format=output_key_format,
            )

            yield from run_with_progress(
                convert_checkpoint_keys,
                options=options,
            )

        except KNOWN_ERRORS as exc:
            yield f"ERROR: {exc}"

    run_button.click(
        _run,
        inputs=[
            input_path,
            output_path,
            output_format,
        ],
        outputs=status,
    )


# ---------------------------------------------------------------------------
# Tab 8: SSR-Merge
# ---------------------------------------------------------------------------
def _ssr_merge_tab():
    gr.Markdown(
        "**Advanced.** SSR-Merge fuses exactly two UNet LoRAs using "
        "activation-routing calibration, running Anima inference from a "
        "local `sd-scripts` checkout. Requires `accelerate`, `diffusers`, "
        "`einops`, and `transformers` to be importable in this WebUI's "
        "Python environment, plus a working sd-scripts checkout with the "
        "Anima DiT and text encoder weights. This runs as a child process "
        "so CUDA memory is released when it finishes."
    )

    with gr.Row():
        sd_scripts_path = gr.Textbox(
            label="sd-scripts checkout path"
        )

        dit_path = gr.Textbox(
            label="Anima DiT weights path"
        )

        text_encoder_path = gr.Textbox(
            label="Text encoder weights path"
        )

    output_path = gr.Textbox(
        label="Output path",
        placeholder="path\\to\\ssr_merged.safetensors",
    )

    lora_rows = []

    for slot in (
        1,
        2,
    ):
        with gr.Accordion(
            f"LoRA {slot}",
            open=True,
        ):
            path = gr.Textbox(
                label="LoRA path"
            )

            prompt = gr.Textbox(
                label="Calibration prompt",
                lines=2,
            )

            negative_prompt = gr.Textbox(
                label="Negative prompt (optional)",
                lines=1,
            )

            strength = gr.Slider(
                0,
                200,
                value=100,
                step=1,
                label="Uniform strength % (all blocks)",
            )

            lora_rows.append(
                (
                    path,
                    prompt,
                    negative_prompt,
                    strength,
                )
            )

    with gr.Row():
        image_height = gr.Number(
            value=512,
            precision=0,
            label="Calibration image height",
        )

        image_width = gr.Number(
            value=512,
            precision=0,
            label="Calibration image width",
        )

        calibration_steps = gr.Number(
            value=20,
            precision=0,
            label="Calibration steps",
        )

    with gr.Row():
        guidance_scale = gr.Number(
            value=5.0,
            label="Guidance scale",
        )

        flow_shift = gr.Number(
            value=3.0,
            label="Flow shift",
        )

        lambda_reg = gr.Number(
            value=1e-4,
            label="Lambda (regularization)",
        )

    with gr.Row():
        seed = gr.Number(
            value=42,
            precision=0,
            label="Seed",
        )

        device = gr.Radio(
            ["cuda", "cpu"],
            value="cuda",
            label="Device",
        )

    run_button = gr.Button(
        "Start SSR-Merge",
        variant="primary",
    )

    status = gr.Textbox(
        label="Status / log",
        lines=16,
        interactive=False,
    )

    def _run(
        sd_scripts_,
        dit_,
        text_encoder_,
        output_,
        p1,
        prompt1,
        neg1,
        s1,
        p2,
        prompt2,
        neg2,
        s2,
        height_,
        width_,
        steps_,
        guidance_,
        flow_shift_,
        lambda_,
        seed_,
        device_,
    ):
        try:
            output = _require_path(
                output_,
                "Output path",
            )

            sd_scripts = _require_path(
                sd_scripts_,
                "sd-scripts checkout path",
            )

            dit = _require_path(
                dit_,
                "Anima DiT weights path",
            )

            text_encoder = _require_path(
                text_encoder_,
                "Text encoder weights path",
            )

            loras = []

            for (
                path_text,
                prompt_text,
                negative_text,
                strength_value,
            ) in (
                (
                    p1,
                    prompt1,
                    neg1,
                    s1,
                ),
                (
                    p2,
                    prompt2,
                    neg2,
                    s2,
                ),
            ):
                lora_path = _require_path(
                    path_text,
                    "LoRA path",
                )

                if not (
                    prompt_text or ""
                ).strip():
                    raise ValueError(
                        "Enter an SSR calibration prompt "
                        "for every LoRA."
                    )

                loras.append(
                    SsrAnimaInput(
                        path=lora_path,
                        prompt=prompt_text,
                        strengths=_uniform_strength_map(
                            strength_value
                        ),
                        negative_prompt=(
                            negative_text or ""
                        ),
                    )
                )

            options = SsrAnimaOptions(
                loras=loras,
                output_path=output,
                sd_scripts_path=sd_scripts,
                dit_path=dit,
                text_encoder_path=text_encoder,
                image_height=int(height_),
                image_width=int(width_),
                calibration_steps=int(steps_),
                seed=int(seed_),
                guidance_scale=float(
                    guidance_
                ),
                flow_shift=float(
                    flow_shift_
                ),
                lambda_reg=float(
                    lambda_
                ),
                device=device_,
            )

            yield from run_with_progress(
                merge_anima_loras_ssr_subprocess,
                options=options,
            )

        except KNOWN_ERRORS as exc:
            yield f"ERROR: {exc}"

    inputs = [
        sd_scripts_path,
        dit_path,
        text_encoder_path,
        output_path,
    ]

    for (
        path,
        prompt,
        negative_prompt,
        strength,
    ) in lora_rows:
        inputs.extend(
            [
                path,
                prompt,
                negative_prompt,
                strength,
            ]
        )

    inputs.extend(
        [
            image_height,
            image_width,
            calibration_steps,
            guidance_scale,
            flow_shift,
            lambda_reg,
            seed,
            device,
        ]
    )

    run_button.click(
        _run,
        inputs=inputs,
        outputs=status,
    )


# ---------------------------------------------------------------------------
# Assemble the extension tab
# ---------------------------------------------------------------------------
def build_ui():
    with gr.Blocks(
        analytics_enabled=False
    ) as ui:
        gr.Markdown(
            "## Anima Merge Tools"
        )

        with gr.Tabs():
            with gr.TabItem(
                "Checkpoint Merge"
            ):
                _checkpoint_merge_tab()

            with gr.TabItem(
                "LoRA Merge"
            ):
                _lora_merge_tab()

            with gr.TabItem(
                "SSR-Merge"
            ):
                _ssr_merge_tab()

            with gr.TabItem(
                "NP-LoRA"
            ):
                _np_lora_tab()

            with gr.TabItem(
                "LoRA Analyze"
            ):
                _lora_analyze_tab()

            with gr.TabItem(
                "Checkpoint + LoRA"
            ):
                _checkpoint_lora_tab()

            with gr.TabItem(
                "LoRA Block Filter"
            ):
                _lora_block_filter_tab()

            with gr.TabItem(
                "Checkpoint Key Conversion"
            ):
                _key_conversion_tab()

    return ui


def on_ui_tabs():
    return [
        (
            build_ui(),
            "Anima Merge Tools",
            "anima_merge_tools",
        )
    ]


if script_callbacks is not None:
    script_callbacks.on_ui_tabs(
        on_ui_tabs
    )