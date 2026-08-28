# Anima Merge Tools (Forge Neo extension)

This is a Forge Neo (stable-diffusion-webui Forge) extension port of
**AnimaCPBlockMergeGUI**, a standalone Tkinter tool for merging Anima
DiT/UNet checkpoints and LoRAs. All the original merge math is unchanged —
it lives in `lib_anima_merge/` (a straight copy of `merge_engine.py`,
`lora_engine.py`, `lora_tools.py`, `ssr_anima.py`, `inspect_anima_blocks.py`
from the original tool). `scripts/anima_merge_tools.py` replaces the Tkinter
GUI with a Gradio tab registered via `script_callbacks.on_ui_tabs`, so it
runs inside the webui instead of as a separate desktop app.

## Install

1. Copy this folder into your Forge Neo `extensions/` directory, e.g.:
   ```
   stable-diffusion-webui-forge/extensions/anima-merge-tools-forge/
   ```
2. Restart the webui (or use "Apply and restart UI" from the Extensions tab).
3. A new **Anima Merge Tools** tab appears at the top level, next to txt2img
   / img2img.

No extra pip packages are required for the core tabs — Forge already ships
`torch`, `numpy`, and `safetensors`, which is all `merge_engine.py`,
`lora_engine.py`, and `lora_tools.py` need.

### SSR-Merge tab (optional)

The **SSR-Merge** tab requires a local `sd-scripts` checkout with Anima
inference support, plus `accelerate`, `diffusers`, `einops`, and
`transformers` importable from Forge's Python environment. If those aren't
installed, every other tab still works; SSR-Merge will just fail with an
import error when you run it. Install matching versions into Forge's venv
(see the original tool's `requirements.txt` for versions that were tested
together) if you want to use it.

## Tabs

- **Checkpoint Merge** — merge up to three Anima checkpoints globally
  (Simple), or two checkpoints with a per-block ratio (Hierarchical).
- **LoRA Merge** — merge two or three UNet LoRAs globally or per block.
- **SSR-Merge** — merge two UNet LoRAs with SSR activation-routing
  calibration (advanced, see above).
- **NP-LoRA** — fuse one Content LoRA and one Style LoRA with null-space
  projection.
- **LoRA Analyze** — inspect a LoRA's metadata/key layout, or analyze its
  per-block/per-layer strengths.
- **Checkpoint + LoRA** — bake a UNet LoRA into a checkpoint, globally or
  per block.
- **LoRA Block Filter** — drop selected `net.blocks.N` tensors (and/or
  layer types) from a LoRA and save the result.
- **Checkpoint Key Conversion** — rewrite a checkpoint's UNet key prefixes
  (`net.*` \u2194 `model.diffusion_model.*`) without touching tensor values.

## Notes on this port

- File paths are typed directly (as in the original tool) rather than
  uploaded through the browser, since checkpoints/LoRAs are large local
  files. Paste an absolute path to a `.safetensors` file.
- Each merge runs in a background thread; the Status box streams progress
  and shows `Done.` or `ERROR: ...` when finished.
- The original desktop app's `merge_history.json` "restore last settings /
  tab history" feature was left out of this port to keep the extension
  focused on the merge tools themselves.
- The dynamic "add another LoRA row" list from the original LoRA Merge tab
  was replaced with a fixed 3-slot layout (leave a path blank to skip a
  slot; at least two are required).
