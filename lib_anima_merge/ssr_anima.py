from __future__ import annotations

import copy
import gc
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

try:
    from lora_tools import detect_lora_group
    from architecture import (
        infer_block_count_from_checkpoint_keys,
        infer_block_count_from_lora_keys,
        map_block_index,
        remap_lora_key,
    )
except ImportError:
    from .lora_tools import detect_lora_group
    from .architecture import (
        infer_block_count_from_checkpoint_keys,
        infer_block_count_from_lora_keys,
        map_block_index,
        remap_lora_key,
    )


ProgressCallback = Callable[[str, int, int], None]
_PROGRESS_PREFIX = "__ANIMA_SSR_PROGRESS__"


@dataclass(slots=True)
class SsrAnimaInput:
    path: Path
    prompt: str
    strengths: dict[int, float]
    negative_prompt: str = ""


@dataclass(slots=True)
class SsrAnimaOptions:
    loras: list[SsrAnimaInput]
    output_path: Path
    sd_scripts_path: Path
    dit_path: Path
    text_encoder_path: Path
    image_height: int = 512
    image_width: int = 512
    calibration_steps: int = 20
    seed: int = 42
    guidance_scale: float = 5.0
    flow_shift: float = 3.0
    lambda_reg: float = 1e-4
    device: str = "cuda"


def merge_anima_loras_ssr_subprocess(options: SsrAnimaOptions, progress: ProgressCallback | None = None) -> None:
    """Run SSR-Merge in a child Python process so CUDA memory is released on exit."""
    if progress is None:
        progress = lambda _message, _done, _total: None
    payload = _options_to_payload(options)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False) as handle:
        json.dump(payload, handle, ensure_ascii=False)
        request_path = handle.name
    log_tail: list[str] = []
    try:
        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--run-ssr-json", request_path],
            cwd=str(Path(__file__).resolve().parent),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert process.stdout is not None
        for line in process.stdout:
            text = line.rstrip()
            if text.startswith(_PROGRESS_PREFIX):
                try:
                    event = json.loads(text[len(_PROGRESS_PREFIX) :])
                    progress(str(event["message"]), int(event["done"]), int(event["total"]))
                    continue
                except Exception:
                    pass
            if text:
                log_tail.append(text)
                del log_tail[:-80]
        return_code = process.wait()
        if return_code != 0:
            detail = "\n".join(log_tail[-40:]).strip()
            if detail:
                raise SsrAnimaError(detail)
            raise SsrAnimaError(f"SSR-Merge subprocess failed with exit code {return_code}.")
    finally:
        try:
            os.remove(request_path)
        except OSError:
            pass


class SsrAnimaError(RuntimeError):
    pass


class _SsrRouter:
    """Official SSR-Merge router, adapted for standard 2D Anima LoRA pairs."""

    def __init__(self, loras: list[dict[str, tuple]], lambda_reg: float) -> None:
        if len(loras) != 2:
            raise SsrAnimaError("SSR-Merge requires exactly two LoRAs.")
        if lambda_reg < 0:
            raise SsrAnimaError("SSR lambda must be non-negative.")
        self.task_count = len(loras)
        self.lambda_reg = float(lambda_reg)
        self.current_task: int | None = None
        self.layers: dict[str, dict] = {}
        self._build(loras)

    def _build(self, loras: list[dict[str, tuple]]) -> None:
        import torch

        for name in sorted(set().union(*(set(item) for item in loras))):
            active_tasks = []
            a_list = []
            b_list = []
            for task_index, task_loras in enumerate(loras):
                pair = task_loras.get(name)
                if pair is None:
                    continue
                down, up = pair
                if down.ndim != 2 or up.ndim != 2 or down.shape[0] != up.shape[1]:
                    continue
                active_tasks.append(task_index)
                a_list.append(down.detach().to(torch.float32).cpu())
                b_list.append(up.detach().to(torch.float32).cpu())
            if not active_tasks:
                continue
            if len(active_tasks) == 1:
                self.layers[name] = {
                    "active_tasks": active_tasks,
                    "a_list": a_list,
                    "b_list": b_list,
                    "passthrough": True,
                }
                continue
            a_combined = torch.cat(a_list, dim=0).contiguous()
            total_rank = int(a_combined.shape[0])
            self.layers[name] = {
                "active_tasks": active_tasks,
                "a_list": a_list,
                "b_list": b_list,
                "ranks": [int(item.shape[0]) for item in a_list],
                "a_combined": a_combined,
                "g": torch.zeros((total_rank, total_rank), dtype=torch.float64),
                "q": torch.zeros((total_rank, total_rank), dtype=torch.float64),
                "count": 0,
                "passthrough": False,
            }

    def accumulate(self, name: str, x) -> None:
        import torch

        if self.current_task is None:
            return
        layer = self.layers.get(name)
        if not layer or layer["passthrough"] or self.current_task not in layer["active_tasks"]:
            return
        if not hasattr(x, "shape") or x.ndim < 1:
            return
        a_combined = layer["a_combined"]
        input_dim = int(a_combined.shape[1])
        if x.shape[-1] != input_dim:
            return
        with torch.no_grad():
            values = x.detach().reshape(-1, input_dim).transpose(0, 1).to(torch.float32)
            if values.numel() == 0:
                return
            z = a_combined.to(values.device) @ values
            layer["g"] += (z @ z.transpose(0, 1)).to("cpu", dtype=torch.float64)
            local_index = layer["active_tasks"].index(self.current_task)
            start = sum(layer["ranks"][:local_index])
            end = start + layer["ranks"][local_index]
            z_self = z[start:end, :]
            layer["q"][start:end, :] += (z_self @ z.transpose(0, 1)).to("cpu", dtype=torch.float64)
            layer["count"] += int(values.shape[1])

    def solve(self) -> dict[str, tuple]:
        import torch

        merged = {}
        for name, layer in self.layers.items():
            if layer["passthrough"]:
                down = layer["a_list"][0]
                up = layer["b_list"][0]
                merged[name] = (down, up, int(down.shape[0]))
                continue

            a_combined = layer["a_combined"]
            total_rank = int(a_combined.shape[0])
            b_combined = torch.cat(layer["b_list"], dim=1)
            count = layer["count"]
            if count <= 0:
                router = torch.eye(total_rank, dtype=torch.float32)
            else:
                gram = layer["g"] / count
                gram += torch.eye(total_rank, dtype=torch.float64) * self.lambda_reg
                guide = layer["q"] / count
                try:
                    router = torch.linalg.solve(gram, guide.transpose(0, 1)).transpose(0, 1).to(torch.float32)
                except RuntimeError:
                    router = torch.eye(total_rank, dtype=torch.float32)
            merged[name] = (a_combined, (b_combined @ router).contiguous(), total_rank)
        return merged


def merge_anima_loras_ssr(options: SsrAnimaOptions, progress: ProgressCallback | None = None) -> None:
    """Run official SSR routing with activations collected through sd-scripts Anima inference."""
    if progress is None:
        progress = lambda _message, _done, _total: None
    _validate_options(options)

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    raw_inputs = []
    result = None
    metadata: dict[str, str] = {}
    hooks = []
    networks = []
    modules = {}
    anima = None
    shared_models = None
    context = None
    context_null = None
    try:
        inference, lora_anima = _load_sd_scripts(options.sd_scripts_path)
        _initialize_anima_text_strategies(inference, options.text_encoder_path)
        progress("Loading Anima model", 0, len(options.loras) + 3)
        device = _resolve_device(options.device)
        base_args = _make_inference_args(options)
        anima = inference.load_dit_model(base_args, device)
        shared_models = inference.load_shared_models(base_args)

        target_block_count = _infer_dit_block_count(options.dit_path)
        prepared_inputs = []
        ssr_inputs = []
        for index, item in enumerate(options.loras, start=1):
            raw, loaded_metadata = _load_safetensors(item.path)
            if index == 1:
                metadata = loaded_metadata

            source_block_count = infer_block_count_from_lora_keys(raw.keys())

            normalized_raw = _remap_lora_tensors(
                raw,
                source_block_count,
                target_block_count,
            )

            normalized_strengths = _remap_strengths_to_source(
                item.strengths,
                source_block_count,
                target_block_count,
            )

            prepared_item = SsrAnimaInput(
                path=item.path,
                prompt=item.prompt,
                negative_prompt=item.negative_prompt,
                strengths=normalized_strengths,
            )

            raw_inputs.append(normalized_raw)
            prepared_inputs.append(prepared_item)
            ssr_inputs.append(
                _extract_scaled_pairs(
                    normalized_raw,
                    normalized_strengths,
                )
            )

            progress(
                f"Preparing LoRA {index}: {item.path.name}",
                index,
                len(options.loras) + 3,
            )

        router = _SsrRouter(ssr_inputs, options.lambda_reg)
        if not router.layers:
            raise SsrAnimaError("No compatible 2D Anima UNet LoRA pairs were found.")

        networks, modules = _attach_loras(anima, lora_anima, raw_inputs, prepared_inputs)
        for name, module in modules.items():
            if name not in router.layers or router.layers[name]["passthrough"]:
                continue
            hooks.append(module.register_forward_hook(_make_activation_hook(router, name)))

        for task_index, item in enumerate(options.loras):
            progress(f"SSR calibration {task_index + 1}/{len(options.loras)}: {item.path.name}", task_index + 1, len(options.loras) + 3)
            for network_index, network in enumerate(networks):
                network.set_enabled(network_index == task_index)
            router.current_task = task_index
            task_args = copy.copy(base_args)
            task_args.prompt = item.prompt
            task_args.negative_prompt = item.negative_prompt
            task_args.seed = options.seed + task_index
            context, context_null = inference.prepare_text_inputs(task_args, device, anima, shared_models)
            inference.generate_body(task_args, anima, context, context_null, device, task_args.seed)
            context = None
            context_null = None
            _release_cuda_cache(torch)

        progress("Solving SSR routers", len(options.loras) + 1, len(options.loras) + 3)
        result = _build_output(router.solve(), raw_inputs, prepared_inputs)
    finally:
        for hook in hooks:
            hook.remove()
        for network in networks:
            network.set_enabled(False)
        hooks.clear()
        networks.clear()
        modules.clear()
        context = None
        context_null = None
        shared_models = None
        anima = None
        _release_cuda_cache(torch)

    if result is None:
        raise SsrAnimaError("SSR-Merge did not produce an output LoRA.")
    metadata = dict(metadata)
    metadata["anima_lora_ssr_merge"] = (
        f"method=SSR-Merge;tasks={len(options.loras)};lambda={options.lambda_reg};"
        f"calibration_steps={options.calibration_steps};image={options.image_width}x{options.image_height}"
    )
    options.output_path.parent.mkdir(parents=True, exist_ok=True)
    progress("Saving SSR-Merge LoRA", len(options.loras) + 2, len(options.loras) + 3)
    save_file(result, str(options.output_path), metadata=metadata)
    progress("Done", len(options.loras) + 3, len(options.loras) + 3)


def _release_cuda_cache(torch_module) -> None:
    gc.collect()
    if torch_module.cuda.is_available():
        torch_module.cuda.empty_cache()
        torch_module.cuda.ipc_collect()


def _options_to_payload(options: SsrAnimaOptions) -> dict:
    return {
        "loras": [
            {
                "path": str(item.path),
                "prompt": item.prompt,
                "negative_prompt": item.negative_prompt,
                "strengths": {str(key): float(value) for key, value in item.strengths.items()},
            }
            for item in options.loras
        ],
        "output_path": str(options.output_path),
        "sd_scripts_path": str(options.sd_scripts_path),
        "dit_path": str(options.dit_path),
        "text_encoder_path": str(options.text_encoder_path),
        "image_height": int(options.image_height),
        "image_width": int(options.image_width),
        "calibration_steps": int(options.calibration_steps),
        "seed": int(options.seed),
        "guidance_scale": float(options.guidance_scale),
        "flow_shift": float(options.flow_shift),
        "lambda_reg": float(options.lambda_reg),
        "device": options.device,
    }


def _options_from_payload(payload: dict) -> SsrAnimaOptions:
    return SsrAnimaOptions(
        loras=[
            SsrAnimaInput(
                path=Path(item["path"]),
                prompt=str(item.get("prompt", "")),
                strengths={int(key): float(value) for key, value in (item.get("strengths") or {}).items()},
                negative_prompt=str(item.get("negative_prompt", "")),
            )
            for item in payload.get("loras", [])
        ],
        output_path=Path(payload["output_path"]),
        sd_scripts_path=Path(payload["sd_scripts_path"]),
        dit_path=Path(payload["dit_path"]),
        text_encoder_path=Path(payload["text_encoder_path"]),
        image_height=int(payload.get("image_height", 512)),
        image_width=int(payload.get("image_width", 512)),
        calibration_steps=int(payload.get("calibration_steps", 20)),
        seed=int(payload.get("seed", 42)),
        guidance_scale=float(payload.get("guidance_scale", 5.0)),
        flow_shift=float(payload.get("flow_shift", 3.0)),
        lambda_reg=float(payload.get("lambda_reg", 1e-4)),
        device=str(payload.get("device", "cuda")),
    )


def _run_ssr_json(path: Path) -> None:
    with path.open("r", encoding="utf-8") as handle:
        options = _options_from_payload(json.load(handle))

    def progress(message: str, done: int, total: int) -> None:
        print(
            _PROGRESS_PREFIX + json.dumps({"message": message, "done": done, "total": total}, ensure_ascii=False),
            flush=True,
        )

    merge_anima_loras_ssr(options, progress)


def _validate_options(options: SsrAnimaOptions) -> None:
    if len(options.loras) != 2:
        raise SsrAnimaError("SSR-Merge requires exactly two LoRAs.")
    for index, item in enumerate(options.loras, start=1):
        if item.path.suffix.lower() != ".safetensors" or not item.path.exists():
            raise SsrAnimaError(f"LoRA {index} must be an existing .safetensors file: {item.path}")
        if not item.prompt.strip():
            raise SsrAnimaError(f"Enter an SSR calibration prompt for LoRA {index}.")
    for label, path in (("sd-scripts", options.sd_scripts_path), ("Anima DiT", options.dit_path), ("Text Encoder", options.text_encoder_path)):
        if not path.exists():
            raise SsrAnimaError(f"{label} path does not exist: {path}")
    if options.output_path.suffix.lower() != ".safetensors":
        raise SsrAnimaError("SSR output must be a .safetensors file.")
    if options.calibration_steps < 1:
        raise SsrAnimaError("SSR calibration steps must be at least 1.")
    if options.image_height % 32 or options.image_width % 32:
        raise SsrAnimaError("SSR image height and width must be divisible by 32.")


def _load_sd_scripts(root: Path):
    root_text = str(root.resolve())
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    try:
        import anima_minimal_inference as inference
        from networks import lora_anima
    except ImportError as exc:
        raise SsrAnimaError(
            f"Could not import sd-scripts Anima inference dependencies: {exc}. "
            "Run 'install_ssr_dependencies.bat path\\to\\sd-scripts' in AnimaCPBlockMergeGUI, "
            "then restart the GUI and select that compatible sd-scripts checkout."
        ) from exc
    return inference, lora_anima


def _resolve_device(requested: str):
    import torch

    if requested.strip():
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _initialize_anima_text_strategies(inference, text_encoder_path: Path) -> None:
    """Mirror sd-scripts' main() initialization before calling its helpers directly."""
    try:
        # sd-scripts stores these as process-global singletons. The GUI can run
        # SSR-Merge repeatedly in one process, so reset before installing Anima
        # strategies for the current text encoder.
        inference.strategy_base.TokenizeStrategy._strategy = None
        inference.strategy_base.TextEncodingStrategy._strategy = None
        tokenize_strategy = inference.strategy_anima.AnimaTokenizeStrategy(
            qwen3_path=str(text_encoder_path),
            t5_tokenizer_path=None,
            qwen3_max_length=512,
            t5_max_length=512,
        )
        inference.strategy_base.TokenizeStrategy.set_strategy(tokenize_strategy)
        inference.strategy_base.TextEncodingStrategy.set_strategy(
            inference.strategy_anima.AnimaTextEncodingStrategy()
        )
    except Exception as exc:
        raise SsrAnimaError(f"Could not initialize sd-scripts Anima tokenizers: {exc}") from exc


def _make_inference_args(options: SsrAnimaOptions) -> SimpleNamespace:
    return SimpleNamespace(
        dit=str(options.dit_path),
        text_encoder=str(options.text_encoder_path),
        lora_weight=None,
        lora_multiplier=[],
        lycoris=False,
        attn_mode="torch",
        fp8=False,
        fp8_scaled=False,
        text_encoder_cpu=False,
        prompt="",
        negative_prompt="",
        image_size=[options.image_height, options.image_width],
        infer_steps=options.calibration_steps,
        guidance_scale=options.guidance_scale,
        flow_shift=options.flow_shift,
        seed=options.seed,
    )


def _infer_dit_block_count(path: Path) -> int:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as opened:
        return infer_block_count_from_checkpoint_keys(opened.keys())


def _remap_lora_tensors(
    tensors: dict,
    source_block_count: int,
    target_block_count: int,
) -> dict:
    if source_block_count == target_block_count:
        return dict(tensors)

    result = {}
    for key, tensor in tensors.items():
        remapped_key = remap_lora_key(
            key,
            source_block_count,
            target_block_count,
        )
        if remapped_key is None:
            continue
        result[remapped_key] = tensor
    return result


def _remap_strengths_to_source(
    strengths: dict[int, float],
    source_block_count: int,
    target_block_count: int,
) -> dict[int, float]:
    """Return strengths indexed for the remapped target architecture."""
    if source_block_count == target_block_count:
        return dict(strengths)

    result = {}
    for target_index in range(target_block_count):
        source_index = map_block_index(
            target_index,
            target_block_count,
            source_block_count,
        )
        result[target_index] = (
            float(strengths.get(source_index, 0.0))
            if source_index is not None
            else 0.0
        )
    return result



def _load_safetensors(path: Path) -> tuple[dict, dict[str, str]]:
    from safetensors import safe_open

    tensors = {}
    with safe_open(str(path), framework="pt", device="cpu") as opened:
        metadata = dict(opened.metadata() or {})
        for key in opened.keys():
            tensors[key] = opened.get_tensor(key)
    return tensors, metadata


def _extract_scaled_pairs(tensors: dict, strengths: dict[int, float]) -> dict[str, tuple]:
    pairs = {}
    for key, down in tensors.items():
        if not key.endswith(".lora_down.weight") or down.ndim != 2:
            continue
        name = key[: -len(".lora_down.weight")]
        up = tensors.get(name + ".lora_up.weight")
        if up is None or up.ndim != 2 or down.shape[0] != up.shape[1]:
            continue
        group, block = detect_lora_group(name)
        if group != "net_blocks" or block is None:
            continue
        strength = max(0.0, min(1.0, float(strengths.get(block, 0.0))))
        if strength <= 0.0:
            continue
        alpha_tensor = tensors.get(name + ".alpha")
        alpha = float(alpha_tensor.item()) if alpha_tensor is not None else float(down.shape[0])
        pairs[name] = (down, up * (strength * alpha / float(down.shape[0])))
    return pairs


def _attach_loras(anima, lora_anima, raw_inputs: list[dict], inputs: list[SsrAnimaInput]):
    networks = []
    modules = {}
    for raw, item in zip(raw_inputs, inputs):
        calibration_state = _calibration_state(raw, item.strengths)
        network, _ = lora_anima.create_network_from_weights(
            1.0,
            "",
            None,
            [],
            anima,
            weights_sd=calibration_state,
            for_inference=True,
        )
        network.load_state_dict(calibration_state, strict=False)
        network.apply_to([], anima, apply_text_encoder=False, apply_unet=True)
        # apply_to registers the LoRA modules on the network; then match the DiT device and dtype.
        anima_parameter = next(anima.parameters())
        network.to(device=anima_parameter.device, dtype=anima_parameter.dtype)
        network.set_enabled(False)
        networks.append(network)
        for lora in network.unet_loras:
            modules.setdefault(lora.lora_name, lora.org_module_ref[0])
    return networks, modules


def _calibration_state(raw: dict, strengths: dict[int, float]) -> dict:
    result = {}
    for key, tensor in raw.items():
        if not key.startswith("lora_unet_"):
            continue
        name = key.split(".", 1)[0]
        group, block = detect_lora_group(name)
        if group != "net_blocks" or block is None:
            continue
        strength = max(0.0, min(1.0, float(strengths.get(block, 0.0))))
        if strength <= 0.0:
            continue
        if key.endswith(".lora_up.weight"):
            result[key] = tensor * strength
        else:
            result[key] = tensor
    return result


def _make_activation_hook(router: _SsrRouter, name: str):
    def hook(_module, inputs, _output):
        if inputs:
            router.accumulate(name, inputs[0])

    return hook


def _build_output(merged_pairs: dict[str, tuple], raw_inputs: list[dict], inputs: list[SsrAnimaInput]) -> dict:
    import torch

    result = {}
    processed = set()
    for name, (down, up, alpha) in merged_pairs.items():
        down_key = name + ".lora_down.weight"
        up_key = name + ".lora_up.weight"
        alpha_key = name + ".alpha"
        first_dtype = _first_module_dtype(name, raw_inputs) or down.dtype
        result[down_key] = down.contiguous().to(first_dtype)
        result[up_key] = up.contiguous().to(first_dtype)
        result[alpha_key] = torch.tensor(float(alpha), dtype=torch.float32)
        processed.update((down_key, up_key, alpha_key))

    for key in sorted(set().union(*(set(raw) for raw in raw_inputs))):
        if key in processed:
            continue
        merged = None
        expected_shape = None
        for raw, item in zip(raw_inputs, inputs):
            tensor = raw.get(key)
            if tensor is None:
                continue
            if expected_shape is None:
                expected_shape = tensor.shape
            elif tensor.shape != expected_shape:
                continue
            group, block = detect_lora_group(key)
            strength = float(item.strengths.get(block, 0.0)) if group == "net_blocks" and block is not None else 1.0
            if strength <= 0.0:
                continue
            weighted = tensor.to("cpu") * strength
            merged = weighted if merged is None else merged + weighted
        if merged is not None:
            result[key] = merged
    return result


def _first_module_dtype(name: str, raw_inputs: list[dict]):
    key = name + ".lora_down.weight"
    for raw in raw_inputs:
        tensor = raw.get(key)
        if tensor is not None:
            return tensor.dtype
    return None


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--run-ssr-json":
        _run_ssr_json(Path(sys.argv[2]))
    else:
        raise SystemExit("Usage: python ssr_anima.py --run-ssr-json path\\to\\request.json")
