"""Collect FP32 and INT6 task tensors for Exp04.

This script only collects tensors. It does not compute sensitivity scores,
evaluate AP, or allocate bit widths.
"""

import argparse
import copy
import csv
import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_SEED = 3

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import main as baseline_main  # noqa: E402
from mqbench.quant_model import quant_model  # noqa: E402
from mqbench.utils.state import enable_calibration, enable_quantization  # noqa: E402
from rtdetr.misc import dist  # noqa: E402
from rtdetr.model_solver import config_model, config_solver  # noqa: E402
from rtdetr.nn.utils import inverse_sigmoid  # noqa: E402
from utils.fuse import fuse_model  # noqa: E402


MANIFEST_FIELDS = [
    "model_type",
    "batch_index",
    "module_name",
    "tensor_shape",
    "tensor_file",
    "checkpoint",
    "bit_width",
]


def resolve_project_path(path_value):
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def set_reproducible_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path, checkpoint_path):
    with config_path.open("r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    if cfg is None:
        raise ValueError(f"Empty config file: {config_path}")
    cfg["tuning"] = None
    cfg["resume"] = str(checkpoint_path)
    return cfg


def build_fp32_model(cfg):
    model = config_model(cfg)
    solver = config_solver(cfg, model)
    if cfg["resume"]:
        print(f"[FP32] resume from {cfg['resume']}")
        solver.resume(cfg["resume"])

    fp32_model = solver.ema.module if solver.ema else solver.model
    fuse_model(fp32_model)
    fp32_model.to(solver.device)
    fp32_model.eval()
    return fp32_model, solver


def build_int6_model(fp32_model, solver):
    """Use the existing baseline replacement/calibration/enable sequence."""
    int6_model = copy.deepcopy(fp32_model)
    quant_model(
        int6_model,
        baseline_main.qconfig,
        baseline_main.preserve_modules,
    )
    solver.setup(int6_model)
    enable_calibration(int6_model)
    solver.calib()
    enable_quantization(int6_model)

    int6_model = dist.de_parallel(solver.model)
    int6_model.eval()
    return int6_model


class TaskTensorCollector:
    """Save selected forward tensors and write their manifest."""

    def __init__(self, model_type, output_dir, checkpoint, bit_width):
        self.model_type = model_type
        self.output_dir = output_dir
        self.checkpoint = str(checkpoint)
        self.bit_width = bit_width
        self.batch_index = None
        self.rows = []
        self.triggered = set()
        self.expected_modules = set()
        self.handles = []
        self.current_reference = None
        self.decoder_hidden_shapes = {}
        self.decoder_layer_logits = {}
        self.decoder_layer_boxes = {}
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_name(module_name):
        return re.sub(r"[^A-Za-z0-9_-]+", "_", module_name).strip("_")

    def start_batch(self, batch_index):
        self.batch_index = batch_index
        self.triggered.clear()
        self.current_reference = None
        self.decoder_hidden_shapes.clear()
        self.decoder_layer_logits.clear()
        self.decoder_layer_boxes.clear()

    def save_tensor(self, module_name, tensor):
        if self.batch_index is None:
            raise RuntimeError("start_batch() must be called before model forward")
        if not torch.is_tensor(tensor):
            raise TypeError(
                f"Hook output for {module_name} is not a tensor: "
                f"{type(tensor).__name__}"
            )

        detached = tensor.detach().cpu()
        filename = (
            f"batch_{self.batch_index:04d}__{self._safe_name(module_name)}.pt"
        )
        torch.save(detached, self.output_dir / filename)
        self.rows.append(
            {
                "model_type": self.model_type,
                "batch_index": self.batch_index,
                "module_name": module_name,
                "tensor_shape": json.dumps(list(detached.shape)),
                "tensor_file": filename,
                "checkpoint": self.checkpoint,
                "bit_width": self.bit_width,
            }
        )
        self.triggered.add(module_name)

    def register(self, model):
        backbone_names = ("backbone.P3", "backbone.P4", "backbone.P5")
        self.expected_modules.update(backbone_names)

        def backbone_hook(_module, _inputs, output):
            if not isinstance(output, (list, tuple)) or len(output) != 3:
                length = len(output) if isinstance(output, (list, tuple)) else "n/a"
                raise RuntimeError(
                    "Expected PResNet to return three P3/P4/P5 tensors, "
                    f"got {type(output).__name__} with length {length}"
                )
            for name, tensor in zip(backbone_names, output):
                self.save_tensor(name, tensor)

        self.handles.append(model.backbone.register_forward_hook(backbone_hook))

        memory_name = "encoder.memory"
        self.expected_modules.add(memory_name)

        transformer_decoder = model.decoder.decoder
        if model.training or transformer_decoder.training:
            raise RuntimeError("Task tensor collection requires model.eval()")
        if transformer_decoder.eval_idx != len(transformer_decoder.layers) - 1:
            raise RuntimeError(
                "Layer-specific collection expects eval_idx to be the final "
                f"decoder layer, got {transformer_decoder.eval_idx}"
            )

        score_heads = model.decoder.dec_score_head
        bbox_heads = model.decoder.dec_bbox_head
        if not (
            len(transformer_decoder.layers) == len(score_heads) == len(bbox_heads)
        ):
            raise RuntimeError(
                "Decoder layer/score-head/bbox-head counts do not match: "
                f"{len(transformer_decoder.layers)}/"
                f"{len(score_heads)}/{len(bbox_heads)}"
            )

        def decoder_pre_hook(_module, inputs):
            if len(inputs) < 3:
                raise RuntimeError(
                    "TransformerDecoder did not receive reference points and memory"
                )
            self.current_reference = torch.sigmoid(inputs[1].detach())
            self.save_tensor(memory_name, inputs[2])

        self.handles.append(
            transformer_decoder.register_forward_pre_hook(decoder_pre_hook)
        )

        for layer_index, layer in enumerate(transformer_decoder.layers):
            module_name = f"decoder.decoder.layers.{layer_index}"
            logits_name = f"decoder.layer.{layer_index}.logits"
            boxes_name = f"decoder.layer.{layer_index}.boxes"
            self.expected_modules.update((module_name, logits_name, boxes_name))

            def layer_hook(
                _module,
                _inputs,
                output,
                index=layer_index,
                name=module_name,
            ):
                if output.ndim != 3:
                    raise ValueError(
                        f"Expected {name} shape [B, Q, C], got {tuple(output.shape)}"
                    )
                self.decoder_hidden_shapes[index] = tuple(output.shape[:2])
                self.save_tensor(name, output)

                # In eval mode RT-DETR only invokes score_head[eval_idx]. Invoke
                # earlier lightweight score heads here, while keeping exactly one
                # complete model/backbone/encoder/decoder forward per batch.
                if index != transformer_decoder.eval_idx:
                    score_heads[index](output)

            self.handles.append(layer.register_forward_hook(layer_hook))

            def score_hook(
                _module,
                _inputs,
                output,
                index=layer_index,
                name=logits_name,
            ):
                expected_leading = self.decoder_hidden_shapes.get(index)
                if output.ndim != 3 or tuple(output.shape[:2]) != expected_leading:
                    raise ValueError(
                        f"Unexpected {name} shape {tuple(output.shape)}; "
                        f"expected leading dimensions {expected_leading}"
                    )
                self.decoder_layer_logits[index] = output.detach()
                self.save_tensor(name, output)

            self.handles.append(score_heads[layer_index].register_forward_hook(score_hook))

            def bbox_hook(
                _module,
                _inputs,
                output,
                index=layer_index,
                name=boxes_name,
            ):
                expected_leading = self.decoder_hidden_shapes.get(index)
                if (
                    self.current_reference is None
                    or output.ndim != 3
                    or tuple(output.shape[:2]) != expected_leading
                    or output.shape[-1] != 4
                ):
                    raise ValueError(
                        f"Unexpected {name} bbox delta shape {tuple(output.shape)}; "
                        f"expected {expected_leading} + (4,)"
                    )
                boxes = torch.sigmoid(
                    output + inverse_sigmoid(self.current_reference)
                )
                self.decoder_layer_boxes[index] = boxes.detach()
                self.save_tensor(name, boxes)
                self.current_reference = boxes.detach()

            self.handles.append(bbox_heads[layer_index].register_forward_hook(bbox_hook))

        prediction_names = ("decoder.pred_logits", "decoder.pred_boxes")
        self.expected_modules.update(prediction_names)

        def prediction_hook(_module, _inputs, output):
            if not isinstance(output, dict):
                raise TypeError("RTDETRTransformer output must be a dict")
            for key, name in zip(("pred_logits", "pred_boxes"), prediction_names):
                if key not in output:
                    raise KeyError(f"RTDETRTransformer output is missing {key}")
                self.save_tensor(name, output[key])

            final_index = transformer_decoder.eval_idx
            final_logits = self.decoder_layer_logits.get(final_index)
            final_boxes = self.decoder_layer_boxes.get(final_index)
            if final_logits is None or not torch.allclose(
                final_logits, output["pred_logits"], rtol=1e-5, atol=1e-6
            ):
                raise RuntimeError(
                    "Collected final decoder-layer logits do not match pred_logits"
                )
            if final_boxes is None or not torch.allclose(
                final_boxes, output["pred_boxes"], rtol=1e-5, atol=1e-6
            ):
                raise RuntimeError(
                    "Collected final decoder-layer boxes do not match pred_boxes"
                )

        self.handles.append(model.decoder.register_forward_hook(prediction_hook))

    def verify_batch(self):
        missing = sorted(self.expected_modules - self.triggered)
        if missing:
            raise RuntimeError(
                f"{self.model_type} hooks did not trigger for: {', '.join(missing)}"
            )
        print(
            f"[{self.model_type.upper()}] batch {self.batch_index}: "
            f"saved {len(self.triggered)} tensors"
        )

    def write_manifest(self):
        manifest_path = self.output_dir / "manifest.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)
        return manifest_path

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def collect_batches(fp32_model, int6_model, solver, num_batches, output_dir, checkpoint):
    fp32_collector = TaskTensorCollector(
        "fp32", output_dir / "fp32_outputs", checkpoint, 32
    )
    int6_collector = TaskTensorCollector(
        "int6", output_dir / "int6_outputs", checkpoint, 6
    )
    fp32_collector.register(fp32_model)
    int6_collector.register(int6_model)

    val_loader = dist.warp_loader(
        solver.val_dataloader,
        shuffle=solver.val_dataloader.shuffle,
    )
    completed_batches = 0
    try:
        with torch.no_grad():
            for batch_index, (samples, _targets) in enumerate(val_loader):
                if batch_index >= num_batches:
                    break
                samples = samples.to(solver.device)

                fp32_collector.start_batch(batch_index)
                fp32_model(samples)
                fp32_collector.verify_batch()

                int6_collector.start_batch(batch_index)
                int6_model(samples)
                int6_collector.verify_batch()
                completed_batches += 1
    finally:
        fp32_collector.close()
        int6_collector.close()
        fp32_manifest = fp32_collector.write_manifest()
        int6_manifest = int6_collector.write_manifest()

    if completed_batches != num_batches:
        raise RuntimeError(
            f"Requested {num_batches} batches but collected {completed_batches}"
        )
    print(f"[OK] FP32 manifest: {fp32_manifest}")
    print(f"[OK] INT6 manifest: {int6_manifest}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Collect FP32 and INT6 task tensors for Exp04"
    )
    parser.add_argument("--config", default="configs/baseline_int6.yml")
    parser.add_argument(
        "--checkpoint",
        default="pre_model/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth",
    )
    parser.add_argument("--num-batches", type=int, default=1)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_batches < 1:
        raise ValueError("--num-batches must be at least 1")

    config_path = resolve_project_path(args.config)
    checkpoint_path = resolve_project_path(args.checkpoint)
    output_dir = resolve_project_path(args.output_dir)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    set_reproducible_seed(DEFAULT_SEED)
    os.chdir(PROJECT_ROOT)
    cfg = load_config(config_path, checkpoint_path)
    fp32_model, solver = build_fp32_model(cfg)
    int6_model = build_int6_model(fp32_model, solver)
    collect_batches(
        fp32_model,
        int6_model,
        solver,
        args.num_batches,
        output_dir,
        checkpoint_path,
    )
    print("[SUCCESS] FP32 and INT6 tensor collection completed")


if __name__ == "__main__":
    main()
