#!/usr/bin/env python3
"""Export pretrained ReID CDNet checkpoints to simplified ONNX model pairs."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import onnx
import onnxruntime as ort
import onnxsim
import torch


FASTERREID_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = FASTERREID_ROOT.parent
TOOLS_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = FASTERREID_ROOT / "configs" / "inference.yml"
DEFAULT_DATASET = "msmt17"
SUPPORTED_DATASETS = ("msmt17", "dukemtmc", "market1501")
DATASET_DISPLAY_NAMES = {
    "msmt17": "MSMT17",
    "dukemtmc": "DukeMTMC-reID",
    "market1501": "Market1501",
}
DEFAULT_CHECKPOINT_NAME = "cdnet_top2_pretrained.pth"
MARKET1501_LEGACY_UNUSED_KEYS = frozenset(
    {
        "base.conv1x1.op.0.weight",
        "base.conv1x1.op.1.weight",
        "base.conv1x1.op.1.bias",
        "base.conv1x1.op.1.running_mean",
        "base.conv1x1.op.1.running_var",
        "base.conv1x1.op.1.num_batches_tracked",
    }
)
DEFAULT_INPUT_SIZE = (256, 128)
DEFAULT_OPSET = 17

sys.path.insert(0, str(FASTERREID_ROOT))
sys.path.insert(0, str(TOOLS_ROOT))

from config import cfg as base_cfg  # noqa: E402
from model import build_model  # noqa: E402
from onnx_batch import (  # noqa: E402
    DynamicAudit,
    canonicalize_fixed_reshape_targets,
    derive_dynamic_source,
    finalize_dynamic_model,
    materialize_fixed_value_info,
    validate_fixed_reshape_targets,
    validate_public_shapes,
    validate_reshape_pairs,
)


@dataclass(frozen=True)
class ExportResult:
    fixed_destination: Path
    fixed_staged_path: Path
    dynamic_destination: Path
    dynamic_staged_path: Path
    output_shape: tuple[int, ...]
    fixed_max_absolute_error: float
    dynamic_batch1_max_absolute_error: float
    dynamic_batch2_max_absolute_error: float
    audit: DynamicAudit


def parse_input_size(value: str) -> tuple[int, int]:
    """Parse HEIGHTxWIDTH while accepting an ASCII or Unicode multiplication sign."""
    normalized = value.lower().replace("×", "x")
    try:
        height_text, width_text = normalized.split("x", maxsplit=1)
        height, width = int(height_text), int(width_text)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            f"invalid input size {value!r}; use HEIGHTxWIDTH (for example, 256x128)"
        ) from error

    if height <= 0 or width <= 0:
        raise argparse.ArgumentTypeError("input height and width must be positive")
    return height, width


def unique_sizes(sizes: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    return list(dict.fromkeys(sizes))


def default_checkpoint(dataset: str) -> Path:
    return FASTERREID_ROOT / "inference" / dataset / DEFAULT_CHECKPOINT_NAME


def load_state_dict(checkpoint: Path) -> OrderedDict[str, torch.Tensor]:
    try:
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except TypeError as error:
        raise RuntimeError(
            "the installed PyTorch is too old for safe weights-only checkpoint loading"
        ) from error

    if not isinstance(state_dict, (dict, OrderedDict)):
        raise TypeError(
            f"expected a state_dict in {checkpoint}, got {type(state_dict).__name__}"
        )
    if state_dict and all(key.startswith("module.") for key in state_dict):
        state_dict = OrderedDict(
            (key.removeprefix("module."), value)
            for key, value in state_dict.items()
        )
    return OrderedDict(state_dict)


def infer_num_classes(state_dict: OrderedDict[str, torch.Tensor]) -> int:
    classifier_keys = (
        "neck.local_classifier.weight",
        "neck.global_classifier.weight",
    )
    class_counts = {
        int(state_dict[key].shape[0]) for key in classifier_keys if key in state_dict
    }
    if len(class_counts) != 1:
        raise ValueError(
            "could not infer one class count from the local/global classifier weights"
        )
    return class_counts.pop()


def build_cdnet(
    checkpoint: Path,
    config_path: Path,
    dataset: str,
) -> tuple[torch.nn.Module, int, tuple[str, ...]]:
    state_dict = load_state_dict(checkpoint)
    num_classes = infer_num_classes(state_dict)

    cfg = base_cfg.clone()
    cfg.merge_from_file(str(config_path))
    cfg.defrost()
    cfg.MODEL.DEVICE = "cpu"
    cfg.MODEL.NAME = "cdnet"
    cfg.MODEL.PARALLEL = False
    cfg.MODEL.PRETRAIN_PATH = ""
    cfg.MODEL.IMAGENET_CKPT = ""
    cfg.DATA.DATASET = dataset
    cfg.freeze()

    model = build_model(cfg, num_classes)
    incompatible = model.load_state_dict(state_dict, strict=False)
    missing_keys = tuple(sorted(incompatible.missing_keys))
    unexpected_keys = set(incompatible.unexpected_keys)
    allowed_unexpected_keys = (
        MARKET1501_LEGACY_UNUSED_KEYS if dataset == "market1501" else frozenset()
    )
    unsupported_keys = tuple(sorted(unexpected_keys - allowed_unexpected_keys))
    if missing_keys or unsupported_keys:
        raise RuntimeError(
            "checkpoint does not match the selected CDNet model: "
            f"missing={missing_keys}, unsupported={unsupported_keys}"
        )
    ignored_keys = tuple(sorted(unexpected_keys & allowed_unexpected_keys))
    model.eval()
    return model, num_classes, ignored_keys


def assert_public_shapes(
    model: onnx.ModelProto, height: int, width: int
) -> tuple[int, ...]:
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        raise RuntimeError("the exported graph must have exactly one input and one output")

    def concrete_shape(value_info: onnx.ValueInfoProto) -> tuple[int, ...]:
        dimensions = value_info.type.tensor_type.shape.dim
        if any(not dimension.HasField("dim_value") for dimension in dimensions):
            raise RuntimeError(f"{value_info.name!r} does not have a fully fixed shape")
        return tuple(int(dimension.dim_value) for dimension in dimensions)

    input_shape = concrete_shape(model.graph.input[0])
    output_shape = concrete_shape(model.graph.output[0])
    expected_input = (1, 3, height, width)
    if input_shape != expected_input:
        raise RuntimeError(
            f"unexpected ONNX input shape: got {input_shape}, expected {expected_input}"
        )
    if len(output_shape) != 2 or output_shape[0] != 1:
        raise RuntimeError(f"unexpected ONNX output shape: {output_shape}")
    return output_shape


def add_metadata(
    model: onnx.ModelProto,
    checkpoint: Path,
    dataset: str,
    height: int,
    width: int,
    opset: int,
    batch_contract: str,
    derived_from: str | None = None,
) -> None:
    metadata = {
        "architecture": "CDNet",
        "checkpoint": checkpoint.name,
        "dataset": DATASET_DISPLAY_NAMES[dataset],
        "dataset_id": dataset,
        "input_layout": "NCHW",
        "input_dtype": "float32",
        "input_size": f"{height}x{width}",
        "input_color": "RGB",
        "input_normalization": (
            "scale pixels to [0,1], then mean=[0.485,0.456,0.406], "
            "std=[0.229,0.224,0.225]"
        ),
        "output": "768-dimensional, non-L2-normalized ReID embedding",
        "opset": str(opset),
        "simplified_by": f"onnxsim {onnxsim.__version__}",
        "batch_contract": batch_contract,
    }
    if derived_from is not None:
        metadata["derived_from"] = derived_from
    del model.metadata_props[:]
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value


def validate_numerics(
    onnx_path: Path,
    input_tensor: torch.Tensor,
    expected: np.ndarray,
) -> tuple[float, float]:
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"images": input_tensor.numpy()})[0]
    if actual.shape != expected.shape:
        raise RuntimeError(
            f"ONNX output shape {actual.shape} differs from PyTorch {expected.shape}"
        )
    if not np.isfinite(actual).all():
        raise RuntimeError("ONNX Runtime produced non-finite output values")

    absolute_error = np.abs(actual - expected)
    max_absolute_error = float(absolute_error.max(initial=0.0))
    denominator = np.maximum(np.abs(expected), 1.0e-8)
    max_relative_error = float((absolute_error / denominator).max(initial=0.0))
    try:
        np.testing.assert_allclose(actual, expected, rtol=1.0e-4, atol=1.0e-5)
    except AssertionError as error:
        raise RuntimeError(
            "ONNX Runtime parity check failed: "
            f"max_abs_error={max_absolute_error:.6g}, "
            f"max_rel_error={max_relative_error:.6g}"
        ) from error
    return max_absolute_error, max_relative_error


def validate_standard_onnx(model: onnx.ModelProto, opset: int) -> None:
    onnx.checker.check_model(model, full_check=True)
    unexpected_domains = sorted(
        {
            node.domain
            for node in model.graph.node
            if node.domain not in ("", "ai.onnx")
        }
    )
    if unexpected_domains:
        raise RuntimeError(f"unexpected custom operator domains: {unexpected_domains}")

    imported_opsets = {
        item.domain or "ai.onnx": int(item.version) for item in model.opset_import
    }
    if imported_opsets.get("ai.onnx") != opset:
        raise RuntimeError(
            f"exported opset is {imported_opsets.get('ai.onnx')}, expected {opset}"
        )


def export_one(
    model: torch.nn.Module,
    checkpoint: Path,
    dataset: str,
    output_dir: Path,
    temporary_dir: Path,
    height: int,
    width: int,
    opset: int,
) -> ExportResult:
    fixed_input_shape = f"1x3x{height}x{width}"
    dynamic_input_shape = f"Nx3x{height}x{width}"
    fixed_basename = (
        f"{checkpoint.stem}_{dataset}_{fixed_input_shape}_opset{opset}.onnx"
    )
    dynamic_basename = (
        f"{checkpoint.stem}_{dataset}_{dynamic_input_shape}_opset{opset}.onnx"
    )
    fixed_destination = output_dir / fixed_basename
    dynamic_destination = output_dir / dynamic_basename
    raw_path = temporary_dir / f"{fixed_destination.stem}.raw.onnx"
    fixed_staged_path = temporary_dir / fixed_destination.name
    dynamic_staged_path = temporary_dir / dynamic_destination.name

    generator = torch.Generator(device="cpu")
    generator.manual_seed(20260801 + height * 1000 + width)
    input_tensor = torch.randn((1, 3, height, width), generator=generator)
    with torch.inference_mode():
        expected = model(input_tensor).detach().cpu().numpy()

    with torch.inference_mode():
        torch.onnx.export(
            model,
            input_tensor,
            str(raw_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["images"],
            output_names=["embeddings"],
            dynamo=False,
        )

    raw_model = onnx.load(str(raw_path))
    onnx.checker.check_model(raw_model, full_check=True)

    # Phase A: complete and validate the fixed batch-1 graph first.
    fixed_model, simplified_ok = onnxsim.simplify(raw_model, check_n=3)
    if not simplified_ok:
        raise RuntimeError(f"initial fixed onnxsim failed for {height}x{width}")
    fixed_model, canonical_reshape_count = canonicalize_fixed_reshape_targets(
        fixed_model
    )
    fixed_model, simplified_ok = onnxsim.simplify(fixed_model, check_n=3)
    if not simplified_ok:
        raise RuntimeError(f"final fixed onnxsim failed for {height}x{width}")
    final_reshape_count = validate_fixed_reshape_targets(fixed_model)
    if final_reshape_count != canonical_reshape_count:
        raise RuntimeError(
            "fixed Reshape node count changed during final simplification: "
            f"{canonical_reshape_count} -> {final_reshape_count}"
        )
    fixed_model = materialize_fixed_value_info(fixed_model)
    add_metadata(
        fixed_model,
        checkpoint,
        dataset,
        height,
        width,
        opset,
        batch_contract="fixed 1",
    )
    validate_standard_onnx(fixed_model, opset)
    output_shape = assert_public_shapes(fixed_model, height, width)
    onnx.save_model(fixed_model, str(fixed_staged_path))

    fixed_model = onnx.load(str(fixed_staged_path))
    validate_standard_onnx(fixed_model, opset)
    assert_public_shapes(fixed_model, height, width)
    fixed_max_abs, _ = validate_numerics(fixed_staged_path, input_tensor, expected)

    # Phase B: derive symbolic N only from the finalized fixed artifact.
    dynamic_source = derive_dynamic_source(fixed_model, batch_symbol="N")
    add_metadata(
        dynamic_source,
        checkpoint,
        dataset,
        height,
        width,
        opset,
        batch_contract="symbolic N",
        derived_from=fixed_destination.name,
    )
    dynamic_model, audit = finalize_dynamic_model(
        fixed_model,
        dynamic_source,
        batch_symbol="N",
        validation_batch_size=2,
    )
    validate_standard_onnx(dynamic_model, opset)
    onnx.save_model(dynamic_model, str(dynamic_staged_path))

    dynamic_model = onnx.load(str(dynamic_staged_path))
    validate_standard_onnx(dynamic_model, opset)
    validate_public_shapes(fixed_model, dynamic_model, batch_symbol="N")
    if validate_reshape_pairs(fixed_model, dynamic_model) != audit.reshape_nodes:
        raise RuntimeError("dynamic Reshape audit changed after serialization")

    dynamic_batch1_max_abs, _ = validate_numerics(
        dynamic_staged_path,
        input_tensor,
        expected,
    )
    batch2_generator = torch.Generator(device="cpu")
    batch2_generator.manual_seed(20260802 + height * 1000 + width)
    batch2_tensor = torch.randn((2, 3, height, width), generator=batch2_generator)
    with torch.inference_mode():
        batch2_expected = model(batch2_tensor).detach().cpu().numpy()
    dynamic_batch2_max_abs, _ = validate_numerics(
        dynamic_staged_path,
        batch2_tensor,
        batch2_expected,
    )

    return ExportResult(
        fixed_destination=fixed_destination,
        fixed_staged_path=fixed_staged_path,
        dynamic_destination=dynamic_destination,
        dynamic_staged_path=dynamic_staged_path,
        output_shape=output_shape,
        fixed_max_absolute_error=fixed_max_abs,
        dynamic_batch1_max_absolute_error=dynamic_batch1_max_abs,
        dynamic_batch2_max_absolute_error=dynamic_batch2_max_abs,
        audit=audit,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export paired fixed-batch-1 and symbolic-N ONNX models from the "
            "pretrained CDNet checkpoint for a selected ReID dataset. Both "
            "stages use onnxsim."
        )
    )
    parser.add_argument(
        "--dataset",
        choices=SUPPORTED_DATASETS,
        default=DEFAULT_DATASET,
        help="ReID dataset used for model construction and default paths (default: msmt17)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "checkpoint path (default: FasterReID/inference/DATASET/"
            "cdnet_top2_pretrained.pth)"
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"model config path (default: {DEFAULT_CONFIG.relative_to(REPOSITORY_ROOT)})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="output directory (default: the checkpoint directory)",
    )
    parser.add_argument(
        "--input-size",
        dest="input_sizes",
        action="extend",
        nargs="+",
        type=parse_input_size,
        default=None,
        metavar="HEIGHTxWIDTH",
        help="one or more fixed input sizes (default: 256x128)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=DEFAULT_OPSET,
        help="ONNX opset passed to PyTorch (default: 17)",
    )
    args = parser.parse_args()
    if args.opset <= 0:
        parser.error("--opset must be a positive integer")
    return args


def main() -> None:
    args = parse_args()
    dataset = args.dataset
    checkpoint = (
        args.checkpoint.expanduser().resolve()
        if args.checkpoint is not None
        else default_checkpoint(dataset).resolve()
    )
    config_path = args.config.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else checkpoint.parent
    )
    input_sizes = unique_sizes(args.input_sizes or [DEFAULT_INPUT_SIZE])

    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    if not config_path.is_file():
        raise FileNotFoundError(f"config not found: {config_path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(20260801)
    torch.set_grad_enabled(False)
    model, num_classes, ignored_keys = build_cdnet(checkpoint, config_path, dataset)
    print(
        f"Loaded {checkpoint} "
        f"(dataset={dataset}, classes={num_classes})"
    )
    if ignored_keys:
        print(
            "Ignored verified legacy checkpoint keys not used by the current "
            f"forward graph: {', '.join(ignored_keys)}"
        )

    completed: list[ExportResult] = []
    with tempfile.TemporaryDirectory(prefix=".onnx-export-", dir=output_dir) as directory:
        temporary_dir = Path(directory)
        for height, width in input_sizes:
            print(f"Exporting {height}x{width} with opset {args.opset} ...")
            result = export_one(
                model=model,
                checkpoint=checkpoint,
                dataset=dataset,
                output_dir=output_dir,
                temporary_dir=temporary_dir,
                height=height,
                width=width,
                opset=args.opset,
            )
            completed.append(result)

        for result in completed:
            os.replace(result.fixed_staged_path, result.fixed_destination)
            os.replace(result.dynamic_staged_path, result.dynamic_destination)

    for result in completed:
        print(
            f"Wrote {result.fixed_destination} | batch=1 | "
            f"output={result.output_shape} | onnxsim=ok | "
            f"max_abs_error={result.fixed_max_absolute_error:.6g}"
        )
        print(
            f"Wrote {result.dynamic_destination} | batch=N | "
            f"output=(N, {result.output_shape[1]}) | final_onnxsim=ok | "
            f"reshape_nodes={result.audit.reshape_nodes} | "
            "validated_batches=1,2 | "
            f"max_abs_error_batch1={result.dynamic_batch1_max_absolute_error:.6g} | "
            f"max_abs_error_batch2={result.dynamic_batch2_max_absolute_error:.6g}"
        )


if __name__ == "__main__":
    main()
