"""Build and structurally validate a symbolic-batch ONNX from a fixed pair."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import onnx
import onnxsim
from onnx import numpy_helper, shape_inference


@dataclass(frozen=True)
class DynamicAudit:
    reshape_nodes: int
    rank5_transpose_nodes: int
    value_info_symbols_replaced: int


def dimensions(value: onnx.ValueInfoProto) -> list[str | int | None]:
    result: list[str | int | None] = []
    for dimension in value.type.tensor_type.shape.dim:
        if dimension.dim_param:
            result.append(dimension.dim_param)
        elif dimension.HasField("dim_value"):
            result.append(dimension.dim_value)
        else:
            result.append(None)
    return result


def node_key(node: onnx.NodeProto) -> str:
    return node.name or f"{node.op_type}:{'|'.join(node.output)}"


def attribute(node: onnx.NodeProto, name: str) -> Any:
    for item in node.attribute:
        if item.name == name:
            return onnx.helper.get_attribute_value(item)
    raise RuntimeError(f"{node_key(node)} has no {name!r} attribute")


def initializer_values(model: onnx.ModelProto) -> dict[str, np.ndarray]:
    return {
        initializer.name: numpy_helper.to_array(initializer)
        for initializer in model.graph.initializer
    }


def tensor_shapes(model: onnx.ModelProto) -> dict[str, list[str | int | None]]:
    shapes = {
        value.name: dimensions(value)
        for value in (
            *model.graph.input,
            *model.graph.output,
            *model.graph.value_info,
        )
    }
    shapes.update(
        {
            initializer.name: list(initializer.dims)
            for initializer in model.graph.initializer
        }
    )
    return shapes


def clone_model(model: onnx.ModelProto) -> onnx.ModelProto:
    return onnx.load_from_string(model.SerializeToString())


def unique_tensor_name(model: onnx.ModelProto, requested: str) -> str:
    names = {
        name
        for node in model.graph.node
        for name in (*node.input, *node.output)
        if name
    }
    names.update(initializer.name for initializer in model.graph.initializer)
    if requested not in names:
        return requested
    index = 1
    while f"{requested}_{index}" in names:
        index += 1
    return f"{requested}_{index}"


def remove_unused_initializers(model: onnx.ModelProto) -> None:
    used_names = {name for node in model.graph.node for name in node.input if name}
    retained = [
        initializer
        for initializer in model.graph.initializer
        if initializer.name in used_names
    ]
    del model.graph.initializer[:]
    model.graph.initializer.extend(retained)


def canonicalize_fixed_reshape_targets(
    model: onnx.ModelProto,
) -> tuple[onnx.ModelProto, int]:
    """Replace inferred fixed Reshape dimensions with explicit output shapes."""
    model = clone_model(model)
    inferred = shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    shapes = tensor_shapes(inferred)
    initializers = initializer_values(model)
    reshape_count = 0

    for node in model.graph.node:
        if node.op_type != "Reshape":
            continue
        if len(node.input) < 2 or node.input[1] not in initializers:
            raise RuntimeError(f"Reshape target is not constant: {node_key(node)}")
        original = initializers[node.input[1]]
        output_shape = shapes.get(node.output[0])
        if original.ndim != 1:
            raise RuntimeError(f"Reshape target is not rank 1: {node_key(node)}")
        if (
            output_shape is None
            or len(output_shape) != original.size
            or any(not isinstance(value, int) or value <= 0 for value in output_shape)
        ):
            raise RuntimeError(
                f"Cannot make the fixed Reshape target explicit for {node_key(node)}: "
                f"output={output_shape}, target={original.tolist()}"
            )

        explicit = np.asarray(output_shape, dtype=original.dtype)
        target_name = unique_tensor_name(
            model, f"{node.output[0]}__fixed_reshape_shape"
        )
        node.input[1] = target_name
        model.graph.initializer.append(
            numpy_helper.from_array(explicit, name=target_name)
        )
        reshape_count += 1

    remove_unused_initializers(model)
    onnx.checker.check_model(model, full_check=True)
    return model, reshape_count


def validate_fixed_reshape_targets(model: onnx.ModelProto) -> int:
    inferred = shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    shapes = tensor_shapes(inferred)
    initializers = initializer_values(model)
    reshape_count = 0
    for node in model.graph.node:
        if node.op_type != "Reshape":
            continue
        target = initializers.get(node.input[1])
        output_shape = shapes.get(node.output[0])
        if target is None or target.ndim != 1:
            raise RuntimeError(f"Reshape target is not constant rank 1: {node_key(node)}")
        if np.any(target <= 0):
            raise RuntimeError(
                f"Fixed Reshape target is not fully explicit: "
                f"{node_key(node)}={target.tolist()}"
            )
        if output_shape is None or target.tolist() != output_shape:
            raise RuntimeError(
                f"Fixed Reshape target/output mismatch for {node_key(node)}: "
                f"target={target.tolist()}, output={output_shape}"
            )
        reshape_count += 1
    return reshape_count


def add_initializer_value_info(model: onnx.ModelProto) -> None:
    known_names = {
        value.name
        for value in (
            *model.graph.input,
            *model.graph.output,
            *model.graph.value_info,
        )
    }
    for initializer in model.graph.initializer:
        if initializer.name in known_names:
            continue
        model.graph.value_info.append(
            onnx.helper.make_tensor_value_info(
                initializer.name,
                initializer.data_type,
                list(initializer.dims),
            )
        )
        known_names.add(initializer.name)


def validate_complete_value_info(
    model: onnx.ModelProto,
    allowed_batch_symbol: str | None,
) -> None:
    values = {
        value.name: value
        for value in (
            *model.graph.input,
            *model.graph.output,
            *model.graph.value_info,
        )
    }
    initializer_names = {initializer.name for initializer in model.graph.initializer}
    node_outputs = {name for node in model.graph.node for name in node.output if name}
    node_inputs = {name for node in model.graph.node for name in node.input if name}
    missing_outputs = sorted(node_outputs - values.keys())
    missing_inputs = sorted(node_inputs - values.keys() - initializer_names)
    if missing_outputs:
        raise RuntimeError(f"Missing output ValueInfo: {missing_outputs[:10]}")
    if missing_inputs:
        raise RuntimeError(f"Missing input ValueInfo: {missing_inputs[:10]}")

    invalid_values: list[str] = []
    invalid_symbols: list[tuple[str, str]] = []
    for value in values.values():
        tensor_type = value.type.tensor_type
        if (
            tensor_type.elem_type == onnx.TensorProto.UNDEFINED
            or not tensor_type.HasField("shape")
        ):
            invalid_values.append(value.name)
        for dimension in tensor_type.shape.dim:
            if dimension.dim_param and (
                allowed_batch_symbol is None
                or dimension.dim_param != allowed_batch_symbol
            ):
                invalid_symbols.append((value.name, dimension.dim_param))
    if invalid_values:
        raise RuntimeError(f"Missing tensor type/shape: {invalid_values[:10]}")
    if invalid_symbols:
        raise RuntimeError(f"Non-canonical symbols: {invalid_symbols[:10]}")


def materialize_fixed_value_info(model: onnx.ModelProto) -> onnx.ModelProto:
    model = shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    add_initializer_value_info(model)
    validate_complete_value_info(model, allowed_batch_symbol=None)
    onnx.checker.check_model(model, full_check=True)
    return model


def set_symbolic_batch(value: onnx.ValueInfoProto, batch_symbol: str) -> None:
    dimensions_proto = value.type.tensor_type.shape.dim
    if not dimensions_proto or dimensions_proto[0].dim_value != 1:
        raise RuntimeError(
            f"{value.name!r} is not a fixed batch-1 value: {dimensions(value)}"
        )
    dimensions_proto[0].ClearField("dim_value")
    dimensions_proto[0].dim_param = batch_symbol


def derive_dynamic_source(
    fixed: onnx.ModelProto,
    batch_symbol: str = "N",
) -> onnx.ModelProto:
    """Clone the optimized fixed graph and rewrite only proven batch semantics."""
    dynamic = clone_model(fixed)
    for value in (*dynamic.graph.input, *dynamic.graph.output):
        set_symbolic_batch(value, batch_symbol)

    initializers = initializer_values(dynamic)
    for node in dynamic.graph.node:
        if node.op_type != "Reshape":
            continue
        target = initializers.get(node.input[1])
        if target is None or target.ndim != 1:
            raise RuntimeError(f"Reshape target is not constant rank 1: {node_key(node)}")
        if target.size == 0 or target[0] != 1 or np.any(target <= 0):
            raise RuntimeError(
                f"Fixed Reshape is not canonical for batch conversion: "
                f"{node_key(node)}={target.tolist()}"
            )
        dynamic_target = target.copy()
        dynamic_target[0] = -1
        target_name = unique_tensor_name(
            dynamic, f"{node.output[0]}__dynamic_reshape_shape"
        )
        node.input[1] = target_name
        dynamic.graph.initializer.append(
            numpy_helper.from_array(dynamic_target, name=target_name)
        )

    remove_unused_initializers(dynamic)
    # Fixed ValueInfo is stale after the public batch becomes symbolic. Re-infer
    # it from the rewritten graph instead of replacing every leading 1 blindly.
    del dynamic.graph.value_info[:]
    onnx.checker.check_model(dynamic, full_check=True)
    return dynamic


def materialize_dynamic_value_info(
    dynamic: onnx.ModelProto,
    fixed: onnx.ModelProto,
    pre_simplification: onnx.ModelProto,
    batch_symbol: str,
) -> tuple[onnx.ModelProto, int]:
    fixed_inferred = shape_inference.infer_shapes(
        fixed,
        strict_mode=True,
        data_prop=True,
    )
    dynamic = shape_inference.infer_shapes(
        dynamic,
        strict_mode=True,
        data_prop=True,
    )
    fixed_shapes = tensor_shapes(fixed_inferred)
    reference_shapes = tensor_shapes(pre_simplification)
    proven_reference_batch_symbols = {batch_symbol}
    for name, reference_shape in reference_shapes.items():
        fixed_shape = fixed_shapes.get(name)
        if fixed_shape is None or len(fixed_shape) != len(reference_shape):
            continue
        for axis, reference_dimension in enumerate(reference_shape):
            if isinstance(reference_dimension, str) and fixed_shape[axis] == 1:
                proven_reference_batch_symbols.add(reference_dimension)

    replacement_count = 0
    for value in (
        *dynamic.graph.input,
        *dynamic.graph.output,
        *dynamic.graph.value_info,
    ):
        observed_shape = dimensions(value)
        tensor_dimensions = value.type.tensor_type.shape.dim
        unknown_axes = [
            axis
            for axis, dimension in enumerate(tensor_dimensions)
            if dimension.dim_param.startswith("unk")
        ]
        if not unknown_axes:
            continue

        fixed_shape = fixed_shapes.get(value.name)
        reference_shape = reference_shapes.get(value.name)
        for axis in unknown_axes:
            fixed_proof = (
                fixed_shape is not None
                and len(fixed_shape) == len(observed_shape)
                and fixed_shape[axis] == 1
            )
            reference_proof = (
                reference_shape is not None
                and len(reference_shape) == len(observed_shape)
                and reference_shape[axis] in proven_reference_batch_symbols
            )
            if not fixed_proof and not reference_proof:
                raise RuntimeError(
                    f"Cannot prove {value.name} axis {axis} is batch-derived: "
                    f"fixed={fixed_shape}, reference={reference_shape}, "
                    f"dynamic={observed_shape}"
                )
            tensor_dimensions[axis].dim_param = batch_symbol
            replacement_count += 1

    add_initializer_value_info(dynamic)
    validate_complete_value_info(dynamic, allowed_batch_symbol=batch_symbol)
    onnx.checker.check_model(dynamic, full_check=True)
    return dynamic, replacement_count


def validate_public_shapes(
    fixed: onnx.ModelProto,
    dynamic: onnx.ModelProto,
    batch_symbol: str,
) -> None:
    if len(fixed.graph.input) != 1 or len(dynamic.graph.input) != 1:
        raise RuntimeError("Expected exactly one public model input")
    if len(fixed.graph.output) != len(dynamic.graph.output):
        raise RuntimeError("Fixed and dynamic output counts differ")

    fixed_input = fixed.graph.input[0]
    dynamic_input = dynamic.graph.input[0]
    fixed_input_shape = dimensions(fixed_input)
    dynamic_input_shape = dimensions(dynamic_input)
    if fixed_input.name != dynamic_input.name:
        raise RuntimeError("Fixed and dynamic input names differ")
    if not fixed_input_shape or fixed_input_shape[0] != 1:
        raise RuntimeError(f"Fixed input is not batch 1: {fixed_input_shape}")
    if not dynamic_input_shape or dynamic_input_shape[0] != batch_symbol:
        raise RuntimeError(
            f"Dynamic input is not symbolic {batch_symbol}: {dynamic_input_shape}"
        )
    if fixed_input_shape[1:] != dynamic_input_shape[1:]:
        raise RuntimeError("Input non-batch dimensions differ")

    for fixed_output, dynamic_output in zip(
        fixed.graph.output,
        dynamic.graph.output,
        strict=True,
    ):
        fixed_shape = dimensions(fixed_output)
        dynamic_shape = dimensions(dynamic_output)
        if fixed_output.name != dynamic_output.name:
            raise RuntimeError("Fixed and dynamic output names differ")
        if not fixed_shape or fixed_shape[0] != 1:
            raise RuntimeError(f"Fixed output is not batch 1: {fixed_shape}")
        if not dynamic_shape or dynamic_shape[0] != batch_symbol:
            raise RuntimeError(
                f"Dynamic output is not symbolic {batch_symbol}: {dynamic_shape}"
            )
        if fixed_shape[1:] != dynamic_shape[1:]:
            raise RuntimeError(f"Output non-batch dimensions differ: {fixed_output.name}")


def validate_reshape_pairs(
    fixed: onnx.ModelProto,
    dynamic: onnx.ModelProto,
) -> int:
    fixed_initializers = initializer_values(fixed)
    dynamic_initializers = initializer_values(dynamic)
    fixed_nodes = {
        node_key(node): node for node in fixed.graph.node if node.op_type == "Reshape"
    }
    dynamic_nodes = {
        node_key(node): node
        for node in dynamic.graph.node
        if node.op_type == "Reshape"
    }
    if fixed_nodes.keys() != dynamic_nodes.keys():
        missing = sorted(fixed_nodes.keys() ^ dynamic_nodes.keys())
        raise RuntimeError(f"Fixed/dynamic Reshape sets differ: {missing}")

    for key, fixed_node in fixed_nodes.items():
        dynamic_node = dynamic_nodes[key]
        fixed_target = fixed_initializers.get(fixed_node.input[1])
        dynamic_target = dynamic_initializers.get(dynamic_node.input[1])
        if fixed_target is None or dynamic_target is None:
            raise RuntimeError(f"Reshape target is not constant: {key}")
        if fixed_target.ndim != 1 or dynamic_target.ndim != 1:
            raise RuntimeError(f"Reshape target is not rank 1: {key}")
        if np.any(fixed_target <= 0):
            raise RuntimeError(f"Fixed Reshape is not explicit: {key}")
        expected = fixed_target.copy()
        expected[0] = -1
        if not np.array_equal(dynamic_target, expected):
            raise RuntimeError(
                f"Dynamic Reshape mismatch for {key}: "
                f"{dynamic_target.tolist()}, expected {expected.tolist()}"
            )
    return len(fixed_nodes)


def validate_transpose_pairs(
    fixed: onnx.ModelProto,
    dynamic: onnx.ModelProto,
) -> int:
    fixed_nodes = {
        node_key(node): node
        for node in fixed.graph.node
        if node.op_type == "Transpose"
    }
    dynamic_nodes = {
        node_key(node): node
        for node in dynamic.graph.node
        if node.op_type == "Transpose"
    }
    if fixed_nodes.keys() != dynamic_nodes.keys():
        missing = sorted(fixed_nodes.keys() ^ dynamic_nodes.keys())
        raise RuntimeError(f"Fixed/dynamic Transpose sets differ: {missing}")
    for key, fixed_node in fixed_nodes.items():
        if list(attribute(fixed_node, "perm")) != list(
            attribute(dynamic_nodes[key], "perm")
        ):
            raise RuntimeError(f"Transpose permutation changed: {key}")

    inferred = shape_inference.infer_shapes(dynamic, strict_mode=True, data_prop=True)
    shapes = tensor_shapes(inferred)
    rank5_count = 0
    for node in inferred.graph.node:
        if node.op_type != "Transpose" or not node.input:
            continue
        input_shape = shapes.get(node.input[0])
        output_shape = shapes.get(node.output[0])
        if input_shape is None or len(input_shape) != 5:
            continue
        rank5_count += 1
        permutation = list(attribute(node, "perm"))
        output_batch_axis = permutation.index(0)
        if output_shape is None or output_shape[output_batch_axis] != input_shape[0]:
            raise RuntimeError(f"Rank-5 batch axis mapping failed: {node_key(node)}")
    return rank5_count


def finalize_dynamic_model(
    fixed: onnx.ModelProto,
    dynamic_source: onnx.ModelProto,
    batch_symbol: str = "N",
    validation_batch_size: int = 2,
) -> tuple[onnx.ModelProto, DynamicAudit]:
    if validation_batch_size < 2:
        raise ValueError("validation_batch_size must be at least 2")
    input_shape = dimensions(fixed.graph.input[0])
    if (
        not input_shape
        or input_shape[0] != 1
        or any(not isinstance(value, int) or value <= 0 for value in input_shape[1:])
    ):
        raise RuntimeError(f"Fixed public input is not concrete batch 1: {input_shape}")

    pre_simplification = shape_inference.infer_shapes(
        dynamic_source,
        strict_mode=True,
        data_prop=True,
    )
    metadata = {item.key: item.value for item in dynamic_source.metadata_props}
    simplified, succeeded = onnxsim.simplify(
        dynamic_source,
        check_n=3,
        test_input_shapes={
            dynamic_source.graph.input[0].name: [
                validation_batch_size,
                *input_shape[1:],
            ]
        },
    )
    if not succeeded:
        raise RuntimeError("onnxsim validation failed for the dynamic model")
    onnx.helper.set_model_props(simplified, metadata)
    onnx.checker.check_model(simplified, full_check=True)

    simplified, replacement_count = materialize_dynamic_value_info(
        simplified,
        fixed,
        pre_simplification,
        batch_symbol,
    )
    validate_public_shapes(fixed, simplified, batch_symbol)
    reshape_count = validate_reshape_pairs(fixed, simplified)
    rank5_transpose_count = validate_transpose_pairs(fixed, simplified)

    metadata = {item.key: item.value for item in simplified.metadata_props}
    metadata.update(
        {
            "batch_contract": f"symbolic {batch_symbol}",
            "final_onnxsim": f"onnxsim {onnxsim.__version__}",
            "value_info_complete": "true",
            "value_info_symbols_replaced": str(replacement_count),
        }
    )
    onnx.helper.set_model_props(simplified, metadata)
    onnx.checker.check_model(simplified, full_check=True)
    validate_complete_value_info(simplified, allowed_batch_symbol=batch_symbol)
    return simplified, DynamicAudit(
        reshape_nodes=reshape_count,
        rank5_transpose_nodes=rank5_transpose_count,
        value_info_symbols_replaced=replacement_count,
    )
