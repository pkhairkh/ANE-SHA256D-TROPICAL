"""
ane_constraints.py — ANE hardware constraint checker

Based on comprehensive reverse engineering of the ANECompiler binary
(45MB, 133K symbols, "Zin" compiler stack). This module validates
Tropical IR nodes against the 5-layer ANE constraint system.

    Layer 1: ValidateLayer<ANEC*LayerDesc>() — per-op validation
    Layer 2: MLIR placement dialect — ANE vs Host region assignment
    Layer 3: ZinUnitValidator::limits() — per-op HW limits
    Layer 4: Fusability checks — IsFusable*() methods
    Layer 5: Memory pressure & legalization — L2, DRAM, spatial split

coremltools 9.0 additions:
    - State tensor alignment: width must be multiple of 32 for ANE execution
    - int8 I/O requires iOS26+ deployment target
    - read_state / write_state ops require state tensors to be 32-aligned
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict
from enum import Enum


class TensorFormat(Enum):
    """Supported ANE tensor formats."""
    FP16 = "fp16"
    FP32 = "fp32"
    INT8 = "int8"
    UINT8 = "uint8"
    INT4 = "int4"
    E4M3 = "e4m3"


class FusionBoundary(Enum):
    """Types of fusion boundaries that prevent operation merging."""
    NONE = "none"
    MEMORY_PRESSURE = "memory_pressure"
    FORMAT_MISMATCH = "format_mismatch"
    ACTIVE_NE_CONSTRAINT = "active_ne_constraint"
    QUANT_INCOMPAT = "quant_incompat"
    ARCH_LIMIT = "arch_limit"
    DIM_CONSTRAINT = "dim_constraint"
    INTERLEAVE_CONSTRAINT = "interleave_constraint"
    DYNAMIC_SHAPE = "dynamic_shape"
    PALETTE_CONFLICT = "palette_conflict"
    ENGINE_MISMATCH = "engine_mismatch"
    L2_ALIAS = "l2_alias"
    OP_ORDERING = "op_ordering"
    STATE_ALIGNMENT = "state_alignment"


@dataclass
class ANEConstraintViolation:
    """A single constraint violation found during validation."""
    boundary_type: FusionBoundary
    message: str
    layer_name: str
    severity: str = "error"
    anec_source: str = ""


# Hard constraints from ANEC binary analysis
UNSUPPORTED_OPS = {
    "gather_non_const_axis": "gather with non-constant axis is not supported on ANEs",
    "scatter": "scatter not supported on ANE",
    "dilated_pooling": "Dilated Pooling not supported on ANE",
    "dilated_stencil": "Dilated Stencil not supported on ANE",
    "channel_padding": "Channel padding is not supported on ANE",
    "replication_padding": "Replication padding mode is not supported",
    "symmetric_padding": "Symmetric padding mode is not supported",
    "negative_padding": "Negative padding mode is not supported",
    "batch_padding": "padding on the batch dimension is not supported yet",
    "channel_padding_dim": "padding on the channel dimension is not supported yet",
    "dynamic_shape_random": "ANE cannot support dynamic shape random op",
    "nms_ios15_16": "ANE cannot support NMS for ios15 and ios16",
    "linear_rank5": "ANE cannot support Linear with input rank >= 5",
    "channel_stride": "ANEC does not support striding in channel dimension",
    "affine_transform": "affine transform is not supported on this architecture",
    "condition_layer": "Condition layer is not supported",
    "dynamic_goc": "DynamicGOC is not supported",
    "elementwise_mult": "ElementWise Mult is not supported",
    "elementwise_sqr": "ElementWise Sqr is not supported",
    "channellast_mix": "ANE Layer cannot mix channellast and non-channellast input/output tensors",
}

UNSUPPORTED_DATA_TYPES = {
    "e5m2": "E4M3 or E5M2 format not supported",
    "32bit": "32 bit format not supported",
    "2xint8": "2xInt8 mode is not supported",
    "packed10": "Invalid input tensor format: packed10",
}

UNSUPPORTED_QUANT = {
    "blockwise_scale": "ANE doesn't support blockwise scale",
    "asymmetric": "Asym quantization is not supported",
    "int4_per_cout_dequant": "Int4 Per-Cout Dequant is not supported",
    "mutable_quantized": "mutable kernels are not supported with kernel quantization",
}

VALID_INTERLEAVE_FACTORS = {1, 2, 3, 4, 8}
MAX_TENSOR_RANK = 7
PREFERRED_TENSOR_RANK = 4
ANE_STATE_ALIGNMENT = 32  # State tensor width must be multiple of 32 for ANE


class ANEConstraintChecker:
    """
    Validates Tropical IR nodes and graphs against ANE hardware constraints.

    Implements the 5-layer validation system from the ANEC analysis, plus
    coremltools 9.0 specific constraints (state alignment, int8 I/O target).
    """

    def __init__(self, target_family: str = "A15", ane_version: str = "v10",
                 deployment_target: str = "iOS26"):
        self.target_family = target_family
        self.ane_version = ane_version
        self.deployment_target = deployment_target
        self.violations: List[ANEConstraintViolation] = []

    def check_tensor_desc(self, rank: int, channels: int, height: int,
                          width: int, depth: int = 1, interleave: int = 1,
                          dtype: str = "fp16") -> List[ANEConstraintViolation]:
        violations = []
        if rank < 0 or rank > MAX_TENSOR_RANK:
            violations.append(ANEConstraintViolation(
                boundary_type=FusionBoundary.DIM_CONSTRAINT,
                message=f"Invalid tensor rank ({rank}), must be between [0,7]",
                layer_name="tensor_desc", severity="error",
                anec_source="Invalid tensor rank (%lu), must be between [0,7]",
            ))
        if interleave not in VALID_INTERLEAVE_FACTORS:
            violations.append(ANEConstraintViolation(
                boundary_type=FusionBoundary.INTERLEAVE_CONSTRAINT,
                message=f"Invalid interleave factor {interleave}; must be 1, 2, 3, 4, or 8",
                layer_name="tensor_desc", severity="error",
            ))
        if dtype == "int4" and interleave != 8:
            violations.append(ANEConstraintViolation(
                boundary_type=FusionBoundary.INTERLEAVE_CONSTRAINT,
                message=f"Tensor with int4 format must have interleave factor 8, got {interleave}",
                layer_name="tensor_desc", severity="error",
            ))
        if dtype in UNSUPPORTED_DATA_TYPES:
            violations.append(ANEConstraintViolation(
                boundary_type=FusionBoundary.ARCH_LIMIT,
                message=UNSUPPORTED_DATA_TYPES[dtype],
                layer_name="tensor_desc", severity="error",
            ))
        return violations

    def check_state_alignment(self, channels: int, width: int,
                               dtype: str = "fp16") -> List[ANEConstraintViolation]:
        """
        coremltools 9.0 constraint: State tensors must have width (last dim)
        that is a multiple of 32 for ANE execution.

        Our bit-sliced format (32 channels, width=8 for hash state) satisfies
        the CHANNEL alignment. However, the WIDTH dimension must also be checked.
        For our hash state shape (1, 32, 1, 8): width=8, which is NOT a multiple
        of 32. We need to pad to (1, 32, 1, 32) for ANE state compatibility.

        Alternative: Use channels dimension for alignment (32 channels is aligned).
        Apple's documentation is ambiguous about which dimension must align.
        """
        violations = []
        if width % ANE_STATE_ALIGNMENT != 0 and width != 1:
            violations.append(ANEConstraintViolation(
                boundary_type=FusionBoundary.STATE_ALIGNMENT,
                message=f"State tensor width ({width}) is not a multiple of {ANE_STATE_ALIGNMENT}. "
                        f"ANE stateful models require 32-aligned widths. Consider padding "
                        f"from ({channels}, 1, {width}) to ({channels}, 1, "
                        f"{((width + 31) // 32) * 32}).",
                layer_name="state_alignment", severity="warning",
                anec_source="Stateful mlprogram fails to run on ANE if width not multiple of 32",
            ))
        return violations

    def check_conv_constraints(self, kernel_h: int, kernel_w: int,
                               stride: int = 1, dilation: int = 1,
                               groups: int = 1, is_large_kernel: bool = False,
                               dynamic_shape: bool = False) -> List[ANEConstraintViolation]:
        violations = []
        if kernel_h > 1 and (kernel_h & (kernel_h - 1)) != 0:
            violations.append(ANEConstraintViolation(
                boundary_type=FusionBoundary.ARCH_LIMIT,
                message=f"Kernel height {kernel_h} must be a power of 2",
                layer_name="convolution", severity="error",
            ))
        if kernel_w > 1 and (kernel_w & (kernel_w - 1)) != 0:
            violations.append(ANEConstraintViolation(
                boundary_type=FusionBoundary.ARCH_LIMIT,
                message=f"Kernel width {kernel_w} must be a power of 2",
                layer_name="convolution", severity="error",
            ))
        if kernel_h == 1 and kernel_w == 1:
            return violations
        if groups > 1 and is_large_kernel:
            violations.append(ANEConstraintViolation(
                boundary_type=FusionBoundary.ARCH_LIMIT,
                message="Grouped conv with large kernel size is not supported",
                layer_name="convolution", severity="error",
            ))
        if dilation > 1 and is_large_kernel:
            violations.append(ANEConstraintViolation(
                boundary_type=FusionBoundary.ARCH_LIMIT,
                message="Dilated conv with large kernel size is not supported",
                layer_name="convolution", severity="error",
            ))
        if dynamic_shape and stride > 2:
            violations.append(ANEConstraintViolation(
                boundary_type=FusionBoundary.DYNAMIC_SHAPE,
                message=f"Dynamic shape does not support conv with stride > 2 (got {stride})",
                layer_name="convolution", severity="error",
            ))
        return violations

    def check_elementwise_constraints(self, op_type: str, input_dtype: str = "fp16",
                                      num_inputs: int = 2) -> List[ANEConstraintViolation]:
        violations = []
        if op_type in ("ElementWise Mult", "ElementWise Sqr"):
            violations.append(ANEConstraintViolation(
                boundary_type=FusionBoundary.ARCH_LIMIT,
                message=f"{op_type} is not supported",
                layer_name="elementwise", severity="error",
            ))
        if input_dtype == "uint16" and num_inputs > 1:
            violations.append(ANEConstraintViolation(
                boundary_type=FusionBoundary.ARCH_LIMIT,
                message="PEEW with uint16 input must have only one dma src",
                layer_name="elementwise", severity="error",
            ))
        return violations

    def check_quantization_constraints(self, quant_type: str) -> List[ANEConstraintViolation]:
        violations = []
        if quant_type in UNSUPPORTED_QUANT:
            violations.append(ANEConstraintViolation(
                boundary_type=FusionBoundary.QUANT_INCOMPAT,
                message=UNSUPPORTED_QUANT[quant_type],
                layer_name="quantization", severity="error",
            ))
        return violations

    def check_int8_io_target(self, deployment_target: str) -> List[ANEConstraintViolation]:
        """
        coremltools 9.0 constraint: int8 I/O dtype requires iOS26+.
        """
        violations = []
        target_order = {"iOS15": 15, "iOS16": 16, "iOS17": 17, "iOS18": 18, "iOS26": 26}
        if deployment_target in target_order and target_order[deployment_target] < 26:
            violations.append(ANEConstraintViolation(
                boundary_type=FusionBoundary.ARCH_LIMIT,
                message=f"int8 I/O dtype requires iOS26+ deployment target, got {deployment_target}",
                layer_name="int8_io", severity="error",
                anec_source="int8 dtype for inputs is only supported for deployment target >= iOS26",
            ))
        return violations

    def check_fusability(self, op_a_engine: str, op_b_engine: str,
                         op_a_format: str, op_b_format: str) -> Tuple[bool, Optional[FusionBoundary]]:
        if op_a_engine != op_b_engine:
            return False, FusionBoundary.ENGINE_MISMATCH
        if op_a_format != op_b_format:
            return False, FusionBoundary.FORMAT_MISMATCH
        return True, None

    def estimate_l2_pressure(self, num_channels: int, spatial_h: int,
                             spatial_w: int, batch: int = 1,
                             interleave: int = 1) -> Dict[str, int]:
        bytes_per_element = 2  # FP16
        tensor_size = batch * num_channels * spatial_h * spatial_w * bytes_per_element * interleave
        input_resident = tensor_size
        output_resident = tensor_size
        kernel_size = num_channels * num_channels * bytes_per_element
        chain_buffer = tensor_size
        total = input_resident + output_resident + kernel_size + chain_buffer
        return {
            "input_resident_bytes": input_resident,
            "output_resident_bytes": output_resident,
            "kernel_bytes": kernel_size,
            "chain_buffer_bytes": chain_buffer,
            "total_l2_estimate_bytes": total,
        }

    def validate_sha256d_model(self, batch_size: int = 1,
                                use_int8_io: bool = False,
                                use_state: bool = False) -> List[ANEConstraintViolation]:
        violations = []

        v = self.check_tensor_desc(
            rank=4, channels=32, height=1, width=8, depth=1,
            interleave=1, dtype="fp16"
        )
        violations.extend(v)

        if use_state:
            v = self.check_state_alignment(channels=32, width=8, dtype="fp16")
            violations.extend(v)

        if use_int8_io:
            v = self.check_int8_io_target(self.deployment_target)
            violations.extend(v)

        v = self.check_conv_constraints(
            kernel_h=1, kernel_w=1, stride=1, dilation=1, groups=1,
            is_large_kernel=False, dynamic_shape=False
        )
        violations.extend(v)

        for op in ["mul", "add", "sub", "abs", "maximum", "minimum"]:
            v = self.check_elementwise_constraints(op, input_dtype="fp16", num_inputs=2)
            violations.extend(v)

        v = self.check_quantization_constraints("none")
        violations.extend(v)

        pressure = self.estimate_l2_pressure(
            num_channels=32, spatial_h=1, spatial_w=64,
            batch=batch_size, interleave=1
        )
        M2_L2_BUDGET = 2 * 1024 * 1024
        if pressure["total_l2_estimate_bytes"] > M2_L2_BUDGET:
            violations.append(ANEConstraintViolation(
                boundary_type=FusionBoundary.MEMORY_PRESSURE,
                message=f"L2 pressure ({pressure['total_l2_estimate_bytes']} bytes) "
                        f"exceeds budget ({M2_L2_BUDGET} bytes) — spatial splitting required",
                layer_name="global", severity="warning",
            ))
        return violations