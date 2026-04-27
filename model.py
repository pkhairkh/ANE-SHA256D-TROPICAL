"""
model.py — Tropical IR SHA-256d CoreML Model with coremltools 9.0

Builds a coremltools 9.0 MLProgram that implements SHA-256d (double SHA-256)
entirely on the Apple Neural Engine using tropical semiring algebra as the
intermediate representation.

coremltools 9.0 Features Integrated:
    1. State management — mb.StateTensorSpec for persistent hash state
       - H1 is stored in model state within the single sha256d function
       - Eliminates CPU round-trips for intermediate hash values
       - state.read_state() for external inspection of intermediate hash
    2. int8 I/O — ct.TensorType(dtype=np.int8) for bit-sliced tensors
       - {0,1} values fit in int8 → 50% I/O bandwidth savings vs FP16
       - Requires iOS26+ deployment target
    3. iOS26 deployment target — ct.target.iOS26 (CoreML9 opset)
    4. PassPipeline — ct.PassPipeline.EMPTY for debug, DEFAULT for production
    5. Weight palettization — 1-bit palette for 0/1 rotation matrices
       - 32×32 FP16 (2KB) → 1-bit palette (~128 bytes) = 16× reduction
    6. Updated optimization hints — allowLowPrecisionAccumulationOnGPU (9.0)

Multi-Function Model Layout (v3, corrected):
    Primary function:  "sha256d"  — Complete stateful SHA-256d pipeline
    Sub-function:      "message_schedule" — W expansion (inspection only)
    Sub-function:      "compress" — Single compression (inspection only)

    The primary function `sha256d` is the ONLY function users should call.
    It runs the full double-hash pipeline with internal state management:
        1. Expand message schedule W1 from input
        2. First compression pass → H1
        3. Write H1 to state tensor
        4. Read H1 from state (immediately, within same call)
        5. Expand message schedule W2 from H1 + padding
        6. Second compression pass → H2 (the final SHA-256d output)

    Sub-functions share weights with the primary function via constant
    deduplication in save_multifunction(). They are exposed for debugging
    and unit testing of individual components, NOT as alternative APIs.

    Usage:
        model = ct.models.MLModel("sha256d_tropical.mlpackage")
        state = model.make_state()
        result = model.predict(
            {"midstate": midstate_bs, "w_init": w_init_bs},
            state=state
        )
        # Inspect intermediate H1:
        h1 = state.read_state("hash_state")
"""

from __future__ import annotations
import os
import sys
import time
import numpy as np
from pathlib import Path

try:
    import coremltools as ct
    from coremltools.converters import mil as mil
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types as mil_types
    from coremltools.models import MLModel
    MultiFunctionDescriptor = ct.utils.MultiFunctionDescriptor
    save_multifunction = ct.utils.save_multifunction
except ImportError as exc:
    print(f"ERROR: coremltools >= 8.0 required or incompatible import path: {exc}")
    print("Install or upgrade with: pip install 'coremltools>=8.0'")
    sys.exit(1)

from tropical_ir.tropical_codegen import TropicalIRToMIL, MILCodegenConfig
from tropical_ir.ane_constraints import ANEConstraintChecker

# ─── SHA-256 Constants ───

SHA256_IV = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
]

SHA256_K = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5,
    0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
    0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]

# Padding block for the second SHA-256 pass in SHA-256d.
# The second pass hashes H1 (32 bytes = 256 bits), which fits in one 64-byte block:
#   Words 0-7:  H1 (8 hash words, filled at runtime)
#   Word  8:    0x80000000  (1-bit separator after message)
#   Words 9-14: 0x00000000  (zero padding)
#   Word 15:    0x00000100  (message length = 256 bits = 0x100 in big-endian)
#
# Previous version had TWO bugs:
#   1. Word 8 was 0x00000000 (missing the 1-bit separator 0x80000000)
#   2. Word 15 was 0x00000200 (512 bits — length of a full 64-byte block)
#      instead of 0x00000100 (256 bits — the actual length of H1)
SHA256_PADDING_BLOCK2 = [
    0x00000000, 0x00000000, 0x00000000, 0x00000000,  # words 0-3  (overwritten by H1[0:4])
    0x00000000, 0x00000000, 0x00000000, 0x00000000,  # words 4-7  (overwritten by H1[4:8])
    0x80000000, 0x00000000, 0x00000000, 0x00000000,  # words 8-11 (padding: 1-bit + zeros)
    0x00000000, 0x00000000, 0x00000000, 0x00000100,  # words 12-15 (zeros + 256-bit length)
]


# ─── Bit-Slice Encoding/Decoding Utilities ───

def encode_bitslice(words: np.ndarray) -> np.ndarray:
    """
    Encode uint32 words to bit-sliced FP16 format.

    Input:  (N, L) array of uint32 words
    Output: (N, 32, 1, L) array of FP16 {0.0, 1.0}
    """
    N, L = words.shape
    result = np.zeros((N, 32, 1, L), dtype=np.float16)
    for bit in range(32):
        result[:, bit, 0, :] = ((words >> bit) & 1).astype(np.float16)
    return result


def encode_bitslice_int8(words: np.ndarray) -> np.ndarray:
    """
    Encode uint32 words to bit-sliced int8 format (coremltools 9.0).

    Input:  (N, L) array of uint32 words
    Output: (N, 32, 1, L) array of int8 {0, 1}

    int8 I/O requires iOS26+ but saves 50% bandwidth vs FP16.
    CoreML automatically handles the int8→FP16 dequantization at the
    model boundary; internal compute remains FP16.
    """
    N, L = words.shape
    result = np.zeros((N, 32, 1, L), dtype=np.int8)
    for bit in range(32):
        result[:, bit, 0, :] = ((words >> bit) & 1).astype(np.int8)
    return result


def decode_bitslice(bitslice: np.ndarray) -> np.ndarray:
    """
    Decode bit-sliced FP16 format back to uint32 words.
    Thresholds at 0.5 to handle FP16 rounding.
    """
    N, _, _, L = bitslice.shape
    result = np.zeros((N, L), dtype=np.uint32)
    for bit in range(32):
        bits = (bitslice[:, bit, 0, :] > 0.5).astype(np.uint32)
        result |= (bits << bit)
    return result


def decode_bitslice_int8(bitslice: np.ndarray) -> np.ndarray:
    """Decode bit-sliced int8 format back to uint32 words."""
    N, _, _, L = bitslice.shape
    result = np.zeros((N, L), dtype=np.uint32)
    for bit in range(32):
        bits = (bitslice[:, bit, 0, :] > 0).astype(np.uint32)
        result |= (bits << bit)
    return result


# ─── Helper: Encode a 32-bit word array as bit-sliced FP16 constant ───

def _encode_words_const(words_list, name_prefix):
    """Encode a list of uint32 words as a bit-sliced FP16 MIL constant."""
    n = len(words_list)
    bits = np.zeros((1, 32, 1, n), dtype=np.float16)
    for i, word in enumerate(words_list):
        for bit in range(32):
            bits[0, bit, 0, i] = float((word >> bit) & 1)
    return mb.const(val=bits, name=name_prefix)


# ─── CoreML Program Builders ───

def build_sha256d_function(codegen: TropicalIRToMIL):
    """
    Build the PRIMARY SHA-256d function — the single entry point.

    This is the ONLY function users call. It runs the complete double-hash
    pipeline in a single invocation, using state internally to carry H1
    between the two compression passes.

    State flow WITHIN this function:
        1. First compression produces H1
        2. mb.coreml_update_state writes H1 to "hash_state" state tensor
        3. mb.read_state reads H1 back immediately for the second pass
        4. Second compression produces H2 (the SHA-256d output)

    At runtime:
        state = model.make_state()
        result = model.predict({"midstate": ..., "w_init": ...}, state=state)
        # Inspect H1:
        h1_val = state.read_state("hash_state")

    Inputs:
        - midstate: (1, 32, 1, 8) — 8-word hash state (IV for first pass)
        - w_init:   (1, 32, 1, 16) — 16-word message block
        - hash_state: StateTensorSpec(1, 32, 1, 8) — persistent state for H1

    Output:
        - result: (1, 32, 1, 8) — SHA-256d hash (H2)
    """
    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(1, 32, 1, 8), dtype=mil_types.fp16),
            mb.TensorSpec(shape=(1, 32, 1, 16), dtype=mil_types.fp16),
            mb.StateTensorSpec(shape=(1, 32, 1, 8), dtype=mil_types.fp16),
        ],
        opset_version=ct.target.iOS26,
    )
    def sha256d(midstate, w_init, hash_state):
        # ─── First SHA-256 Pass ───
        w_schedule1 = codegen.build_message_schedule(w_init, "sch1")
        compressed1 = codegen.build_compression(midstate, w_schedule1, "comp1")
        h1 = codegen.build_add2(midstate, compressed1, "h1")

        # ─── Write H1 to persistent state (coremltools 9.0) ───
        # This allows external inspection via state.read_state("hash_state")
        # and enables the model to resume from H1 in subsequent calls.
        mb.coreml_update_state(state=hash_state, value=h1)

        # ─── Read H1 back for the second pass ───
        # Within the same function call, read_state returns the value
        # we just wrote via coreml_update_state.
        h1_from_state = mb.read_state(input=hash_state, name="h1_from_state")

        # ─── Second SHA-256 Pass using H1 from state ───
        padding_const = _encode_words_const(SHA256_PADDING_BLOCK2[8:16], "padding_block2")
        w_init2 = mb.concat(values=[h1_from_state, padding_const], axis=3, name="w_init2")
        iv_const = _encode_words_const(SHA256_IV, "sha256_iv")

        w_schedule2 = codegen.build_message_schedule(w_init2, "sch2")
        compressed2 = codegen.build_compression(iv_const, w_schedule2, "comp2")
        h2 = codegen.build_add2(iv_const, compressed2, "h2")
        return h2

    return sha256d


def build_message_schedule_function(codegen: TropicalIRToMIL):
    """
    Build the message_schedule sub-function for inspection/testing.

    This is NOT meant to be called by users — it's a sub-component
    exposed for debugging and unit testing. It shares rotation weights
    and K constants with the primary function via constant deduplication.

    Inputs:
        - w_init: (1, 32, 1, 16) — 16-word initial message block

    Output:
        - w_schedule: (1, 32, 1, 64) — 64-word expanded schedule
    """
    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(1, 32, 1, 16), dtype=mil_types.fp16),
        ],
        opset_version=ct.target.iOS26,
    )
    def message_schedule(w_init):
        return codegen.build_message_schedule(w_init, "sch_inspect")

    return message_schedule


def build_compress_function(codegen: TropicalIRToMIL):
    """
    Build the compress sub-function for inspection/testing.

    This is NOT meant to be called by users — it's a sub-component
    exposed for debugging and unit testing. It shares rotation weights
    and K constants with the primary function via constant deduplication.

    Inputs:
        - midstate: (1, 32, 1, 8) — 8-word hash state
        - w_schedule: (1, 32, 1, 64) — 64-word message schedule

    Output:
        - result: (1, 32, 1, 8) — updated hash state (midstate + compressed)
    """
    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(1, 32, 1, 8), dtype=mil_types.fp16),
            mb.TensorSpec(shape=(1, 32, 1, 64), dtype=mil_types.fp16),
        ],
        opset_version=ct.target.iOS26,
    )
    def compress(midstate, w_schedule):
        compressed = codegen.build_compression(midstate, w_schedule, "compress_inspect")
        result = codegen.build_add2(midstate, compressed, "add_midstate_inspect")
        return result

    return compress


# ─── Weight Compression (coremltools 9.0) ───

def apply_weight_compression(mlmodel, config: MILCodegenConfig):
    """
    Apply weight compression to the model using coremltools 9.0 optimization APIs.

    Rotation weight matrices contain only {0.0, 1.0} values — perfect for
    1-bit palettization (nbits=1). This reduces each 32×32×FP16 matrix
    from 2KB to ~128 bytes — a 16× reduction.

    Total savings: ~384 rotation matrices × 2KB = ~768KB → ~48KB with 1-bit palette.

    For K constants and IV (which have diverse bit patterns), we use
    int4 weight quantization (4-bit linear quantization).
    """
    if not config.enable_palettization:
        return mlmodel

    try:
        from coremltools.optimize.coreml import (
            OptimizationConfig,
            OpPalettizerConfig,
            palettize_weights,
        )
    except ImportError:
        print("  Warning: coremltools palettization API not available — skipping weight compression")
        return mlmodel

    try:
        # 1-bit palettization for rotation/shift weight matrices (0/1 values)
        palette_config = OptimizationConfig(
            global_config=OpPalettizerConfig(mode="kmeans", nbits=1,
                                              weight_threshold=1)
        )
        mlmodel = palettize_weights(mlmodel, config=palette_config)
        print("  Applied 1-bit palettization to rotation weights")
    except Exception as e:
        print(f"  Warning: Weight palettization failed: {e}")

    try:
        from coremltools.optimize.coreml import (
            OpLinearQuantizerConfig,
            linear_quantize_weights,
        )
        # Int4 quantization for K constants and IV (diverse bit patterns)
        quant_config = OptimizationConfig(
            global_config=OpLinearQuantizerConfig(
                mode="linear",
                dtype="int4",
                weight_threshold=1,
            )
        )
        mlmodel = linear_quantize_weights(mlmodel, config=quant_config)
        print("  Applied int4 quantization to K/IV constants")
    except ImportError:
        print("  Warning: coremltools linear quantization API not available — skipping int4 quantization")
    except Exception as e:
        print(f"  Warning: Weight quantization failed: {e}")

    return mlmodel


# ─── Model Construction and Export ───

def build_model(output_dir: str = ".", int8_io: bool = True,
                compress_weights: bool = True,
                pass_pipeline: str = "DEFAULT") -> str:
    """
    Build the complete SHA-256d CoreML model with tropical IR and coremltools 9.0.

    The model has:
        - Primary function "sha256d": Complete stateful double-hash pipeline
        - Sub-function "message_schedule": W expansion (inspection only)
        - Sub-function "compress": Single compression (inspection only)

    All functions share rotation weights and K constants via constant
    deduplication in save_multifunction().

    Args:
        output_dir: Directory to save the model
        int8_io: If True, use int8 I/O for bit-sliced tensors (iOS26+)
        compress_weights: If True, apply weight palettization/quantization
        pass_pipeline: "DEFAULT", "EMPTY" (debug), or custom

    Returns:
        Path to the saved .mlpackage
    """
    config = MILCodegenConfig(
        enable_int8_io=int8_io,
        enable_palettization=compress_weights,
        pass_pipeline=pass_pipeline,
    )
    codegen = TropicalIRToMIL(config)

    # Validate against ANE constraints
    checker = ANEConstraintChecker(
        target_family="A15", ane_version="v10",
        deployment_target=config.minimum_deployment_target,
    )
    violations = checker.validate_sha256d_model(
        batch_size=1, use_int8_io=int8_io, use_state=True,
    )
    if violations:
        print("ANE Constraint Warnings:")
        for v in violations:
            print(f"  [{v.severity}] {v.boundary_type.value}: {v.message}")
        errors = [v for v in violations if v.severity == "error"]
        if errors:
            print(f"ERROR: {len(errors)} hard constraint violations — model may not run on ANE")
        else:
            print(f"WARNING: {len(violations)} warnings — model should run on ANE with suboptimal fusion")
    else:
        print("All ANE constraints satisfied — model should achieve maximum fusion")

    output_path = os.path.join(output_dir, "sha256d_tropical.mlpackage")
    return _build_model(codegen, config, output_path)


def _get_convert_kwargs(config: MILCodegenConfig, is_stateful: bool = False) -> dict:
    """Common kwargs for ct.convert() calls."""
    kwargs = dict(
        convert_to="mlprogram",
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=config.get_deployment_target(),
        compute_precision=ct.precision.FLOAT16,
        pass_pipeline=config.get_pass_pipeline(),
        debug=True,
    )

    # int8 I/O (coremltools 9.0, iOS26+) — only for non-stateful functions
    # Stateful functions use StateTensorSpec which doesn't support int8 I/O
    if config.enable_int8_io and not is_stateful:
        kwargs["inputs"] = [
            ct.TensorType(name="midstate", shape=(1, 32, 1, 8), dtype=np.int8),
            ct.TensorType(name="w_init", shape=(1, 32, 1, 16), dtype=np.int8),
        ]
        kwargs["outputs"] = [
            ct.TensorType(name="result", dtype=np.int8),
        ]

    return kwargs


def _build_model(codegen, config, output_path):
    """
    Build the multi-function model using coremltools 9.0 MultiFunctionDescriptor.

    Functions:
        - sha256d (DEFAULT): Complete stateful double-hash pipeline.
          This is the primary function users call.
        - message_schedule: W expansion sub-component (inspection only).
        - compress: Single compression sub-component (inspection only).

    Weight sharing: Rotation weights, K constants, IV are automatically
    deduplicated by save_multifunction().

    State: The sha256d function uses "hash_state" state tensor internally
    to carry H1 between the two compression passes. At runtime, callers
    can inspect this state via state.read_state("hash_state").
    """
    print("Building SHA-256d model with coremltools 9.0...")
    print(f"  Primary function: {config.primary_function_name} (stateful, single-pass)")
    if config.enable_sub_functions:
        print(f"  Sub-functions:    {', '.join(config.sub_function_names)} (inspection only)")
    print(f"  Weight sharing:   constant deduplication via save_multifunction()")
    print(f"  State tensor:     hash_state (1, 32, 1, 8) fp16")

    temp_dir = output_path + "_temp"
    os.makedirs(temp_dir, exist_ok=True)

    try:
        # ─── Build primary function: sha256d ───
        print("\n  [1/3] Building sha256d (primary, stateful)...")
        prog_sha256d = build_sha256d_function(codegen)
        model_sha256d = ct.convert(prog_sha256d, **_get_convert_kwargs(config, is_stateful=True))
        if config.enable_palettization:
            model_sha256d = apply_weight_compression(model_sha256d, config)
        path_sha256d = os.path.join(temp_dir, "sha256d.mlpackage")
        model_sha256d.save(path_sha256d)

        if not config.enable_sub_functions:
            # Save as single-function model
            import shutil
            shutil.copytree(path_sha256d, output_path, dirs_exist_ok=True)
            print(f"Model saved to {output_path}")
            return output_path

        # ─── Build sub-function: message_schedule ───
        print("  [2/3] Building message_schedule (sub-function, inspection only)...")
        prog_sched = build_message_schedule_function(codegen)
        model_sched = ct.convert(prog_sched, **_get_convert_kwargs(config, is_stateful=False))
        if config.enable_palettization:
            model_sched = apply_weight_compression(model_sched, config)
        path_sched = os.path.join(temp_dir, "message_schedule.mlpackage")
        model_sched.save(path_sched)

        # ─── Build sub-function: compress ───
        print("  [3/3] Building compress (sub-function, inspection only)...")
        prog_comp = build_compress_function(codegen)
        model_comp = ct.convert(prog_comp, **_get_convert_kwargs(config, is_stateful=False))
        if config.enable_palettization:
            model_comp = apply_weight_compression(model_comp, config)
        path_comp = os.path.join(temp_dir, "compress.mlpackage")
        model_comp.save(path_comp)

        # ─── Combine into multi-function model ───
        print("\n  Combining into multi-function model (with weight deduplication)...")
        desc = MultiFunctionDescriptor()

        # Primary function: sha256d (source "main" → target "sha256d")
        desc.add_function(path_sha256d, "main", "sha256d")

        # Sub-functions: message_schedule, compress (share weights via dedup)
        desc.add_function(path_sched, "main", "message_schedule")
        desc.add_function(path_comp, "main", "compress")

        # Default function is the primary
        desc.default_function_name = "sha256d"

        save_multifunction(desc, output_path)
        print(f"Model saved to {output_path}")

    finally:
        import shutil
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

    return output_path


# ─── Main Entry Point ───

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Tropical IR SHA-256d for Apple Neural Engine (coremltools 9.0)")
    parser.add_argument("--output", default=".", help="Output directory for .mlpackage")
    parser.add_argument("--no-int8-io", action="store_true",
                       help="Disable int8 I/O quantization (coremltools 9.0)")
    parser.add_argument("--no-compression", action="store_true",
                       help="Disable weight palettization/quantization")
    parser.add_argument("--debug-pipeline", action="store_true",
                       help="Use EMPTY pass pipeline (no optimization, for debugging)")
    parser.add_argument("--validate-only", action="store_true",
                       help="Only run ANE constraint validation")
    args = parser.parse_args()

    if args.validate_only:
        checker = ANEConstraintChecker(
            target_family="A15", ane_version="v10",
            deployment_target="iOS26",
        )
        violations = checker.validate_sha256d_model(
            batch_size=1, use_int8_io=not args.no_int8_io,
            use_state=True,
        )
        if violations:
            for v in violations:
                print(f"[{v.severity}] {v.boundary_type.value}: {v.message}")
        else:
            print("All ANE constraints satisfied.")
        sys.exit(0 if not any(v.severity == "error" for v in violations) else 1)

    output_path = build_model(
        output_dir=args.output,
        int8_io=not args.no_int8_io,
        compress_weights=not args.no_compression,
        pass_pipeline="EMPTY" if args.debug_pipeline else "DEFAULT",
    )
    print(f"\nModel ready: {output_path}")
