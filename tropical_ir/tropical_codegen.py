"""
tropical_codegen.py — Tropical IR to CoreML MIL code generator

Compiles Tropical IR graphs into CoreML MLProgram models using coremltools 9.0.

Key design decisions based on ANEC reverse engineering:

1. 1×1 Convolutions for rotations/shifts → NEFUSED_CONV
   - Kernel 1×1 = power of 2 ✓
   - No dilation ✓, No grouping ✓, FP16 weights ✓

2. Elementwise operations for Boolean/tropical ops → PEFUSED_ELEMENTWISE
   - mul = AND (semiring ⊙) → mb.mul
   - max = OR (tropical ⊕) → mb.maximum
   - abs(sub) = XOR (ring difference) → mb.abs(mb.sub(...))
   - sub(1,x) = NOT → mb.sub(mb.const(1.0), x)

3. coremltools 9.0 Multi-Function (CORRECTED in v3):
   The model has ONE primary function `sha256d` that runs the complete
   stateful double-hash pipeline in a single call. Two sub-functions
   `message_schedule` and `compress` are exposed for inspection only —
   they share weights with the main function via constant deduplication
   in save_multifunction(), but the user calls ONLY `sha256d`.

   Previous versions incorrectly exposed 5 top-level entry points
   (sha256d_full, sha256d_full_stateful, sha256d_first, sha256d_second,
   sha256_compress), which misused the multi-function feature.

4. coremltools 9.0 State management:
   - mb.StateTensorSpec for persistent hash state
   - mb.read_state / mb.coreml_update_state for state access
   - State is used WITHIN the main function to carry H1 between
     the two compression passes — NOT to shuttle data between
     separate function calls.

5. coremltools 9.0 int8 I/O (iOS26+):
   - Bit-sliced values {0,1} fit in int8 → 50% I/O bandwidth savings
   - ct.TensorType(dtype=np.int8) for model inputs/outputs
   - Internal compute remains FP16 (ANE native)

6. Optimization hints (coremltools 9.0):
   - reshapeFrequency: Infrequent (SHA-256 has fixed-shape tensors)
   - specializationStrategy: FastPrediction
   - allowLowPrecisionAccumulationOnGPU: True (new in 9.0)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

try:
    import coremltools as ct
    from coremltools.converters import mil as mil
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types as mil_types
    from coremltools.models import MLModel
    MultiFunctionDescriptor = ct.utils.MultiFunctionDescriptor
    save_multifunction = ct.utils.save_multifunction
    HAS_COREMLTOOLS = True
except ImportError:
    HAS_COREMLTOOLS = False


@dataclass
class MILCodegenConfig:
    """Configuration for the Tropical IR → MIL code generation."""
    # Deployment target — iOS26 required for int8 I/O and state read/write
    minimum_deployment_target: str = "iOS26"

    # Compute configuration
    compute_precision: str = "FLOAT16"
    compute_unit: str = "CPU_AND_NE"

    # Batch configuration
    batch_size: int = 1
    max_batch_size: int = 1024

    # ANE optimization hints (coremltools 9.0)
    reshape_frequency: str = "Infrequent"
    specialization_strategy: str = "FastPrediction"
    allow_low_precision_accumulation_on_gpu: bool = True  # NEW in 9.0

    # SHA-256 specific
    word_bits: int = 32
    num_words_state: int = 8
    num_words_block: int = 16
    num_rounds: int = 64

    # Multi-function configuration (CORRECTED v3):
    # Only the primary function is meant to be called by users.
    # Sub-functions are for inspection/debugging and share weights.
    enable_sub_functions: bool = True
    primary_function_name: str = "sha256d"
    sub_function_names: List[str] = field(default_factory=lambda: [
        "message_schedule",
        "compress",
    ])

    # coremltools 9.0 features
    enable_state: bool = True        # Use StateTensorSpec for hash state
    enable_int8_io: bool = True      # Use int8 I/O (requires iOS26)
    enable_palettization: bool = True  # 1-bit palettize rotation weights

    # Pass pipeline
    pass_pipeline: str = "DEFAULT"   # "DEFAULT", "EMPTY", or custom

    def get_deployment_target(self):
        """Return the ct.target enum value for the deployment target."""
        return getattr(ct.target, self.minimum_deployment_target, ct.target.iOS26)

    def get_optimization_hints(self) -> dict:
        """Return optimization hints dict for MLModel loading (coremltools 9.0)."""
        hints = {}
        if self.reshape_frequency == "Infrequent":
            hints["reshapeFrequency"] = ct.ReshapeFrequency.Infrequent
        else:
            hints["reshapeFrequency"] = ct.ReshapeFrequency.Frequent
        if self.specialization_strategy == "FastPrediction":
            hints["specializationStrategy"] = ct.SpecializationStrategy.FastPrediction
        hints["allowLowPrecisionAccumulationOnGPU"] = self.allow_low_precision_accumulation_on_gpu
        return hints

    def get_pass_pipeline(self):
        """Return the ct.PassPipeline for conversion."""
        if self.pass_pipeline == "EMPTY":
            return ct.PassPipeline.EMPTY
        return ct.PassPipeline.DEFAULT


class TropicalIRToMIL:
    """
    Compiles Tropical IR operations into CoreML MIL operations.

    Respects ANE constraint rules:
        - All tensors are 4D (N, C, H, W) where C=32 for bit-slicing
        - All computations are FP16
        - Rotations/shifts use 1×1 conv (NE engine)
        - Boolean/tropical ops use elementwise (PE engine)
        - State tensors use mb.StateTensorSpec (coremltools 9.0)
        - int8 I/O for bit-sliced tensors (coremltools 9.0, iOS26+)
    """

    def __init__(self, config: MILCodegenConfig = None):
        self.config = config or MILCodegenConfig()
        self._weight_cache: Dict[str, np.ndarray] = {}

    # ─── Weight Matrix Generation ───

    def _rotr_weight(self, k: int, width: int = 32) -> np.ndarray:
        key = f"rotr_{k}_{width}"
        if key not in self._weight_cache:
            W = np.zeros((width, width, 1, 1), dtype=np.float16)
            for i in range(width):
                W[i, (i + k) % width, 0, 0] = 1.0
            self._weight_cache[key] = W
        return self._weight_cache[key]

    def _shl_weight(self, k: int, width: int = 32) -> np.ndarray:
        key = f"shl_{k}_{width}"
        if key not in self._weight_cache:
            W = np.zeros((width, width, 1, 1), dtype=np.float16)
            for i in range(width):
                if i + k < width:
                    W[i + k, i, 0, 0] = 1.0
            self._weight_cache[key] = W
        return self._weight_cache[key]

    def _shr_weight(self, k: int, width: int = 32) -> np.ndarray:
        key = f"shr_{k}_{width}"
        if key not in self._weight_cache:
            W = np.zeros((width, width, 1, 1), dtype=np.float16)
            for i in range(width):
                if i - k >= 0:
                    W[i - k, i, 0, 0] = 1.0
            self._weight_cache[key] = W
        return self._weight_cache[key]

    # ─── MIL Operation Builders ───

    def build_rotr(self, x, k: int, name: str):
        W = self._rotr_weight(k)
        weight_const = mb.const(val=W, name=f"{name}_w")
        return mb.conv(x=x, weight=weight_const,
                       strides=[1, 1], pad_type="valid", name=name)

    def build_shl(self, x, k: int, name: str):
        W = self._shl_weight(k)
        weight_const = mb.const(val=W, name=f"{name}_w")
        return mb.conv(x=x, weight=weight_const,
                       strides=[1, 1], pad_type="valid", name=name)

    def build_shr(self, x, k: int, name: str):
        W = self._shr_weight(k)
        weight_const = mb.const(val=W, name=f"{name}_w")
        return mb.conv(x=x, weight=weight_const,
                       strides=[1, 1], pad_type="valid", name=name)

    def build_and(self, a, b, name: str):
        return mb.mul(x=a, y=b, name=name)

    def build_or(self, a, b, name: str):
        return mb.maximum(x=a, y=b, name=name)

    def build_xor(self, a, b, name: str):
        diff = mb.sub(x=a, y=b, name=f"{name}_diff")
        return mb.abs(x=diff, name=name)

    def build_not(self, a, name: str):
        one = mb.const(val=1.0, name=f"{name}_one")
        return mb.sub(x=one, y=a, name=name)

    def build_xor3(self, a, b, c, name: str):
        ab = self.build_xor(a, b, f"{name}_xor_ab")
        return self.build_xor(ab, c, f"{name}_xor_abc")

    def build_maj(self, a, b, c, name: str):
        ab = mb.mul(x=a, y=b, name=f"{name}_ab")
        ac = mb.mul(x=a, y=c, name=f"{name}_ac")
        bc = mb.mul(x=b, y=c, name=f"{name}_bc")
        ab_or_ac = mb.maximum(x=ab, y=ac, name=f"{name}_ab_ac")
        return mb.maximum(x=ab_or_ac, y=bc, name=name)

    def build_ch(self, e, f, g, name: str):
        fg = self.build_xor(f, g, f"{name}_fg_xor")
        efg = self.build_and(e, fg, f"{name}_e_and_fg")
        return self.build_xor(g, efg, name)

    def build_add2(self, a, b, name: str, width: int = 32):
        p = self.build_xor(a, b, f"{name}_p0")
        g = self.build_and(a, b, f"{name}_g0")
        for d in [1, 2, 4, 8, 16]:
            g_shifted = self.build_shl(g, d, f"{name}_gs_{d}")
            p_shifted = self.build_shl(p, d, f"{name}_ps_{d}")
            pg = self.build_and(p, g_shifted, f"{name}_pg_{d}")
            g = self.build_or(g, pg, f"{name}_g_{d}")
            p = self.build_and(p, p_shifted, f"{name}_p_{d}")
        sum_ab = self.build_xor(a, b, f"{name}_sum_ab")
        carry_shifted = self.build_shl(g, 1, f"{name}_carry_shift")
        return self.build_xor(sum_ab, carry_shifted, name)

    def build_csa(self, a, b, c, name: str):
        s = self.build_xor3(a, b, c, f"{name}_sum")
        c_out = self.build_maj(a, b, c, f"{name}_carry")
        return s, c_out

    def build_add3(self, a, b, c, name: str, width: int = 32):
        s, carry = self.build_csa(a, b, c, f"{name}_csa")
        carry_shifted = self.build_shl(carry, 1, f"{name}_carry_shl")
        return self.build_add2(s, carry_shifted, f"{name}_cpa", width)

    def build_add4(self, a, b, c, d_op, name: str, width: int = 32):
        """4-operand adder: 2× CSA + CPA."""
        s1, c1 = self.build_csa(a, b, c, f"{name}_csa1")
        c1_shifted = self.build_shl(c1, 1, f"{name}_c1_shl")
        s2, c2 = self.build_csa(s1, d_op, c1_shifted, f"{name}_csa2")
        c2_shifted = self.build_shl(c2, 1, f"{name}_c2_shl")
        return self.build_add2(s2, c2_shifted, f"{name}_cpa", width)

    def build_add5(self, a, b, c, d_op, e, name: str, width: int = 32):
        """5-operand adder: 3× CSA + CPA."""
        s1, c1 = self.build_csa(a, b, c, f"{name}_csa1")
        c1s = self.build_shl(c1, 1, f"{name}_c1s")
        s2, c2 = self.build_csa(s1, d_op, c1s, f"{name}_csa2")
        c2s = self.build_shl(c2, 1, f"{name}_c2s")
        s3, c3 = self.build_csa(s2, e, c2s, f"{name}_csa3")
        c3s = self.build_shl(c3, 1, f"{name}_c3s")
        return self.build_add2(s3, c3s, f"{name}_cpa", width)

    # ─── SHA-256 Round Functions ───

    def build_sigma0(self, a, name: str):
        r2 = self.build_rotr(a, 2, f"{name}_r2")
        r13 = self.build_rotr(a, 13, f"{name}_r13")
        r22 = self.build_rotr(a, 22, f"{name}_r22")
        t1 = self.build_xor(r2, r13, f"{name}_xor_1")
        return self.build_xor(t1, r22, name)

    def build_sigma1(self, e, name: str):
        r6 = self.build_rotr(e, 6, f"{name}_r6")
        r11 = self.build_rotr(e, 11, f"{name}_r11")
        r25 = self.build_rotr(e, 25, f"{name}_r25")
        t1 = self.build_xor(r6, r11, f"{name}_xor_1")
        return self.build_xor(t1, r25, name)

    def build_sigma0_small(self, x, name: str):
        r7 = self.build_rotr(x, 7, f"{name}_r7")
        r18 = self.build_rotr(x, 18, f"{name}_r18")
        s3 = self.build_shr(x, 3, f"{name}_s3")
        t1 = self.build_xor(r7, r18, f"{name}_xor_1")
        return self.build_xor(t1, s3, name)

    def build_sigma1_small(self, x, name: str):
        r17 = self.build_rotr(x, 17, f"{name}_r17")
        r19 = self.build_rotr(x, 19, f"{name}_r19")
        s10 = self.build_shr(x, 10, f"{name}_s10")
        t1 = self.build_xor(r17, r19, f"{name}_xor_1")
        return self.build_xor(t1, s10, name)

    # ─── Full SHA-256 Compression ───

    def build_compression(self, state, w_schedule, name: str):
        K_FP16 = [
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

        # Unpack state: (N, 32, 1, 8) → 8 words, each (N, 32, 1, 1)
        a = mb.slice_by_index(x=state, begin=[0,0,0,0], end=[1,32,1,1],
                              squeeze_mask=[False,False,False,False], name=f"{name}_a_s")
        b = mb.slice_by_index(x=state, begin=[0,0,0,1], end=[1,32,1,2],
                              squeeze_mask=[False,False,False,False], name=f"{name}_b_s")
        c = mb.slice_by_index(x=state, begin=[0,0,0,2], end=[1,32,1,3],
                              squeeze_mask=[False,False,False,False], name=f"{name}_c_s")
        d = mb.slice_by_index(x=state, begin=[0,0,0,3], end=[1,32,1,4],
                              squeeze_mask=[False,False,False,False], name=f"{name}_d_s")
        e = mb.slice_by_index(x=state, begin=[0,0,0,4], end=[1,32,1,5],
                              squeeze_mask=[False,False,False,False], name=f"{name}_e_s")
        f = mb.slice_by_index(x=state, begin=[0,0,0,5], end=[1,32,1,6],
                              squeeze_mask=[False,False,False,False], name=f"{name}_f_s")
        g = mb.slice_by_index(x=state, begin=[0,0,0,6], end=[1,32,1,7],
                              squeeze_mask=[False,False,False,False], name=f"{name}_g_s")
        h = mb.slice_by_index(x=state, begin=[0,0,0,7], end=[1,32,1,8],
                              squeeze_mask=[False,False,False,False], name=f"{name}_h_s")

        for t in range(64):
            rn = f"{name}_r{t}"
            wt = mb.slice_by_index(x=w_schedule, begin=[0,0,0,t], end=[1,32,1,t+1],
                                   squeeze_mask=[False,False,False,False], name=f"{rn}_wt_s")
            k_bits = np.zeros((1, 32, 1, 1), dtype=np.float16)
            for bit in range(32):
                k_bits[0, bit, 0, 0] = float((K_FP16[t] >> bit) & 1)
            kt = mb.const(val=k_bits, name=f"{rn}_kt")

            sig1 = self.build_sigma1(e, f"{rn}_sig1")
            ch = self.build_ch(e, f, g, f"{rn}_ch")
            t1 = self.build_add5(h, sig1, ch, kt, wt, f"{rn}_t1")

            sig0 = self.build_sigma0(a, f"{rn}_sig0")
            maj = self.build_maj(a, b, c, f"{rn}_maj")
            t2 = self.build_add2(sig0, maj, f"{rn}_t2")

            h = g; g = f; f = e
            e = self.build_add2(d, t1, f"{rn}_e_new")
            d = c; c = b; b = a
            a = self.build_add2(t1, t2, f"{rn}_a_new")

        result = mb.concat(values=[a, b, c, d, e, f, g, h], axis=3, name=f"{name}_cat")
        return result

    def build_message_schedule(self, w_init, name: str):
        w_list = []
        for t in range(16):
            wt = mb.slice_by_index(x=w_init, begin=[0,0,0,t], end=[1,32,1,t+1],
                                   squeeze_mask=[False,False,False,False], name=f"{name}_w{t}_s")
            w_list.append(wt)
        for t in range(16, 64):
            rn = f"{name}_sch{t}"
            sig1_small = self.build_sigma1_small(w_list[t-2], f"{rn}_sig1s")
            sig0_small = self.build_sigma0_small(w_list[t-15], f"{rn}_sig0s")
            wt = self.build_add4(sig1_small, w_list[t-7], sig0_small, w_list[t-16], rn)
            w_list.append(wt)
        return mb.concat(values=w_list, axis=3, name=name)

    # ─── coremltools 9.0 State Operations ───

    def build_state_write(self, state_var, value, name: str):
        """
        Write value to persistent model state (coremltools 9.0).

        Uses mb.coreml_update_state which atomically writes and reads back,
        making the updated value immediately available to subsequent ops.
        """
        mb.coreml_update_state(state=state_var, value=value)
        return mb.read_state(input=state_var, name=name)

    def build_state_read(self, state_var, name: str):
        """
        Read from persistent model state (coremltools 9.0).
        """
        return mb.read_state(input=state_var, name=name)
