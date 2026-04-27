"""
tropical_ir — Tropical Intermediate Representation for ANE-bound Computation

This module implements a semiring-aware IR that bridges tropical algebra theory
with Apple Neural Engine compilation constraints. The core insight is that
Boolean algebra and tropical (max-plus / min-plus) semirings share structural
properties that can be unified under a single algebraic framework:

    Boolean semiring:  ({0,1}, OR, AND)     — SHA-256 bitwise operations
    Max-plus tropical: (R∪{-∞}, max, +)     — ReLU networks, ANE PE engine
    Min-plus tropical: (R∪{+∞}, min, +)     — Shortest-path optimization

coremltools 9.0 features integrated:
    - State management (StateTensorSpec, read_state, coreml_update_state)
    - int8 I/O quantization for bit-sliced tensors
    - iOS26 / macOS26 deployment target (CoreML9 opset)
    - PassPipeline for optimization control
    - Weight palettization for rotation matrices
    - Updated optimization hints (allowLowPrecisionAccumulationOnGPU)

Multi-function model layout (v3, corrected):
    The model has ONE primary function `sha256d` that runs the complete
    double-hash pipeline. Two sub-functions `message_schedule` and `compress`
    are included for inspection/debugging and share weights with the main
    function via constant deduplication in save_multifunction().

Key references:
    - Zhang, Naitzat & Lim (2018): "Tropical Geometry of Deep Neural Networks"
      arXiv:1805.07091 — ReLU networks ARE tropical rational functions
    - Charisopoulos & Maragos (2018): "Tropical Approach to Neural Networks
      with Piecewise Linear Activations" arXiv:1805.08749
    - Leobas & Pereira (2020): "Semiring Optimizations" OOPSLA —
      Compiler optimization over any semiring structure
    - PALMA (2026): arXiv:2601.17028 — Tropical algebra on ARM architectures
"""

from .semiring import (
    Semiring,
    BooleanSemiring,
    MaxPlusSemiring,
    MinPlusSemiring,
    TropicalWeights,
)
from .tropical_ir import (
    TropicalIRNode,
    TropicalIRGraph,
    SemiringAdd,
    SemiringMultiply,
    TropicalPolynomial,
    TropicalRational,
    ScalarConst,
    TensorConst,
    RotR,
    ShiftL,
    ShiftR,
    CarrySaveAdd,
    PrefixCarryPropagate,
    SHA256Round,
    CompressionBlock,
    StateRead,
    StateWrite,
)
from .ane_constraints import (
    ANEConstraintChecker,
    ANEConstraintViolation,
    TensorFormat,
    FusionBoundary,
)
from .tropical_codegen import (
    TropicalIRToMIL,
    MILCodegenConfig,
)

__version__ = "4.0.0"
__all__ = [
    "Semiring", "BooleanSemiring", "MaxPlusSemiring", "MinPlusSemiring",
    "TropicalWeights",
    "TropicalIRNode", "TropicalIRGraph", "SemiringAdd",
    "SemiringMultiply", "TropicalPolynomial", "TropicalRational",
    "ScalarConst", "TensorConst", "RotR", "ShiftL", "ShiftR",
    "CarrySaveAdd", "PrefixCarryPropagate", "SHA256Round",
    "CompressionBlock", "StateRead", "StateWrite",
    "ANEConstraintChecker", "ANEConstraintViolation", "TensorFormat",
    "FusionBoundary",
    "TropicalIRToMIL", "MILCodegenConfig",
]