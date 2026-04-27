"""
semiring.py — Abstract semiring interface and concrete semiring implementations

Implements the algebraic foundation for the Tropical IR. Each semiring provides:
    - additive identity (zero element)
    - multiplicative identity (one element)
    - additive operation (⊕)
    - multiplicative operation (⊙)
    - FP16 emulation mapping (how semiring ops map to ANE FP16 operations)

The key theoretical insight (Zhang et al. 2018, arXiv:1805.07091):
    "Feedforward ReLU networks with integer weights and linear output
     are exactly tropical rational functions."

This means:
    ReLU(x) = max(0, x) = 0 ⊕ x   in the max-plus semiring
    Affine(x) = Wx + b = ⊕ᵢ(wᵢⱼ + xⱼ) + bᵢ  (tropical matrix multiply)
    Maxout(x) = max(wᵢ·x + bᵢ) = tropical polynomial

For SHA-256d, we work in the Boolean semiring where:
    AND = semiring multiplication (⊙)
    OR  = semiring addition (⊕)
    XOR = ring difference: a ⊕ b = (a ⊙ b') ⊕ (a' ⊙ b)

But we EMULATE these using FP16 on the ANE:
    AND(a,b) = a * b           (FP16 mul → PE ScaledEW)
    OR(a,b)  = max(a, b)       (FP16 max → PE ElementwiseMax → tropical ⊕)
    XOR(a,b) = |a - b|         (FP16 abs-sub → PE ElementwiseAbs)
    NOT(a)   = 1.0 - a         (FP16 sub → PE ScaledEW)

With coremltools 9.0 int8 I/O (iOS26+), bit-sliced values {0,1} can also be
transported as int8, reducing I/O bandwidth by 50% vs FP16. The internal
compute remains FP16 (ANE native).

This semiring abstraction enables:
    1. Algebraic optimization (semiring-aware DCE, identity/absorbing element elision)
    2. Fusion analysis (tropical polynomial composition → ANE engine layer fusion)
    3. Range analysis (tropical polytopes → ANE L2 buffer sizing)
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Tuple
import numpy as np


class Semiring(ABC):
    """
    Abstract semiring (S, ⊕, ⊙) with additive identity and multiplicative identity.

    A semiring satisfies:
        (S, ⊕) is a commutative monoid with identity 0̇
        (S, ⊙) is a monoid with identity 1̇
        ⊙ distributes over ⊕
        0̇ is absorbing for ⊙: a ⊙ 0̇ = 0̇
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of this semiring."""
        ...

    @abstractmethod
    def add(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Semiring addition: a ⊕ b"""
        ...

    @abstractmethod
    def multiply(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Semiring multiplication: a ⊙ b"""
        ...

    @property
    @abstractmethod
    def additive_identity(self) -> float:
        """The zero element 0̇ such that a ⊕ 0̇ = a"""
        ...

    @property
    @abstractmethod
    def multiplicative_identity(self) -> float:
        """The one element 1̇ such that a ⊙ 1̇ = a"""
        ...

    @abstractmethod
    def mil_op_name(self, op: str) -> str:
        """Map semiring operation to MIL (Model Intermediate Language) op name."""
        ...

    @abstractmethod
    def ane_engine(self, op: str) -> str:
        """Which ANE engine handles this operation: 'NE', 'PE', or 'TE'."""
        ...

    @abstractmethod
    def fusion_category(self, op: str) -> str:
        """ANEC fusion category for this operation."""
        ...


class BooleanSemiring(Semiring):
    """
    Boolean semiring: ({0, 1}, OR, AND)

    The foundational semiring for SHA-256 bitwise operations.
    In FP16 emulation on the ANE:
        OR(a, b)  = max(a, b)     → PE ElementwiseMax  → PEFUSED_ELEMENTWISE
        AND(a, b) = a * b         → PE ScaledEW (mul)   → PEFUSED_ELEMENTWISE

    Theorem (Boolean-Tropical connection):
        Boolean OR is structurally identical to tropical max-plus addition.
        Boolean AND is structurally identical to tropical max-plus multiplication
        when values are in {0, 1}, since 0 + 0 = 0, 0 + 1 = 1, 1 + 1 = 2 ≡ 1.
        In FP16: AND(a,b) = a*b preserves {0.0, 1.0} ⊂ FP16.
    """

    @property
    def name(self) -> str:
        return "Boolean"

    def add(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Boolean OR: max(a, b) in FP16 emulation"""
        return np.maximum(a, b)

    def multiply(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Boolean AND: a * b in FP16 emulation"""
        return a * b

    @property
    def additive_identity(self) -> float:
        """0 — OR(x, 0) = x"""
        return 0.0

    @property
    def multiplicative_identity(self) -> float:
        """1 — AND(x, 1) = x"""
        return 1.0

    def mil_op_name(self, op: str) -> str:
        mapping = {
            "add": "maximum",       # OR → max (tropical ⊕)
            "multiply": "mul",      # AND → multiply (tropical ⊙)
            "complement": "sub",    # NOT → 1 - x
            "xor": "abs",           # XOR → |a - b| (ring difference)
        }
        return mapping.get(op, op)

    def ane_engine(self, op: str) -> str:
        mapping = {
            "add": "PE",            # ElementwiseMax on PE
            "multiply": "PE",       # ScaledEW on PE
            "complement": "PE",     # Sub on PE
            "xor": "PE",            # Abs on PE
        }
        return mapping.get(op, "PE")

    def fusion_category(self, op: str) -> str:
        mapping = {
            "add": "PEFUSED_ELEMENTWISE",
            "multiply": "PEFUSED_ELEMENTWISE",
            "complement": "PEFUSED_ELEMENTWISE",
            "xor": "PEFUSED_ELEMENTWISE",
        }
        return mapping.get(op, "PEFUSED_ELEMENTWISE")


class MaxPlusSemiring(Semiring):
    """
    Tropical max-plus semiring: (R ∪ {-∞}, max, +)

    Key theorem (Zhang et al. 2018):
        "A feedforward ReLU network ν: R^d → R with integer weights
         and linear output layer is a tropical rational function."

    This means:
        ReLU(x) = max(0, x) = 0 ⊕ x     (tropical addition)
        Affine(x) = W·x + b              (tropical matrix multiply)
        Maxout(x) = max(wᵢ·x + bᵢ)      (tropical polynomial)

    For ANE:
        max(a, b)  → PE ElementwiseMax → fuses into PEFUSED_ELEMENTWISE
        a + b      → PE ScaledEW Add   → fuses into PEFUSED_ELEMENTWISE
        ReLU(a)    → PE OutputReLU     → fuses as OutputReLUAtom

    Tropical polynomial composition = layer stacking:
        f(g(x)) where f, g are tropical polynomials → single fused PE layer
        (This is the algebraic basis for ANE fusion patterns)
    """

    @property
    def name(self) -> str:
        return "MaxPlus"

    def add(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Tropical addition: max(a, b)"""
        return np.maximum(a, b)

    def multiply(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Tropical multiplication: a + b"""
        return a + b

    @property
    def additive_identity(self) -> float:
        """-∞ — max(x, -∞) = x"""
        return float('-inf')

    @property
    def multiplicative_identity(self) -> float:
        """0 — x + 0 = x"""
        return 0.0

    def mil_op_name(self, op: str) -> str:
        mapping = {
            "add": "maximum",
            "multiply": "add",
            "relu": "relu",
        }
        return mapping.get(op, op)

    def ane_engine(self, op: str) -> str:
        mapping = {
            "add": "PE",
            "multiply": "PE",
            "relu": "PE",
        }
        return mapping.get(op, "PE")

    def fusion_category(self, op: str) -> str:
        mapping = {
            "add": "PEFUSED_ELEMENTWISE",
            "multiply": "PEFUSED_ELEMENTWISE",
            "relu": "PEFUSED_ELEMENTWISE",  # OutputReLUAtom
        }
        return mapping.get(op, "PEFUSED_ELEMENTWISE")


class MinPlusSemiring(Semiring):
    """
    Tropical min-plus semiring: (R ∪ {+∞}, min, +)

    Used for shortest-path optimization and range analysis.
    Tropical polytopes over the min-plus semiring provide tight bounds
    on neural network intermediate activations (arXiv:2108.00893).

    For ANE:
        min(a, b)  → PE ElementwiseMin → PEFUSED_ELEMENTWISE
        a + b      → PE ScaledEW Add   → PEFUSED_ELEMENTWISE
    """

    @property
    def name(self) -> str:
        return "MinPlus"

    def add(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Tropical addition: min(a, b)"""
        return np.minimum(a, b)

    def multiply(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Tropical multiplication: a + b"""
        return a + b

    @property
    def additive_identity(self) -> float:
        """+∞ — min(x, +∞) = x"""
        return float('inf')

    @property
    def multiplicative_identity(self) -> float:
        """0 — x + 0 = x"""
        return 0.0

    def mil_op_name(self, op: str) -> str:
        mapping = {
            "add": "minimum",
            "multiply": "add",
        }
        return mapping.get(op, op)

    def ane_engine(self, op: str) -> str:
        mapping = {
            "add": "PE",
            "multiply": "PE",
        }
        return mapping.get(op, "PE")

    def fusion_category(self, op: str) -> str:
        return "PEFUSED_ELEMENTWISE"


@dataclass
class TropicalWeights:
    """
    Weight matrices for rotation/shift operations as tropical linear maps.

    In the tropical IR, bit rotations and shifts are LINEAR MAPS in the
    Boolean semiring (permutation matrices). They map to 1×1 convolutions
    on the ANE, which land on the NE engine as NEFUSED_CONV.

    This is the key insight from the original ANE-sha256d: instead of
    using gather/slice (which the ANE cannot execute), rotations are
    expressed as matrix multiplications (1×1 convs) with fixed 0/1 weights.

    coremltools 9.0 optimization: These 0/1 weight matrices are ideal
    candidates for 1-bit palettization via ct.optimize.coreml.palettize_weights,
    reducing each 32×32×FP16 (2KB) matrix to ~128 bytes — a 16× reduction.

    From the ANEC analysis:
        - NEFUSED_CONV supports: InputDeQuant → PreScale → InputReLU →
          NEConvAtom → Activation → GOC → PostScale → Quant
        - 1×1 conv with FP16 weights is the simplest NEFUSED_CONV
        - Kernel size 1×1 = power of 2 (satisfies kernel constraints)
        - No dilation, no grouping → always passes validation
    """
    rotr_cache: dict = field(default_factory=dict)
    shl_cache: dict = field(default_factory=dict)
    shr_cache: dict = field(default_factory=dict)

    def get_rotr_matrix(self, k: int, width: int = 32) -> np.ndarray:
        """
        Rotation-right permutation matrix: maps bit (i+k)%width → bit i.
        In the Boolean semiring, this is a linear map (permutation matrix).
        On the ANE, this becomes a 1×1 convolution with FP16 0/1 weights.
        """
        key = (k, width)
        if key not in self.rotr_cache:
            W = np.zeros((width, width, 1, 1), dtype=np.float16)
            for i in range(width):
                W[i, (i + k) % width, 0, 0] = 1.0
            self.rotr_cache[key] = W
        return self.rotr_cache[key]

    def get_shl_matrix(self, k: int, width: int = 32) -> np.ndarray:
        """
        Shift-left matrix: bit i → bit (i+k) if in range, else 0.
        Upper-triangular with shifted diagonal.
        """
        key = (k, width)
        if key not in self.shl_cache:
            W = np.zeros((width, width, 1, 1), dtype=np.float16)
            for i in range(width):
                if i + k < width:
                    W[i + k, i, 0, 0] = 1.0
            self.shl_cache[key] = W
        return self.shl_cache[key]

    def get_shr_matrix(self, k: int, width: int = 32) -> np.ndarray:
        """
        Shift-right matrix: bit i → bit (i-k) if in range, else 0.
        Lower-triangular with shifted diagonal.
        """
        key = (k, width)
        if key not in self.shr_cache:
            W = np.zeros((width, width, 1, 1), dtype=np.float16)
            for i in range(width):
                if i - k >= 0:
                    W[i - k, i, 0, 0] = 1.0
            self.shr_cache[key] = W
        return self.shr_cache[key]