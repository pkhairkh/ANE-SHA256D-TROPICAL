"""
tropical_ir.py — Tropical Intermediate Representation nodes and graph

Implements the IR layer of the tropical algebra framework. Each IR node
corresponds to a semiring operation that can be:
    1. Algebraically optimized using semiring identities (Leobas & Pereira 2020)
    2. Checked against ANE hardware constraints (from ANEC reverse engineering)
    3. Compiled to CoreML MIL operations (via tropical_codegen.py)

The IR follows the ANEC fusion atom ordering (from the Zin compiler analysis):

    NE Engine Layer ordering:
        Input-side:  DeQuant → PreScale → InputReLU → Transpose → Texture
        Primary:     NEConvAtom (1×1 conv for rotations/shifts)
        Output-side: Activation → GOC → PostScale → Quant

    PE Engine Layer ordering:
        Input-side:  InputDeQuant → InputReLU → InputTranspose
        Primary:     ScaledEW (elementwise) / Reduction
        Output-side: PerChannelGOC → OutputTranspose → OutputGOC →
                     OutputReLU → PostScale

Our IR nodes map to these orderings to maximize fusion opportunities.

coremltools 9.0 additions:
    - STATE_READ / STATE_WRITE node types for persistent hash state
    - These map to mb.read_state / mb.coreml_update_state
    - Used within the main sha256d function to persist H1 between
      the two compression passes, eliminating CPU round-trips
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
from enum import Enum, auto
import numpy as np


class IRNodeType(Enum):
    """Classification of IR node types following ANEC atom taxonomy."""
    # Scalar/Tensor constants
    SCALAR_CONST = auto()
    TENSOR_CONST = auto()

    # Semiring operations (universal)
    SEMIRING_ADD = auto()       # ⊕ — OR in Boolean, max in MaxPlus, min in MinPlus
    SEMIRING_MUL = auto()       # ⊙ — AND in Boolean, + in tropical

    # Derived Boolean operations (expressed via semiring ops)
    SEMIRING_XOR = auto()       # Ring difference: (a⊙b')⊕(a'⊙b)
    SEMIRING_NOT = auto()       # Complement: 1̇ ⊖ a

    # Tropical polynomial / rational function
    TROPICAL_POLYNOMIAL = auto()   # max/monomial sum
    TROPICAL_RATIONAL = auto()     # f(x) - g(x) where f,g are tropical polynomials

    # ANE NE engine operations (1×1 conv permutations)
    ROTR = auto()               # Rotate-right via 1×1 conv → NEFUSED_CONV
    SHL = auto()                # Shift-left via 1×1 conv → NEFUSED_CONV
    SHR = auto()                # Shift-right via 1×1 conv → NEFUSED_CONV

    # Integer arithmetic emulated in FP16
    CARRY_SAVE_ADD = auto()     # 3:2 compressor → PE ScaledEW
    PREFIX_CARRY_PROP = auto()  # Kogge-Stone prefix → PE ScaledEW + Reduction

    # SHA-256 specific compound operations
    SHA256_CH = auto()          # Ch(e,f,g) = XOR(g, AND(e, XOR(f,g)))
    SHA256_MAJ = auto()         # Maj(a,b,c) = XOR(XOR(AND(a,b), AND(a,c)), AND(b,c))
    SHA256_SIGMA0 = auto()      # Σ0(a) = ROTR(2) XOR ROTR(13) XOR ROTR(22)
    SHA256_SIGMA1 = auto()      # Σ1(e) = ROTR(6) XOR ROTR(11) XOR ROTR(25)
    SHA256_SIGMA0_SMALL = auto()  # σ0(x) = ROTR(7) XOR ROTR(18) XOR SHR(3)
    SHA256_SIGMA1_SMALL = auto()  # σ1(x) = ROTR(17) XOR ROTR(19) XOR SHR(10)

    # Compound operations
    SHA256_ROUND = auto()       # Full SHA-256 round
    COMPRESSION_BLOCK = auto()  # 64-round compression

    # State management (coremltools 9.0 — used WITHIN the main function)
    STATE_READ = auto()         # mb.read_state — read persistent state tensor
    STATE_WRITE = auto()        # mb.coreml_update_state — write + read-back state


class ANEEngine(Enum):
    """ANE execution engine assignment (from ANEC analysis)."""
    NE = "NE"       # Neural Engine — convolutions, matmul, pooling
    PE = "PE"       # Processing Element — elementwise, reduction, GOC
    TE = "TE"       # Transpose Engine — transposes, reshapes, reordering
    HOST = "HOST"   # CPU/GPU fallback (operation cannot land on ANE)


class FusionBoundaryType(Enum):
    """Types of fusion boundaries (from ANEC reverse engineering)."""
    NONE = "none"
    MEMORY_PRESSURE = "memory_pressure"
    FORMAT_MISMATCH = "format_mismatch"
    ACTIVE_NE_CONSTRAINT = "active_ne"
    QUANT_INCOMPAT = "quant_incompat"
    ARCH_LIMIT = "arch_limit"
    DIM_CONSTRAINT = "dim_constraint"
    INTERLEAVE_CONSTRAINT = "interleave"
    DYNAMIC_SHAPE = "dynamic_shape"
    PALETTE_CONFLICT = "palette_conflict"
    ENGINE_MISMATCH = "engine_mismatch"


@dataclass
class TropicalIRNode:
    """
    A single node in the Tropical IR graph.

    Each node represents a semiring-level operation that maps to one or more
    ANE engine layer atoms. The node tracks:
        - Its semiring context (which algebraic rules apply)
        - Its ANE engine assignment (NE, PE, TE, or HOST)
        - Its fusion category (for the ANEC ZinFusionPatterns system)
        - Constraint metadata (for ANE placement validation)
    """
    node_type: IRNodeType
    name: str
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)

    # ANE placement metadata
    engine: ANEEngine = ANEEngine.PE
    fusion_category: str = "PEFUSED_ELEMENTWISE"
    fusion_atom_order: int = 0

    # Constraint metadata (populated by ANEConstraintChecker)
    tensor_rank: int = 4
    batch_size: int = 1
    depth_size: int = 1
    channel_count: int = 32
    spatial_dims: Tuple[int, int] = (1, 1)
    dtype: str = "fp16"
    interleave: int = 1

    # Semiring context
    semiring_name: str = "Boolean"

    def is_fusable_with(self, other: TropicalIRNode) -> Tuple[bool, Optional[FusionBoundaryType]]:
        """
        Check if this node can be fused with another node in an ANE engine layer.
        """
        if self.engine != other.engine:
            return False, FusionBoundaryType.ENGINE_MISMATCH
        if self.engine == ANEEngine.HOST or other.engine == ANEEngine.HOST:
            return False, FusionBoundaryType.ARCH_LIMIT
        if self.fusion_atom_order >= other.fusion_atom_order:
            if other.fusion_atom_order != 0:
                return False, FusionBoundaryType.FORMAT_MISMATCH
        if self.interleave != other.interleave:
            return False, FusionBoundaryType.INTERLEAVE_CONSTRAINT
        return True, None


@dataclass
class TropicalIRGraph:
    """
    A directed acyclic graph of TropicalIRNodes representing a computation.
    """
    name: str
    nodes: Dict[str, TropicalIRNode] = field(default_factory=dict)
    edges: List[Tuple[str, str]] = field(default_factory=list)
    semiring_name: str = "Boolean"

    def add_node(self, node: TropicalIRNode) -> str:
        self.nodes[node.name] = node
        return node.name

    def add_edge(self, src: str, dst: str) -> None:
        self.edges.append((src, dst))

    def get_fusion_clusters(self) -> List[List[str]]:
        clusters = []
        current_cluster = []
        visited = set()
        order = []

        def dfs(node_name):
            if node_name in visited:
                return
            visited.add(node_name)
            for src, dst in self.edges:
                if dst == node_name:
                    dfs(src)
            order.append(node_name)

        for name in self.nodes:
            dfs(name)

        for name in order:
            node = self.nodes[name]
            if not current_cluster:
                current_cluster = [name]
                continue
            last_node = self.nodes[current_cluster[-1]]
            fusable, boundary = last_node.is_fusable_with(node)
            if fusable:
                current_cluster.append(name)
            else:
                if len(current_cluster) > 1:
                    clusters.append(current_cluster)
                current_cluster = [name]
        if len(current_cluster) > 1:
            clusters.append(current_cluster)
        return clusters

    def apply_semiring_identities(self) -> int:
        """
        Apply semiring identity/absorbing element optimizations.

        Based on Leobas & Pereira (2020): "Semiring Optimizations:
        Dynamic Elision of Expressions with Identity and Absorbing Elements"
        """
        optimizations = 0
        nodes_to_remove = []

        for name, node in list(self.nodes.items()):
            if node.node_type == IRNodeType.SEMIRING_ADD:
                for inp_name in node.inputs:
                    if inp_name in self.nodes:
                        inp = self.nodes[inp_name]
                        if inp.node_type == IRNodeType.SCALAR_CONST:
                            if inp.attributes.get("value", None) == 0.0:
                                other_inputs = [i for i in node.inputs if i != inp_name]
                                if other_inputs:
                                    optimizations += 1
                                    nodes_to_remove.append(name)
            elif node.node_type == IRNodeType.SEMIRING_MUL:
                for inp_name in node.inputs:
                    if inp_name in self.nodes:
                        inp = self.nodes[inp_name]
                        if inp.node_type == IRNodeType.SCALAR_CONST:
                            if inp.attributes.get("value", None) == 1.0:
                                other_inputs = [i for i in node.inputs if i != inp_name]
                                if other_inputs:
                                    optimizations += 1
                                    nodes_to_remove.append(name)

        for name in nodes_to_remove:
            node = self.nodes[name]
            surviving_input = None
            for inp_name in node.inputs:
                if inp_name in self.nodes and self.nodes[inp_name].node_type != IRNodeType.SCALAR_CONST:
                    surviving_input = inp_name
                    break
            if surviving_input:
                self.edges = [
                    (src if src != name else surviving_input,
                     dst if dst != name else surviving_input)
                    for src, dst in self.edges
                ]
                del self.nodes[name]
        return optimizations


# --- Specialized IR Node Constructors ---

def ScalarConst(name: str, value: float) -> TropicalIRNode:
    return TropicalIRNode(
        node_type=IRNodeType.SCALAR_CONST, name=name,
        attributes={"value": value}, engine=ANEEngine.PE,
        fusion_category="CONST", fusion_atom_order=-1,
    )


def TensorConst(name: str, shape: tuple, values: np.ndarray) -> TropicalIRNode:
    return TropicalIRNode(
        node_type=IRNodeType.TENSOR_CONST, name=name,
        attributes={"shape": shape, "values": values}, engine=ANEEngine.NE,
        fusion_category="NEFUSED_CONV", fusion_atom_order=0,
    )


def SemiringAdd(name: str, inputs: List[str], semiring: str = "Boolean") -> TropicalIRNode:
    return TropicalIRNode(
        node_type=IRNodeType.SEMIRING_ADD, name=name, inputs=inputs,
        engine=ANEEngine.PE, fusion_category="PEFUSED_ELEMENTWISE",
        fusion_atom_order=4, semiring_name=semiring,
    )


def SemiringMultiply(name: str, inputs: List[str], semiring: str = "Boolean") -> TropicalIRNode:
    return TropicalIRNode(
        node_type=IRNodeType.SEMIRING_MUL, name=name, inputs=inputs,
        engine=ANEEngine.PE, fusion_category="PEFUSED_ELEMENTWISE",
        fusion_atom_order=4, semiring_name=semiring,
    )


def TropicalPolynomial(name: str, terms: List[str], semiring: str = "MaxPlus") -> TropicalIRNode:
    return TropicalIRNode(
        node_type=IRNodeType.TROPICAL_POLYNOMIAL, name=name, inputs=terms,
        engine=ANEEngine.PE, fusion_category="PEFUSED_ELEMENTWISE",
        fusion_atom_order=4, semiring_name=semiring,
    )


def TropicalRational(name: str, numerator: str, denominator: str,
                     semiring: str = "MaxPlus") -> TropicalIRNode:
    return TropicalIRNode(
        node_type=IRNodeType.TROPICAL_RATIONAL, name=name,
        inputs=[numerator, denominator], engine=ANEEngine.PE,
        fusion_category="PEFUSED_ELEMENTWISE", fusion_atom_order=4,
        semiring_name=semiring,
    )


def RotR(name: str, input_name: str, k: int) -> TropicalIRNode:
    return TropicalIRNode(
        node_type=IRNodeType.ROTR, name=name, inputs=[input_name],
        attributes={"k": k, "conv_type": "1x1_permutation"},
        engine=ANEEngine.NE, fusion_category="NEFUSED_CONV",
        fusion_atom_order=6, channel_count=32, spatial_dims=(1, 1),
    )


def ShiftL(name: str, input_name: str, k: int) -> TropicalIRNode:
    return TropicalIRNode(
        node_type=IRNodeType.SHL, name=name, inputs=[input_name],
        attributes={"k": k, "conv_type": "1x1_shift"},
        engine=ANEEngine.NE, fusion_category="NEFUSED_CONV",
        fusion_atom_order=6, channel_count=32, spatial_dims=(1, 1),
    )


def ShiftR(name: str, input_name: str, k: int) -> TropicalIRNode:
    return TropicalIRNode(
        node_type=IRNodeType.SHR, name=name, inputs=[input_name],
        attributes={"k": k, "conv_type": "1x1_shift"},
        engine=ANEEngine.NE, fusion_category="NEFUSED_CONV",
        fusion_atom_order=6, channel_count=32, spatial_dims=(1, 1),
    )


def CarrySaveAdd(name: str, a: str, b: str, c: str) -> TropicalIRNode:
    return TropicalIRNode(
        node_type=IRNodeType.CARRY_SAVE_ADD, name=name, inputs=[a, b, c],
        engine=ANEEngine.PE, fusion_category="PEFUSED_ELEMENTWISE",
        fusion_atom_order=4, attributes={"outputs": ["sum", "carry"]},
    )


def PrefixCarryPropagate(name: str, a: str, b: str, width: int = 32) -> TropicalIRNode:
    return TropicalIRNode(
        node_type=IRNodeType.PREFIX_CARRY_PROP, name=name, inputs=[a, b],
        attributes={"width": width, "depth": 5}, engine=ANEEngine.PE,
        fusion_category="PEFUSED_ELEMENTWISE", fusion_atom_order=4,
    )


def SHA256Round(name: str, round_index: int) -> TropicalIRNode:
    return TropicalIRNode(
        node_type=IRNodeType.SHA256_ROUND, name=name,
        attributes={"round_index": round_index}, engine=ANEEngine.PE,
        fusion_category="PEFUSED_ELEMENTWISE", fusion_atom_order=4,
    )


def CompressionBlock(name: str, num_rounds: int = 64) -> TropicalIRNode:
    return TropicalIRNode(
        node_type=IRNodeType.COMPRESSION_BLOCK, name=name,
        attributes={"num_rounds": num_rounds}, engine=ANEEngine.PE,
        fusion_category="PEFUSED_ELEMENTWISE", fusion_atom_order=4,
    )


def StateRead(name: str, state_name: str, shape: tuple) -> TropicalIRNode:
    """
    Read from persistent model state (coremltools 9.0).

    Maps to mb.read_state(input=state_var).
    State tensors persist within a function invocation, enabling
    zero-CPU-overhead transfer of intermediate hash values between
    the two compression passes within a single sha256d call.
    """
    return TropicalIRNode(
        node_type=IRNodeType.STATE_READ, name=name,
        attributes={"state_name": state_name, "shape": shape},
        engine=ANEEngine.PE, fusion_category="PEFUSED_ELEMENTWISE",
        fusion_atom_order=0,
    )


def StateWrite(name: str, state_name: str, value_name: str) -> TropicalIRNode:
    """
    Write to persistent model state (coremltools 9.0).

    Maps to mb.coreml_update_state(state=state_var, value=value).
    The updated state is immediately readable by subsequent operations
    within the same function invocation.
    """
    return TropicalIRNode(
        node_type=IRNodeType.STATE_WRITE, name=name,
        inputs=[value_name],
        attributes={"state_name": state_name},
        engine=ANEEngine.PE, fusion_category="PEFUSED_ELEMENTWISE",
        fusion_atom_order=8,
    )