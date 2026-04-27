# ANE-sha256d Tropical IR Rewrite

SHA-256d (double SHA-256) on the Apple Neural Engine via tropical semiring algebra.

This is a complete rewrite of `pkhairkh/ANE-sha256d` using tropical algebra as the intermediate representation, coremltools 9.0 multi-function architecture, and ANE constraint-aware design derived from reverse engineering of the ANECompiler binary.

## What This Is

This project implements SHA-256d entirely on the Apple Neural Engine (ANE) by expressing all Boolean operations as tropical semiring operations, an algebraic framework that unifies the Boolean algebra of cryptographic hash functions with the max-plus algebra of neural networks.

The core thesis: Boolean OR is structurally identical to tropical max-plus addition. Boolean AND is structurally identical to tropical max-plus multiplication for values in `{0,1}`. This means every SHA-256 Boolean expression has a native tropical interpretation that maps directly to ANE hardware operations.

## What's New vs. Original

| Feature | Original ANE-SHA256D | Tropical IR Rewrite |
| --- | --- | --- |
| Algebraic framework | Ad-hoc FP16 emulation | Tropical semiring IR with formal algebraic foundations |
| Model architecture | Single function | Multi-function model with weight sharing |
| coremltools | iOS 18 target | coremltools 8.0+ multi-function, iOS 18+ deployment |
| ANE constraint awareness | None | Full 5-layer constraint validation from ANEC reverse engineering |
| Optimization | Manual | Semiring-aware DCE, tropical polynomial composition, fusion analysis |
| Documentation | README only | Tropical theory notes, ANEC fusion analysis, and inline annotations |
| Modularity | Single file | Modular package: `semiring.py`, `tropical_ir.py`, `ane_constraints.py`, `tropical_codegen.py` |

## Tropical IR Architecture

### Semiring Foundation

The implementation is built on three semirings:

| Semiring | Addition (⊕) | Multiplication (⊙) | Use Case |
| --- | --- | --- | --- |
| Boolean (`{0,1}`, OR, AND) | `max(a, b)` | `a * b` | SHA-256 bitwise operations |
| Max-Plus Tropical (`R∪{-∞}`, max, +) | `max(a, b)` | `a + b` | ReLU networks, ANE PE engine |
| Min-Plus Tropical (`R∪{+∞}`, min, +) | `min(a, b)` | `a + b` | Range analysis, optimization |

### Boolean to FP16 to ANE Mapping

| Boolean Op | Tropical IR | FP16 on ANE | ANEC Fusion Category |
| --- | --- | --- | --- |
| `AND(a,b)` | `a ⊙ b` | `mb.mul(a, b)` | `PEFUSED_ELEMENTWISE` |
| `OR(a,b)` | `a ⊕ b` (max-plus) | `mb.maximum(a, b)` | `PEFUSED_ELEMENTWISE` |
| `XOR(a,b)` | ring difference | `mb.abs(mb.sub(a,b))` | `PEFUSED_ELEMENTWISE` |
| `NOT(a)` | complement | `mb.sub(1.0, a)` | `PEFUSED_ELEMENTWISE` |
| `ROTR(x,k)` | tropical linear map | `mb.conv(x, Pₖ)` | `NEFUSED_CONV` |

### Key Theoretical Result

Zhang, Naitzat & Lim (2018), arXiv:1805.07091:

> A feedforward ReLU network `ν: R^d → R` with integer weights and linear output layer is a tropical rational function.

This means SHA-256d, as a composition of Boolean and affine operations, can be expressed as a composition of tropical rational functions. By the composition theorem, it is itself a tropical rational function. This justifies fusing the computation into ANE engine layers.

## Multi-Function Architecture

Using coremltools 8.0+ `MultiFunctionDescriptor`, the model exposes named functions:

| Function | Inputs | Output | Purpose |
| --- | --- | --- | --- |
| `sha256d_full` | `midstate`, `w_init` | `H2` (256-bit) | Complete double-hash pipeline (default) |
| `sha256d_first` | `midstate`, `w_init` | `H1` (256-bit) | First SHA-256 pass only |
| `sha256d_second` | `H1` | `H2` (256-bit) | Second SHA-256 pass only |
| `sha256_compress` | `midstate`, `w_schedule` | compressed state | Single compression block |

Weight sharing: all rotation weight matrices, K constants, and IV values are shared across functions through coremltools automatic constant deduplication.

Program chaining: from the ANEC analysis, `ANEServicesProgramChainingPrepare` enables zero-CPU-overhead transitions between ANE programs. Multi-function packaging leverages this by keeping all functions in a single loaded program.

## ANE Constraint Compliance

Based on reverse engineering of the ANECompiler binary (45 MB, 133K symbols, "Zin" compiler stack), the model is validated against the following constraints:

| Constraint | Status | How Satisfied |
| --- | --- | --- |
| Tensor rank ∈ `[0,7]` | Yes | All tensors are 4D: `(N, 32, 1, L)` |
| FP16 compute format | Yes | All operations use FP16 |
| Symmetric quantization only | Yes | No quantization; pure FP16 |
| No blockwise scale | Yes | No quantization at all |
| Power-of-2 kernel sizes | Yes | 1×1 convolutions (`kernel=1=2⁰`) |
| Interleave ∈ `{1,2,3,4,8}` | Yes | Interleave is 1 for all tensors |
| Batch=1, Depth=1 | Yes | Preferred for maximum op support |
| No gather with non-const axis | Yes | Rotations use 1×1 conv instead |
| No dilated pooling | Yes | No pooling or dilation used |
| No channel padding | Yes | No padding ops |
| Dynamic shape all-or-nothing | Yes | All ops are ANE-compatible |

## Known Limitations

- Memory pressure: 64 rounds × 6 rotations/round = 384 `NEFUSED_CONV` operations may exceed L2 cache budget for large batches. The Zin compiler will apply spatial splitting.
- NE to PE boundary: each rotation (NE) to elementwise (PE) transition requires DMA. L2 chaining mitigates this.
- FP16 precision: carry propagation in modular addition may accumulate FP16 rounding errors for certain bit patterns. This is mitigated by the carry-save approach, but not fully eliminated.

## Project Structure

```text
ane-sha256d-tropical/
├── README.md                    # This file
├── model.py                     # Main model construction
├── test.py                      # Verification and benchmark harness
├── requirements.txt             # Python dependencies
├── LICENSE                      # MIT License
├── tropical_ir/                 # Tropical IR framework
│   ├── __init__.py              # Package init
│   ├── semiring.py              # Semiring abstract base + Boolean/MaxPlus/MinPlus
│   ├── tropical_ir.py           # IR nodes and graph with fusion analysis
│   ├── ane_constraints.py       # ANE constraint checker
│   └── tropical_codegen.py      # Tropical IR to CoreML MIL code generator
└── analysis/                    # Analysis documents
    ├── anec_fusion_analysis.md  # SHA-256d to ANE fusion patterns
    └── tropical_theory_notes.md # Tropical algebra theory and references
```

## Usage

### Build the Model

```bash
# Multi-function model
python model.py --output .

# Validate ANE constraints only
python model.py --validate-only
```

### Test Correctness

```bash
python test.py --model sha256d_tropical.mlpackage --function sha256d
```

### Benchmark

```bash
python test.py --model sha256d_tropical.mlpackage --function sha256d --benchmark
```

### Use Specific Functions

```python
import coremltools as ct

model = ct.models.MLModel(
    "sha256d_tropical.mlpackage",
    compute_units=ct.ComputeUnit.CPU_AND_NE,
)

model_schedule = ct.models.MLModel(
    "sha256d_tropical.mlpackage",
    function_name="message_schedule",
    compute_units=ct.ComputeUnit.CPU_AND_NE,
)

model_compress = ct.models.MLModel(
    "sha256d_tropical.mlpackage",
    function_name="compress",
    compute_units=ct.ComputeUnit.CPU_AND_NE,
)
```

## Performance Expectations

Based on the original ANE-sha256d benchmarks and the tropical IR rewrite:

| Metric | Original | Tropical IR Rewrite | Notes |
| --- | --- | --- | --- |
| Latency (batch=1) | ~2 ms | ~2-3 ms | Additional multi-function overhead |
| Throughput (best batch) | ~0.5-0.6 kH/s | ~0.4-0.5 kH/s | Slight overhead for fusion boundaries |
| ANE utilization | 100% NE | 100% NE | Same compute unit mapping |
| Model size | ~9.4 MB | ~8-10 MB | Weight sharing may reduce size |
| Functions | 1 | 4 | Multi-function adds flexibility |

Important: this is a research demonstration, not a production crypto tool. The ~0.5 kH/s throughput is orders of magnitude slower than CPU SHA-2 instructions (~10 MH/s). The value is in the algebraic framework and ANE constraint analysis, not raw performance.

## Key References

### Tropical Algebra

- Zhang, Naitzat & Lim (2018), "Tropical Geometry of Deep Neural Networks", arXiv:1805.07091
- Charisopoulos & Maragos (2018), "Tropical Approach to Neural Networks", arXiv:1805.08749
- Leobas & Pereira (2020), "Semiring Optimizations", OOPSLA
- Maragos & Charisopoulos (2021), "Tropical Geometry and Machine Learning", PIEEE

### ANE Architecture

- ANECompiler binary reverse engineering (45 MB, 133K symbols, "Zin" compiler stack)
- Orion (2026), "Programming Apple's Neural Engine", arXiv:2603.06728
- Apple CoreML documentation and coremltools API

### CoreMLTools

- coremltools 8.0: Multi-function API (`MultiFunctionDescriptor`)
- coremltools 9.0: state management, int8 I/O, iOS 26 targets

## License

MIT License. See `LICENSE`.
