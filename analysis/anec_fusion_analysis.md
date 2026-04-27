ANEC Fusion Analysis for SHA-256d Tropical IR

How SHA-256d Maps to ANE Engine Layers

Based on the ANEC reverse engineering analysis, here is the detailed mapping of SHA-256d operations to ANE engine layers and fusion patterns.

1. Operation → Engine Assignment

SHA-256D OPERATION
 TROPICAL IR OPERATION
 ANE ENGINE
 FUSION CATEGORY
 ATOM TYPE
 ROTR(x, k)	1×1 conv with permutation matrix	NE	NEFUSED_CONV	NEConvAtom
SHR(x, k)	1×1 conv with shift matrix	NE	NEFUSED_CONV	NEConvAtom
AND(a, b)	FP16 mul (semiring ⊙)	PE	PEFUSED_ELEMENTWISE	ScaledEWAtom
OR(a, b)	FP16 max (tropical ⊕)	PE	PEFUSED_ELEMENTWISE	ScaledEWAtom
XOR(a, b)	FP16 abs(sub) (ring diff)	PE	PEFUSED_ELEMENTWISE	ScaledEWAtom + AbsOrZeroCompareAtom
NOT(a)	FP16 sub(1, a)	PE	PEFUSED_ELEMENTWISE	ScaledEWAtom
MAJ(a,b,c)	max(ab, max(ac, b*c))	PE	PEFUSED_ELEMENTWISE	ScaledEWAtom chain
CH(e,f,g)	XOR(g, AND(e, XOR(f,g)))	PE	PEFUSED_ELEMENTWISE	3-op PE chain
CSA(a,b,c)	XOR3 + MAJ	PE	PEFUSED_ELEMENTWISE	ScaledEWAtom chain
Kogge-Stone level	SHL + AND + OR chain	NE+PE	Mixed	NE→PE boundary
Modular add	CSA + CPA chain	PE	PEFUSED_ELEMENTWISE	ScaledEWAtom chain
 
2. Fusion Boundaries in SHA-256d

The critical fusion boundary in SHA-256d is the NE→PE transition:

text

[NE Engine]           [PE Engine]
ROTR(x,2) ─┐
ROTR(x,13)─┤→ concat → XOR → ...
ROTR(x,22)─┘    ↑        ↑
           NEFUSED_CONV  PEFUSED_ELEMENTWISE
           boundary      boundary
 Why this is a boundary:

 From ANEC: "Only NE and PE engine layers are supported for DMA perf"
 The three ROTR operations can potentially fuse into a single NEFUSED_CONV with expanded output channels (32×3 = 96 channels)
 The NE→PE transition requires DMA transfer between engines
 However, L2 chaining can avoid DRAM round-trips: "Chaining is incorrectly enabled for TD pair with L2 alias" must be avoided
 Optimization opportunity:

 Batch all rotations for a single round into one NEFUSED_CONV with 6 output groups (3 for Σ0, 3 for Σ1)
 This reduces NE→PE DMA transfers from 6 per round to 1 per round
 ANEC supports this via ConcatHandler::NEIncomingHandler()
 3. Memory Pressure Analysis

Per-round L2 budget estimate:

COMPONENT
 SIZE (BYTES)
 COUNT PER ROUND
 TOTAL
 Input word (32×FP16)	64	8 working vars	512
Rotation weights (32×32×FP16)	2,048	6 rotations	12,288
K constant (32×FP16)	64	1	64
W[t] schedule word	64	1	64
Intermediate results	64	~20	1,280
Total per round			~14,208
 
For 64 rounds: ~908 KB — likely within M2 ANE L2 budget (~2 MB estimated).

However, the message schedule expansion (48 iterations) creates additional pressure:

 48×6 = 288 rotation operations
 Each with 2 KB weight matrix
 Weight reuse via NEKeepKernel/NEUsePrevKernel (available on v7+)
 4. Optimal Fusion Strategy

text

Per SHA-256 round:
┌─────────────────────────────────────────┐
│ NEFUSED_CONV (batched rotations)        │
│   Input: [a, e] (2 words = 64 ch)       │
│   Weights: Σ0 perms + Σ1 perms          │
│   Output: [Σ0_parts, Σ1_parts] 384 ch   │
│   Atom: NEConvAtom (1×1 conv, FP16)     │
└──────────────┬──────────────────────────┘
               │ DMA (L2 chained)
┌──────────────▼──────────────────────────┐
│ PEFUSED_ELEMENTWISE (round compute)     │
│   InputDeQuant: (none — already FP16)   │
│   InputTranspose: (from NE format)      │
│   ScaledEW: XOR(Σ0_parts) → Σ0         │
│   ScaledEW: XOR(Σ1_parts) → Σ1         │
│   ScaledEW: CH(e,f,g)                  │
│   ScaledEW: MAJ(a,b,c)                 │
│   Reduction: (none)                     │
│   OutputGOC: add5, add2                 │
│   PostScale: (none)                     │
└─────────────────────────────────────────┘
 5. ActiveNE Considerations

For 1×1 convolutions with 32 input channels and 32 output channels:

 OCG size = log2(32) = 5
 ActiveNE = 1 (sufficient for 32 channels)
 (1 << (1 + 0 + 0)) = 2 ≤ num_nes ✓ (M2 has multiple NEs)
 (1 << (1 + 5)) = 64 ≥ 32 (cout fits) ✓
 active_ne_times_ocg % logical_intlv == 0 (2 × 32 = 64, divisible by typical interleave) ✓
 6. Multi-Function Weight Sharing

In the multi-function model, shared weights include:

 All 32 rotation/shift weight matrices (ROTR/SHL/SHR for k=1..31)
 SHA-256 K constants (64 × 32-bit)
 SHA-256 IV (8 × 32-bit)
 Padding constants
 From ANEC: "ZinIrKernel::FuseScaleBiasWithBottom()" can fuse constants into conv kernels. The multi-function model enables:

 Weight deduplication via save_multifunction (automatic in coremltools 8.0+)
 NEKeepKernel for reusing rotation weights across function calls
 Program chaining for zero-overhead function transitions
 7. Dynamic Shape Considerations

For batch sizes 1-1024:

 RangeDim is used for the batch dimension
 All ops support dynamic batch (conv, elementwise, concat)
 "Dynamic Shapes: One or more network operations are not ANE-resident — Marking all operations as non ANE-resident" — This is the "all-or-nothing" rule
 Our model uses only ANE-compatible ops, so dynamic batch should be safe
 However: "Dynamic shape does not support conv with input or output stride larger than 2" — our 1×1 convs have stride=1, so OK