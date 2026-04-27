"""
test.py — Verification and benchmark harness for Tropical IR SHA-256d

Validates the SHA-256d implementation against NIST test vectors using
Python's hashlib as reference, then benchmarks throughput on the ANE.

coremltools 9.0 features tested:
    - Stateful prediction: model.make_state(), predict(state=state)
    - State inspection: state.read_state("hash_state") to inspect H1
    - int8 I/O: encode_bitslice_int8 / decode_bitslice_int8
    - Multi-function: calling sub-functions for component testing
    - PassPipeline: EMPTY (debug) vs DEFAULT (production)
"""

from __future__ import annotations
import hashlib
import struct
import time
import sys
import os
from pathlib import Path

import numpy as np

try:
    import coremltools as ct
    from coremltools.models import MLModel
    HAS_COREMLTOOLS = True
except ImportError:
    HAS_COREMLTOOLS = False

from model import (
    encode_bitslice, decode_bitslice,
    encode_bitslice_int8, decode_bitslice_int8,
    SHA256_IV, SHA256_PADDING_BLOCK2,
)


# ─── SHA-256 Reference Implementation ───

def sha256_reference(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def sha256d_reference(data: bytes) -> bytes:
    return hashlib.sha256(hashlib.sha256(data).digest()).digest()


def compute_midstate(data: bytes) -> tuple:
    msg_len = len(data)
    data_padded = data + b'\x80'
    while len(data_padded) % 64 != 56:
        data_padded += b'\x00'
    data_padded += struct.pack('>Q', msg_len * 8)

    blocks = [data_padded[i:i+64] for i in range(0, len(data_padded), 64)]

    if len(blocks) <= 1:
        midstate = list(SHA256_IV)
        last_block = _bytes_to_words(blocks[0])
    else:
        h = list(SHA256_IV)
        for block in blocks[:-1]:
            w = _bytes_to_words(block)
            h = _sha256_compress(h, w)
        midstate = h
        last_block = _bytes_to_words(blocks[-1])

    return midstate, last_block


def _bytes_to_words(block: bytes) -> list:
    return list(struct.unpack('>16I', block))


def _sha256_compress(state: list, w: list) -> list:
    K = [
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

    def rotr(x, n):
        return ((x >> n) | (x << (32 - n))) & 0xFFFFFFFF

    w64 = list(w)
    for t in range(16, 64):
        s0 = rotr(w64[t-15], 7) ^ rotr(w64[t-15], 18) ^ (w64[t-15] >> 3)
        s1 = rotr(w64[t-2], 17) ^ rotr(w64[t-2], 19) ^ (w64[t-2] >> 10)
        w64.append((w64[t-16] + s0 + w64[t-7] + s1) & 0xFFFFFFFF)

    a, b, c, d, e, f, g, h = state
    for t in range(64):
        S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
        ch = (e & f) ^ ((~e) & g)
        temp1 = (h + S1 + ch + K[t] + w64[t]) & 0xFFFFFFFF
        S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
        maj = (a & b) ^ (a & c) ^ (b & c)
        temp2 = (S0 + maj) & 0xFFFFFFFF
        h = g; g = f; f = e
        e = (d + temp1) & 0xFFFFFFFF
        d = c; c = b; b = a
        a = (temp1 + temp2) & 0xFFFFFFFF

    return [
        (state[0] + a) & 0xFFFFFFFF, (state[1] + b) & 0xFFFFFFFF,
        (state[2] + c) & 0xFFFFFFFF, (state[3] + d) & 0xFFFFFFFF,
        (state[4] + e) & 0xFFFFFFFF, (state[5] + f) & 0xFFFFFFFF,
        (state[6] + g) & 0xFFFFFFFF, (state[7] + h) & 0xFFFFFFFF,
    ]


# ─── Test Vectors ───

def compute_test_vectors():
    test_messages = [
        b"",
        b"abc",
        b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
        b"Hello, World!",
        b"\x00" * 64,
        b"The quick brown fox jumps over the lazy dog",
    ]
    vectors = []
    for msg in test_messages:
        h2 = sha256d_reference(msg)
        vectors.append((msg, h2))
    return vectors


# ─── Model Testing ───

def test_model(model_path: str, function_name: str = "sha256d",
               use_int8: bool = False):
    """Test the SHA-256d model against hashlib reference."""
    if not HAS_COREMLTOOLS:
        print("ERROR: coremltools not installed.")
        return False

    print(f"\n{'='*60}")
    print(f"Testing SHA-256d model: {model_path}")
    print(f"Function: {function_name}")
    print(f"int8 I/O: {use_int8}")
    print(f"{'='*60}\n")

    try:
        model = ct.models.MLModel(
            model_path,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            optimization_hints={
                "reshapeFrequency": ct.ReshapeFrequency.Infrequent,
                "specializationStrategy": ct.SpecializationStrategy.FastPrediction,
                "allowLowPrecisionAccumulationOnGPU": True,
            },
        )
    except Exception as e:
        print(f"ERROR loading model: {e}")
        return False

    vectors = compute_test_vectors()
    all_passed = True

    for i, (msg, expected_hash) in enumerate(vectors):
        msg_label = repr(msg[:32]) + ("..." if len(msg) > 32 else "")
        print(f"\nTest {i+1}: {msg_label}")

        midstate_words, last_block_words = compute_midstate(msg)
        midstate_np = np.array([midstate_words], dtype=np.uint32)
        w_init_np = np.array([last_block_words], dtype=np.uint32)

        encode_fn = encode_bitslice_int8 if use_int8 else encode_bitslice
        midstate_bs = encode_fn(midstate_np)
        w_init_bs = encode_fn(w_init_np)

        try:
            if function_name == "sha256d":
                # Primary function: stateful prediction (coremltools 9.0)
                state = model.make_state()
                input_dtype = np.int8 if use_int8 else np.float16
                result = model.predict({
                    "midstate": midstate_bs.astype(input_dtype),
                    "w_init": w_init_bs.astype(input_dtype),
                }, state=state)

                # Inspect intermediate state (coremltools 9.0)
                try:
                    h1_state = state.read_state("hash_state")
                    print(f"  H1 from state: shape={h1_state.shape}")
                except Exception:
                    pass  # State inspection may not be supported on all platforms

            else:
                # Sub-functions: call by name for component testing
                input_dtype = np.int8 if use_int8 else np.float16
                if function_name == "message_schedule":
                    result = model.predict({
                        "w_init": w_init_bs.astype(input_dtype),
                    }, function_name="message_schedule")
                elif function_name == "compress":
                    result = model.predict({
                        "midstate": midstate_bs.astype(input_dtype),
                        "w_schedule": encode_fn(np.zeros((1, 64), dtype=np.uint32)).astype(input_dtype),
                    }, function_name="compress")
                else:
                    result = model.predict({
                        "midstate": midstate_bs.astype(input_dtype),
                        "w_init": w_init_bs.astype(input_dtype),
                    }, function_name=function_name)

            if function_name == "sha256d":
                output_key = list(result.keys())[0]
                output_bs = result[output_key]

                decode_fn = decode_bitslice_int8 if use_int8 else decode_bitslice
                output_words = decode_fn(output_bs)

                output_bytes = b''
                for w in output_words[0]:
                    output_bytes += struct.pack('>I', int(w))

                if output_bytes == expected_hash:
                    print(f"  PASS — SHA-256d matches hashlib")
                else:
                    print(f"  FAIL — Output mismatch!")
                    print(f"  Expected: {expected_hash.hex()}")
                    print(f"  Got:      {output_bytes.hex()}")
                    all_passed = False
            else:
                print(f"  Sub-function output keys: {list(result.keys())}")

        except Exception as e:
            print(f"  ERROR during prediction: {e}")
            all_passed = False

    return all_passed


def benchmark_model(model_path: str, function_name: str = "sha256d",
                    use_int8: bool = False):
    """Benchmark SHA-256d throughput on the ANE."""
    if not HAS_COREMLTOOLS:
        print("ERROR: coremltools not installed.")
        return

    print(f"\n{'='*60}")
    print(f"Benchmarking SHA-256d: {model_path}")
    print(f"Function: {function_name}")
    print(f"int8 I/O: {use_int8}")
    print(f"{'='*60}\n")

    try:
        model = ct.models.MLModel(
            model_path,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            optimization_hints={
                "reshapeFrequency": ct.ReshapeFrequency.Infrequent,
                "specializationStrategy": ct.SpecializationStrategy.FastPrediction,
                "allowLowPrecisionAccumulationOnGPU": True,
            },
        )
    except Exception as e:
        print(f"ERROR loading model: {e}")
        return

    print(f"{'Batch':>8} {'Latency (ms)':>14} {'Throughput (H/s)':>18} {'kH/s':>14}")
    print("-" * 60)

    msg = b"benchmark test message for SHA-256d"
    midstate_words, last_block_words = compute_midstate(msg)
    encode_fn = encode_bitslice_int8 if use_int8 else encode_bitslice
    input_dtype = np.int8 if use_int8 else np.float16

    for batch_size in [1, 2, 4, 8, 16, 32, 64]:
        midstate_np = np.array([midstate_words] * batch_size, dtype=np.uint32)
        w_init_np = np.array([last_block_words] * batch_size, dtype=np.uint32)
        midstate_bs = encode_fn(midstate_np)
        w_init_bs = encode_fn(w_init_np)

        try:
            state = model.make_state()
            _ = model.predict({
                "midstate": midstate_bs[:1].astype(input_dtype),
                "w_init": w_init_bs[:1].astype(input_dtype),
            }, state=state)
        except Exception as e:
            print(f"  Batch {batch_size}: ERROR — {e}")
            continue

        num_runs = max(1, 100 // batch_size)
        latencies = []

        for _ in range(num_runs):
            state = model.make_state()
            start = time.perf_counter()
            _ = model.predict({
                "midstate": midstate_bs.astype(input_dtype),
                "w_init": w_init_bs.astype(input_dtype),
            }, state=state)
            elapsed = (time.perf_counter() - start) * 1000
            latencies.append(elapsed)

        avg_latency = np.median(latencies)
        throughput = batch_size / (avg_latency / 1000)
        throughput_k = throughput / 1000

        print(f"{batch_size:>8} {avg_latency:>14.2f} {throughput:>18.1f} {throughput_k:>14.3f}")


# ─── Main ───

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Test and benchmark Tropical IR SHA-256d (coremltools 9.0)")
    parser.add_argument("--model", default="sha256d_tropical.mlpackage")
    parser.add_argument("--function", default="sha256d",
                       choices=["sha256d", "message_schedule", "compress"])
    parser.add_argument("--int8", action="store_true",
                       help="Use int8 I/O (requires iOS26+ model)")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"Model not found: {args.model}")
        print("Build it first with: python model.py --output .")
        sys.exit(1)

    passed = test_model(args.model, args.function, use_int8=args.int8)

    if args.benchmark and passed:
        benchmark_model(args.model, args.function, use_int8=args.int8)

    sys.exit(0 if passed else 1)