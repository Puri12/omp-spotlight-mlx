"""Sunbeam gates. On M5 Pro, share an input tile between the two affine projections.

The 32+32 output layout follows the idea in ippon's qgemm; the standalone
Metal 4 path below keeps separate weights and MLX's two BF16 roundings.
https://github.com/sqwishai/ippon/blob/2d6e588d3ec4677a62c30a3bff6d24ccea5debf5/src/ippon/kernels/qgemm.py
"""

from functools import cache

import mlx.core as mx
import mlx.nn as nn


@cache
def _metal_gate():
    # BF16 has only 65,536 bit patterns. Use the trained activation itself to
    # tabulate every result once (128 KiB), not an interpolation or new fit.
    table = nn.gelu_approx(mx.arange(1 << 16, dtype=mx.uint16).view(mx.bfloat16))
    mx.eval(table)
    kernel = mx.fast.metal_kernel(
        name="sunbeam_gelu_mul",
        input_names=["gate", "values", "table"],
        output_names=["out"],
        source="""
            uint i = thread_position_in_grid.x * 4;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                ushort index = as_type<ushort>(gate[i + j]);
                out[i + j] = table[index] * values[i + j];
            }
        """,
    )
    return kernel, table


def gated(gate: mx.array, values: mx.array) -> mx.array:
    if (gate.dtype != mx.bfloat16 or values.dtype != mx.bfloat16 or gate.size % 4
            or mx.default_device() != mx.gpu or not mx.metal.is_available()):
        return nn.gelu_approx(gate) * values
    kernel, table = _metal_gate()
    return kernel(inputs=[gate, values, table], grid=(gate.size // 4, 1, 1),
                  threadgroup=(256, 1, 1), output_shapes=[gate.shape], output_dtypes=[gate.dtype])[0]


def _can_fuse(x: mx.array, gate: nn.Module) -> bool:
    """The 64-row schedule requires the original 1536-wide g32 matrix path, not GEMV."""
    return (x.shape[0] == 1 and x.shape[1] > 16 and x.shape[2] == 1536 and x.dtype == mx.bfloat16
            and isinstance(gate, nn.QuantizedLinear) and gate.bits == 4 and gate.group_size == 32
            and gate.mode == "affine" and gate.weight.shape[0] % 32 == 0 and mx.default_device() == mx.gpu
            and mx.metal.is_nax_available() and mx.device_info()["device_name"] == "Apple M5 Pro")


@cache
def _pack_factors():
    return mx.fast.metal_kernel(
        name="sunbeam_gate_factors",
        input_names=["sg", "bg", "su", "bu"], output_names=["packed"],
        source="""
            // One contiguous block of scale/bias pairs per 64-column step.
            uint i = thread_position_in_grid.x, tid = i % 128;
            uint channel = i / (24 * 128) * 32 + ((tid >> 1) & 31);
            uint step = (i / 128) % 24;
            uint index = channel * 48 + 2 * step + (tid & 1);
            packed[2*i] = tid < 64 ? sg[index] : su[index];
            packed[2*i+1] = tid < 64 ? bg[index] : bu[index];
        """,
    )


def tile_factors(x: mx.array, gate: nn.Module, up: nn.Module) -> mx.array | None:
    """Share the two projections' affine parameters across a long document's FFN tiles."""
    if not _can_fuse(x, gate) or gate.weight.shape[0] != 6144:
        return None
    n = 2 * gate.scales.size
    return _pack_factors()(
        inputs=[gate.scales, gate.biases, up.scales, up.biases],
        grid=(n, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(2 * n,)], output_dtypes=[mx.bfloat16],
    )[0]


def gate_up(x: mx.array, gate: nn.Module, up: nn.Module, factors: mx.array | None = None) -> mx.array:
    if not _can_fuse(x, gate):
        return gated(gate(x), up(x))
    width = gate.weight.shape[0]
    params = ([gate.weight, up.weight, factors] if factors is not None else
              [gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases])
    return _fused_gate(factors is not None)(
        inputs=[x, *params, _metal_gate()[1]],
        grid=(128 * (width // 32), (x.shape[1] + 63) // 64, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1, x.shape[1], width)], output_dtypes=[mx.bfloat16],
    )[0]


@cache
def _fused_gate(paired: bool):
    return mx.fast.metal_kernel(
        name="sunbeam_affine_glu_paired" if paired else "sunbeam_affine_glu_32",
        input_names=(["x", "wg", "wu", "affines", "lookup"] if paired else
                     ["x", "wg", "sg", "bg", "wu", "su", "bu", "lookup"]),
        output_names=["out"], header=_HEADER + f"\n#define PAIRED_FACTORS {int(paired)}\n", source=_SOURCE,
    )


_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Each lane unpacks one independent affine group of 32 scalars.
struct AffineRow {
    uint bits[4];
    float scale, bias;
    void store(threadgroup bfloat* dst) const thread {
        #pragma clang loop unroll(full)
        for (ushort w = 0; w < 4; ++w) {
            vec<bfloat, 8> values;
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 8; ++j) {
                uchar code = uchar(bits[w] >> (8 * (j/2)));
                values[j] = bfloat((j&1 ? scale*(1.f/16.f) : scale) * float(code & ((j&1) ? 240 : 15)) + bias);
            }
            *(threadgroup vec<bfloat, 8>*)(dst + 8 * w) = values;
        }
    }
};
"""

_SOURCE = """
    constexpr auto spec = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<spec, execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto g = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    auto u = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { g[i] = 0; u[i] = 0; }

    // Four SIMD groups share 32 gate rows followed by the matching 32 up rows.
    const uint tid = thread_index_in_threadgroup, lane = tid & 31;
    const uint col = threadgroup_position_in_grid.x * 32;
    const uint channel = col + ((tid >> 1) & 31);
    const uint word = channel * 48 + (tid & 1);
    const device uint* packed = (tid < 64 ? wg : wu) + 4 * word;
    #if PAIRED_FACTORS
    const device bfloat2* factors = (const device bfloat2*)affines + col * 96 + tid;
    #define FACTORS(step) float(factors[128*(step)].x), float(factors[128*(step)].y)
    #else
    const device bfloat* scales = (tid < 64 ? sg : su) + word;
    const device bfloat* biases = (tid < 64 ? bg : bu) + word;
    #define FACTORS(step) float(scales[2*(step)]), float(biases[2*(step)])
    #endif
    threadgroup bfloat tile[2][64 * 72];
    const uint write_at = (tid >> 1) * 72 + (tid & 1) * 32;
    AffineRow w = {{packed[0],packed[1],packed[2],packed[3]}, FACTORS(0)};
    w.store(tile[0] + write_at);

    // A lane owns 4 columns in each of two rows eight apart in a 16x16 fragment.
    const uint y = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint x4 = (((lane >> 2) & 2) + (lane & 1)) * 4;
    const uint row = 64 * threadgroup_position_in_grid.y + 16 * (tid >> 5) + y;
    const uint M = x_shape[1], N = wg_shape[0];
    const device bfloat* row0 = x + min(row, M - 1) * 1536 + x4;
    const device bfloat* row1 = x + min(row + 8, M - 1) * 1536 + x4;
    bfloat4 v[4][2];
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        v[j][0] = *(const device bfloat4*)(row0 + 16*j);
        v[j][1] = *(const device bfloat4*)(row1 + 16*j);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = 0; s < 24; ++s) {
        int next = s == 23 ? s : s + 1;
        AffineRow future = {{packed[8*next], packed[8*next+1], packed[8*next+2], packed[8*next+3]}, FACTORS(next)};
        if ((tid >> 5)*16 + threadgroup_position_in_grid.y*64 < M) {
            bfloat4 nv[4][2];
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                nv[j][0] = *(const device bfloat4*)(row0 + 64*next + 16*j);
                nv[j][1] = *(const device bfloat4*)(row1 + 64*next + 16*j);
            }
            const threadgroup bfloat* read_at = tile[s & 1] + y * 72 + x4;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                #pragma clang loop unroll(full)
                for (short h = 0; h < 2; ++h) {
                    #pragma clang loop unroll(full)
                    for (short t = 0; t < 4; ++t) a[h*4+t] = v[j][h][t];
                }
                #pragma clang loop unroll(full)
                for (short p = 0; p < 2; ++p) {
                    #pragma clang loop unroll(full)
                    for (short h = 0; h < 4; ++h) {
                        auto z = *(const threadgroup bfloat4*)(read_at + (32*p + 8*h)*72 + 16*j);
                        #pragma clang loop unroll(full)
                        for (short t = 0; t < 4; ++t) b[4*h+t] = z[t];
                    }
                    if (p == 0) op.run(a, b, g); else op.run(a, b, u);
                }
            }
            #pragma clang loop unroll(full)
            for (short t=0;t<4;t++) {v[t][0]=nv[t][0]; v[t][1]=nv[t][1];}
        }
        if (s < 23) future.store(tile[(s + 1) & 1] + write_at);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Restore both BF16 roundings before applying the original GELU lookup.
    #pragma clang loop unroll(full)
    for (short h = 0; h < 4; ++h) {
        uint r = row + (h & 1)*8;
        if (r >= M) continue;
        bfloat4 result;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            uint i = h*4+j;
            result[j] = lookup[as_type<ushort>(bfloat(g[i]))] * bfloat(u[i]);
        }
        *(device bfloat4*)(out + r*N + col + x4 + (h >> 1)*16) = result;
    }
"""
