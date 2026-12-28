"""Per-token FP32 statistics for Sunbeam's line readout."""

from functools import cache

import mlx.core as mx


@cache
def _causal_softmax():
    """Combine visibility and precise normalization with MLX 0.33's four-value reduction order."""
    return mx.fast.metal_kernel(
        name="sunbeam_visible_softmax",
        input_names=["logits"],
        output_names=["out"],
        source="""
            uint row = threadgroup_position_in_grid.y;
            uint width = logits_shape[3], rows = logits_shape[2], start = row * width;
            uint limit = width - rows + row % rows + 1;
            uint base = thread_position_in_threadgroup.x * 4;
            uint lane = thread_index_in_simdgroup, group = simdgroup_index_in_threadgroup;
            uint groups = threads_per_threadgroup.x / 32;
            threadgroup float peaks[32], sums[32];
            float peak = -3.402823466e+38f, sum = 0, values[4];
            // All lanes run both reductions, even when their columns are masked.
            uint stop = wide ? ((width + 4095) / 4096) * 4096 : 4096;
            for (uint col = base; col < stop; col += 4096) {
                float last = peak;
                for (uint j = 0; j < 4; ++j) {
                    float x = col + j < limit ? float(logits[start + col + j]) : -INFINITY;
                    peak = max(peak, x);
                    values[j] = x;
                }
                if (wide) {
                    sum *= fast::exp(last - peak);
                    for (uint j = 0; j < 4; ++j) sum += fast::exp(values[j] - peak);
                }
            }
            float local = simd_max(peak);
            if (wide) sum = simd_sum(sum * fast::exp(peak - local));
            if (lane == 0) peaks[group] = local;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            peak = simd_max(lane < groups ? peaks[lane] : -INFINITY);
            if (wide) {
                sum *= fast::exp(local - peak);
            } else {
                for (uint j = 0; j < 4; ++j) {
                    values[j] = fast::exp(values[j] - peak);
                    sum += values[j];
                }
                sum = simd_sum(sum);
            }
            if (lane == 0) sums[group] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = 1.0f / simd_sum(lane < groups ? sums[lane] : 0.0f);
            for (uint col = base; col < width; col += 4096) {
                for (uint j = 0; j < 4 && col + j < width; ++j) {
                    uint i = col + j;
                    float e = wide ? (i < limit ? fast::exp(float(logits[start + i]) - peak) : 0.0f) : values[j];
                    out[start + i] = bfloat(e * inv);
                }
            }
        """,
    )


def causal_softmax(logits: mx.array) -> mx.array:
    batch, heads, rows, width = logits.shape
    threads = min(1024, 32 * ((width + 127) // 128))
    return _causal_softmax()(
        inputs=[logits], template=[("wide", width > 4096)],
        grid=(threads, batch * heads * rows, 1), threadgroup=(threads, 1, 1),
        output_shapes=[logits.shape], output_dtypes=[logits.dtype],
    )[0]


@cache
def _direct_dot():
    """Load BF16 fragments directly and accumulate the 512-wide dot in FP32."""
    return mx.fast.metal_kernel(
        name="sunbeam_direct_dot",
        input_names=["query", "keys"],
        output_names=["out"],
        source="""
            uint row = threadgroup_position_in_grid.y * 8;
            uint col = threadgroup_position_in_grid.x * 32, cols = keys_shape[0];
            simdgroup_matrix<float, 8, 8> result[4];
            for (uint t = 0; t < 4; ++t)
                result[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint i = 0; i < 512; i += 8) {
                simdgroup_matrix<bfloat, 8, 8> left;
                simdgroup_load(left, query + row * 512 + i, 512);
                for (uint t = 0; t < 4; ++t) {
                    simdgroup_matrix<bfloat, 8, 8> right;
                    uint start = min(col + t * 8, cols - 8);
                    simdgroup_load(right, keys + start * 512 + i, 512, ulong2(0), true);
                    simdgroup_multiply_accumulate(result[t], left, right, result[t]);
                }
            }
            if (col + 32 <= cols) {
                for (uint t = 0; t < 4; ++t)
                    simdgroup_store(result[t], out + row * cols + col + t * 8, cols);
            } else {
                // Clamp each fragment to the last eight keys and skip overlapping stores.
                uint lane = thread_index_in_simdgroup;
                uint y = row + (lane / 16) * 4 + (lane / 2) % 4;
                uint x = (lane / 8 % 2) * 4 + (lane % 2) * 2;
                for (uint t = 0; t < 4; ++t) {
                    uint start = col + 8 * t;
                    for (uint j = 0; j < 2; ++j) {
                        uint offset = min(start, cols - 8) + x + j;
                        if (offset >= start) out[y * cols + offset] = result[t].thread_elements()[j];
                    }
                }
            }
        """,
    )


def project_logits(queries: mx.array, keys: mx.array) -> mx.array:
    heads, length, width = queries.shape
    n = keys.shape[0]
    # Eight heads give whole SIMD tiles. A single query uses MLX's vector reduction.
    if (width == 512 and heads == 8 and 1 < length <= 64 and n >= 8
            and queries.dtype == keys.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu and mx.metal.is_nax_available()):
        return _direct_dot()(
            inputs=[queries, keys], grid=((n + 31) // 32 * 32, length, 1), threadgroup=(32, 1, 1),
            output_shapes=[(heads, length, n)], output_dtypes=[mx.float32],
        )[0]
    # Pad only the output dimension so MLX won't split a narrow FP32 dot across threadgroups.
    rows = keys.astype(mx.float32)
    if n <= width and mx.default_device() == mx.gpu:
        rows = mx.pad(rows, [(0, width + 1 - n), (0, 0)])
    return (queries.astype(mx.float32) @ rows.T)[..., :n]


@cache
def _short_stats():
    """Fuse both maxima with MLX's eight-way short column sum."""
    return mx.fast.metal_kernel(
        name="sunbeam_short_stats",
        input_names=["logits", "lse", "mean", "scale"],
        output_names=["out"],
        source="""
            uint col = thread_position_in_grid.x, head = thread_position_in_grid.y;
            uint rows = logits_shape[1], width = logits_shape[2];
            float high = -INFINITY, centered = -INFINITY, sums[8] = {};
            for (uint j = 0; j < rows; j++) {
                uint row = head * rows + j;
                float x = logits[row * width + col];
                high = max(high, x - lse[row]);
                centered = max(centered, x - mean[row]);
                sums[j % 8] += x;
            }
            float total = sums[0];
            for (uint j = 1; j < 8; j++) total += sums[j];
            uint block = logits_shape[0] * width, index = head * width + col;
            out[index] = high;
            out[index + block] = centered;
            out[index + 2 * block] = total * scale;
        """,
    )


@cache
def _simd_stats():
    """Reduce each column in one SIMD group, preserving the full-head sum order."""
    return mx.fast.metal_kernel(
        name="sunbeam_simd_stats",
        input_names=["logits", "lse", "mean", "raw"],
        output_names=["out"],
        source="""
            uint lane = thread_position_in_grid.x;
            uint col = thread_position_in_grid.y, head = thread_position_in_grid.z;
            uint rows = logits_shape[1], width = logits_shape[2];
            float high = -INFINITY, centered = -INFINITY, accum = 0;
            for (uint j = lane; j < rows; j += 32) {
                uint row = head * rows + j;
                float x = logits[row * width + col];
                high = max(high, x - lse[row]);
                centered = max(centered, x - mean[row]);
                if (sum_rows) accum += x;
            }
            float total = sum_rows ? simd_sum(accum) : 0;
            high = simd_max(high);
            centered = simd_max(centered);
            if (lane == 0) {
                uint block = logits_shape[0] * width, index = head * width + col;
                out[index] = high;
                out[index + block] = centered;
                out[index + 2 * block] = sum_rows ? total * raw[0] : raw[index];
            }
        """,
    )


def token_stats(logits: mx.array, lse: mx.array, mean: mx.array, groups: int, block: int) -> mx.array:
    """Return log-probability maxima, centered maxima, and raw means, in head order."""
    heads, rows, width = logits.shape
    # Preserve MLX reductions for strided, padded projections.
    if width <= 512 or mx.default_device() != mx.gpu or not mx.metal.is_available():
        return mx.concatenate([(logits - lse).max(axis=1), (logits - mean).max(axis=1), logits.mean(axis=1)])
    if rows < 32:
        return _short_stats()(
            inputs=[logits, lse, mean, 1 / rows], grid=(width, heads, 1), threadgroup=(128, 1, 1),
            output_shapes=[(3 * heads, width)], output_dtypes=[mx.float32],
        )[0]
    # Above 256 rows only the full eight-head block reaches MLX's 32768-column
    # threshold for SIMD summation. Keep that order even on a head tile.
    direct = rows <= 256 or (width == block and (groups > 1 or heads == 8))
    raw = mx.array([1 / rows]) if direct else logits.mean(axis=1)
    return _simd_stats()(
        inputs=[logits, lse, mean, raw], template=[("sum_rows", direct)],
        grid=(32, width, heads), threadgroup=(32, 8, 1),
        output_shapes=[(3 * heads, width)], output_dtypes=[mx.float32],
    )[0]
