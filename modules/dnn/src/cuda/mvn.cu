// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "math.hpp"
#include "types.hpp"
#include "atomics.hpp"
#include "vector_traits.hpp"
#include "block_stride_range.hpp"
#include "grid_stride_range.hpp"
#include "execution.hpp"

#include "../cuda4dnn/csl/stream.hpp"
#include "../cuda4dnn/csl/span.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

using namespace cv::dnn::cuda4dnn::csl;
using namespace cv::dnn::cuda4dnn::csl::device;

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

namespace raw {
    template <class T>
    __global__ void reduce_mean(Span<float> means, View<T> input, size_type inner_size) {
        for (auto idx : grid_stride_range(input.size())) {
            const index_type outer_idx = idx / inner_size;
            atomicAdd(&means[outer_idx], static_cast<float>(input[idx]) / inner_size);
        }
    }

    constexpr int MEAN_SQ_DIFF_BLOCK_SIZE = 256;

    __device__ __forceinline__ float warp_reduce_sum(float val) {
        for (int offset = GPU_WARP_SIZE / 2; offset > 0; offset /= 2)
            val += WARP_SHFL_XOR(val, offset);
        return val;
    }

    constexpr int MEAN_SQ_DIFF_NUM_WARPS = MEAN_SQ_DIFF_BLOCK_SIZE / GPU_WARP_SIZE;
    static_assert(MEAN_SQ_DIFF_NUM_WARPS > 0 && MEAN_SQ_DIFF_NUM_WARPS <= GPU_WARP_SIZE, "the warp partials must fit in one warp");

    // sums a and b over the block; warp 0 holds the totals afterwards
    __device__ __forceinline__ void block_reduce_sum2(float& a, float& b, float* partials_a, float* partials_b) {
        const int warp = threadIdx.x / GPU_WARP_SIZE;
        const int lane = threadIdx.x % GPU_WARP_SIZE;
        a = warp_reduce_sum(a);
        b = warp_reduce_sum(b);
        if (lane == 0) {
            partials_a[warp] = a;
            partials_b[warp] = b;
        }
        __syncthreads();
        if (warp == 0) {
            a = warp_reduce_sum(lane < MEAN_SQ_DIFF_NUM_WARPS ? partials_a[lane] : 0.f);
            b = warp_reduce_sum(lane < MEAN_SQ_DIFF_NUM_WARPS ? partials_b[lane] : 0.f);
        }
    }

    // One block per row. The first pass sums x and x^2, and M2 = sum(x^2) - sum(x) * mean multiplies their
    // rounding error by 1 + mean^2 / var. Rows with mean^2 > 64 var, or whose sums overflow, are summed again
    // from d = x - mean, and sum(d) corrects both mean and M2, as CPU normRefineMeanVar does.
    template <class T>
    __global__ __launch_bounds__(MEAN_SQ_DIFF_BLOCK_SIZE)
    void reduce_mean_sq_diff(Span<float> means, Span<float> sum_sq_diffs, View<T> input, size_type inner_size) {
        __shared__ float partials[4][MEAN_SQ_DIFF_NUM_WARPS];
        __shared__ float first_mean;
        __shared__ bool sum_again;

        const index_type outer_idx = blockIdx.x;
        const index_type row_start = outer_idx * inner_size;

        float sum = 0.f, sqr_sum = 0.f;
        for (auto i : block_stride_range<MEAN_SQ_DIFF_BLOCK_SIZE>(inner_size)) {
            const float x = static_cast<float>(input[row_start + i]);
            sum += x;
            sqr_sum += x * x;
        }
        block_reduce_sum2(sum, sqr_sum, partials[0], partials[1]);
        if (threadIdx.x == 0) {
            const float mean = sum / inner_size;
            const float m2 = sqr_sum - sum * mean;
            sum_again = !(isfinite(m2) && mean * mean * inner_size <= 64.f * m2);
            first_mean = mean;
            if (!sum_again) {
                means[outer_idx] = mean;
                sum_sq_diffs[outer_idx] = m2 < 0.f ? 0.f : m2;
            }
        }
        __syncthreads();
        if (!sum_again)
            return;

        const float mean0 = first_mean;
        float diff_sum = 0.f;
        sqr_sum = 0.f;
        for (auto i : block_stride_range<MEAN_SQ_DIFF_BLOCK_SIZE>(inner_size)) {
            const float diff = static_cast<float>(input[row_start + i]) - mean0;
            diff_sum += diff;
            sqr_sum += diff * diff;
        }
        block_reduce_sum2(diff_sum, sqr_sum, partials[2], partials[3]);
        if (threadIdx.x == 0) {
            const float dmean = diff_sum / inner_size;
            means[outer_idx] = mean0 + dmean;
            const float m2 = sqr_sum - diff_sum * dmean;
            sum_sq_diffs[outer_idx] = m2 < 0.f ? 0.f : m2;
        }
    }

    __global__ void compute_normalization_scale(Span<float> scale, View<float> sum_sq_diffs, size_type inner_size, float eps) {
        for (auto idx : grid_stride_range(scale.size())) {
            auto var = sum_sq_diffs[idx] / inner_size;
            using device::rsqrt;
            scale[idx] = rsqrt(eps + var);
        }
    }

    template <class T>
    __global__ void normalize_mean(Span<T> output, View<T> input, View<float> means, size_type inner_size) {
        for (auto idx : grid_stride_range(output.size())) {
            const index_type outer_idx = idx / inner_size;
            output[idx] = static_cast<float>(input[idx]) - means[outer_idx];
        }
    }

    template <class T>
    __global__ void normalize_mean_variance(Span<T> output, View<T> input, View<float> means, View<float> scale, size_type inner_size) {
        for (auto idx : grid_stride_range(output.size())) {
            const index_type outer_idx = idx / inner_size;
            output[idx] = (static_cast<float>(input[idx]) - means[outer_idx]) * scale[outer_idx];
        }
    }

    template <class T>
    __global__ void normalize_mean_variance_channelwise(Span<T> output, View<T> input, View<T> scale, View<T> bias, View<float> means, View<float> inv_stddev, size_type inner_size, size_type C) {
        for (auto idx : grid_stride_range(output.size())) {
            const index_type outer_idx = idx / inner_size;
            const index_type c = outer_idx % C;
            auto s = static_cast<float>(scale[c]) * inv_stddev[outer_idx];
            auto b = static_cast<float>(bias[c]);
            output[idx] = (static_cast<float>(input[idx]) - means[outer_idx]) * s + b;
        }
    }

    template <class T>
    __global__ void normalize_mean_variance_groupwise(Span<T> output, View<T> input, View<T> scale, View<T> bias, View<float> means, View<float> inv_stddev, size_type inner_size, size_type C, size_type num_groups, size_type group_size) {
        for (auto idx : grid_stride_range(output.size())) {
            const index_type outer_idx = idx / inner_size;
            const index_type c = outer_idx % C;
            const index_type group_idx = outer_idx / group_size;
            auto s = static_cast<float>(scale[c]) * inv_stddev[group_idx];
            auto b = static_cast<float>(bias[c]);
            output[idx] = (static_cast<float>(input[idx]) - means[group_idx]) * s + b;
        }
    }

    template <class T>
    __global__ void normalize_mean_variance_layernorm(Span<T> output, View<T> input, View<T> scale, View<float> means, View<float> inv_stddev, size_type inner_size) {
        for (auto idx : grid_stride_range(output.size())) {
            const index_type outer_idx = idx / inner_size;
            const index_type inner_idx = idx % inner_size;
            auto s = static_cast<float>(scale[inner_idx]) * inv_stddev[outer_idx];
            output[idx] = (static_cast<float>(input[idx]) - means[outer_idx]) * s;
        }
    }

    template <class T>
    __global__ void normalize_mean_variance_layernorm_with_bias(Span<T> output, View<T> input, View<T> scale, View<T> bias, View<float> means, View<float> inv_stddev, size_type inner_size) {
        for (auto idx : grid_stride_range(output.size())) {
            const index_type outer_idx = idx / inner_size;
            const index_type inner_idx = idx % inner_size;
            auto s = static_cast<float>(scale[inner_idx]) * inv_stddev[outer_idx];
            auto b = static_cast<float>(bias[inner_idx]);
            output[idx] = (static_cast<float>(input[idx]) - means[outer_idx]) * s + b;
        }
    }
}

template <class T>
void reduce_mean(const Stream& stream, Span<float> means, View<T> input, std::size_t inner_size)
{
    CV_Assert(input.size() / inner_size == means.size());

    auto kernel = raw::reduce_mean<T>;
    auto policy = make_policy(kernel, input.size(), 0, stream);
    launch_kernel(kernel, policy, means, input, inner_size);
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
template void reduce_mean(const Stream&, Span<float>, View<__half>, std::size_t);
#endif
template void reduce_mean(const Stream&, Span<float>, View<float>, std::size_t);

template <class T>
void reduce_mean_sq_diff(const Stream& stream, Span<float> means, Span<float> sum_sq_diffs, View<T> input, std::size_t inner_size)
{
    CV_Assert(input.size() / inner_size == means.size());
    CV_Assert(input.size() / inner_size == sum_sq_diffs.size());

    if (means.size() == 0)
        return;

    auto kernel = raw::reduce_mean_sq_diff<T>;
    auto policy = execution_policy(dim3(static_cast<unsigned int>(means.size())),
                                   dim3(raw::MEAN_SQ_DIFF_BLOCK_SIZE), 0, stream);
    launch_kernel(kernel, policy, means, sum_sq_diffs, input, inner_size);
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
template void reduce_mean_sq_diff(const Stream&, Span<float>, Span<float>, View<__half>, std::size_t);
#endif
template void reduce_mean_sq_diff(const Stream&, Span<float>, Span<float>, View<float>, std::size_t);

void compute_normalization_scale(const Stream& stream, Span<float> scale, View<float> sum_sq_diffs, std::size_t inner_size, float eps)
{
    CV_Assert(scale.size() == sum_sq_diffs.size());

    auto kernel = raw::compute_normalization_scale;
    auto policy = make_policy(kernel, scale.size(), 0, stream);
    launch_kernel(kernel, policy, scale, sum_sq_diffs, inner_size, eps);
}

template <class T>
void normalize_mean(const Stream& stream, Span<T> output, View<T> input, View<float> means, std::size_t inner_size)
{
    CV_Assert(output.size() == input.size());
    CV_Assert(input.size() / inner_size == means.size());

    auto kernel = raw::normalize_mean<T>;
    auto policy = make_policy(kernel, output.size(), 0, stream);
    launch_kernel(kernel, policy, output, input, means, inner_size);
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
template void normalize_mean(const Stream&, Span<__half>, View<__half>, View<float>, std::size_t);
#endif
template void normalize_mean(const Stream&, Span<float>, View<float>, View<float>, std::size_t);

template <class T>
void normalize_mean_variance(const Stream& stream, Span<T> output, View<T> input, View<float> means, View<float> scale, std::size_t inner_size)
{
    CV_Assert(input.size() == output.size());
    CV_Assert(input.size() / inner_size == means.size());
    CV_Assert(input.size() / inner_size == scale.size());

    auto kernel = raw::normalize_mean_variance<T>;
    auto policy = make_policy(kernel, output.size(), 0, stream);
    launch_kernel(kernel, policy, output, input, means, scale, inner_size);
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
template void normalize_mean_variance(const Stream&, Span<__half>, View<__half>, View<float>, View<float>, std::size_t);
#endif
template void normalize_mean_variance(const Stream&, Span<float>, View<float>, View<float>, View<float>, std::size_t);

template <class T>
void normalize_mean_variance_channelwise(const Stream& stream, Span<T> output, View<T> input, View<T> scale, View<T> bias, View<float> means, View<float> inv_stddev, std::size_t inner_size, std::size_t C)
{
    CV_Assert(input.size() == output.size());
    CV_Assert(input.size() / inner_size == means.size());
    CV_Assert(means.size() == inv_stddev.size());

    auto kernel = raw::normalize_mean_variance_channelwise<T>;
    auto policy = make_policy(kernel, output.size(), 0, stream);
    launch_kernel(kernel, policy, output, input, scale, bias, means, inv_stddev, inner_size, C);
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
template void normalize_mean_variance_channelwise(const Stream&, Span<__half> /*output*/, View<__half> /*input*/, View<__half> /*scale*/, View<__half> /*bias*/, View<float> /*means*/, View<float> /*inv_stddev*/, std::size_t, std::size_t);
#endif
template void normalize_mean_variance_channelwise(const Stream&, Span<float> /*output*/, View<float> /*input*/, View<float> /*scale*/, View<float> /*bias*/, View<float> /*means*/, View<float> /*inv_stddev*/, std::size_t, std::size_t);

template <class T>
void normalize_mean_variance_groupwise(const Stream& stream, Span<T> output, View<T> input, View<T> scale, View<T> bias, View<float> means, View<float> inv_stddev, std::size_t inner_size, std::size_t C, std::size_t num_groups, std::size_t group_size)
{
    CV_Assert(input.size() == output.size());
    CV_Assert(input.size() / inner_size == means.size() * group_size);
    CV_Assert(means.size() == inv_stddev.size());

    auto kernel = raw::normalize_mean_variance_groupwise<T>;
    auto policy = make_policy(kernel, output.size(), 0, stream);
    launch_kernel(kernel, policy, output, input, scale, bias, means, inv_stddev, inner_size, C, num_groups, group_size);
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
template void normalize_mean_variance_groupwise(const Stream&, Span<__half> /*output*/, View<__half> /*input*/, View<__half> /*scale*/, View<__half> /*bias*/, View<float> /*means*/, View<float> /*inv_stddev*/, std::size_t, std::size_t, std::size_t, std::size_t);
#endif
template void normalize_mean_variance_groupwise(const Stream&, Span<float> /*output*/, View<float> /*input*/, View<float> /*scale*/, View<float> /*bias*/, View<float> /*means*/, View<float> /*inv_stddev*/, std::size_t, std::size_t, std::size_t, std::size_t);


template <class T>
void normalize_mean_variance_layernorm(const Stream& stream, Span<T> output, View<T> input, View<T> scale, View<float> means, View<float> inv_stddev, std::size_t inner_size)
{
    CV_Assert(input.size() == output.size());
    CV_Assert(input.size() / inner_size == means.size());
    CV_Assert(means.size() == inv_stddev.size());

    auto kernel = raw::normalize_mean_variance_layernorm<T>;
    auto policy = make_policy(kernel, output.size(), 0, stream);
    launch_kernel(kernel, policy, output, input, scale, means, inv_stddev, inner_size);
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
template void normalize_mean_variance_layernorm(const Stream&, Span<__half> /*output*/, View<__half> /*input*/, View<__half> /*scale*/, View<float> /*means*/, View<float> /*inv_stddev*/, std::size_t);
#endif
template void normalize_mean_variance_layernorm(const Stream&, Span<float> /*output*/, View<float> /*input*/, View<float> /*scale*/, View<float> /*means*/, View<float> /*inv_stddev*/, std::size_t);

template <class T>
void normalize_mean_variance_layernorm(const Stream& stream, Span<T> output, View<T> input, View<T> scale, View<T> bias, View<float> means, View<float> inv_stddev, std::size_t inner_size)
{
    CV_Assert(input.size() == output.size());
    CV_Assert(input.size() / inner_size == means.size());
    CV_Assert(means.size() == inv_stddev.size());

    auto kernel = raw::normalize_mean_variance_layernorm_with_bias<T>;
    auto policy = make_policy(kernel, output.size(), 0, stream);
    launch_kernel(kernel, policy, output, input, scale, bias, means, inv_stddev, inner_size);
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
template void normalize_mean_variance_layernorm(const Stream&, Span<__half> /*output*/, View<__half> /*input*/, View<__half> /*scale*/, View<__half> /*bias*/, View<float> /*means*/, View<float> /*inv_stddev*/, std::size_t);
#endif
template void normalize_mean_variance_layernorm(const Stream&, Span<float> /*output*/, View<float> /*input*/, View<float> /*scale*/, View<float> /*bias*/, View<float> /*means*/, View<float> /*inv_stddev*/, std::size_t);

namespace layernorm_detail {

    // Reduces (a, b) across the entire block and broadcasts the identical totals to every thread.
    // Single-warp blocks (blockDim.x <= 32) skip shared memory and __syncthreads() entirely.
    __device__ __forceinline__ void block_reduce_sum2_bcast(float& a, float& b, float* smem_a, float* smem_b) {
#pragma unroll
        for (int off = GPU_WARP_SIZE / 2; off > 0; off >>= 1) {
            a += WARP_SHFL_XOR(a, off);
            b += WARP_SHFL_XOR(b, off);
        }
        if (blockDim.x <= GPU_WARP_SIZE)
            return;
        const int tid = threadIdx.x;
        const int lane = tid & (GPU_WARP_SIZE - 1);
        const int wid = tid / GPU_WARP_SIZE;
        const int nwarps = blockDim.x / GPU_WARP_SIZE;
        if (lane == 0) {
            smem_a[wid] = a;
            smem_b[wid] = b;
        }
        __syncthreads();
        if (wid == 0) {
            float va = (lane < nwarps) ? smem_a[lane] : 0.f;
            float vb = (lane < nwarps) ? smem_b[lane] : 0.f;
#pragma unroll
            for (int off = GPU_WARP_SIZE / 2; off > 0; off >>= 1) {
                va += WARP_SHFL_XOR(va, off);
                vb += WARP_SHFL_XOR(vb, off);
            }
            if (lane == 0) {
                smem_a[0] = va;
                smem_b[0] = vb;
            }
        }
        __syncthreads();
        a = smem_a[0];
        b = smem_b[0];
    }

    constexpr int LN_REG_BLOCK = 256;
    constexpr int LN_2PASS_BLOCK = 512;
    constexpr int LN_MAX_REG_ITEMS_PER_THREAD = 16;
    constexpr std::size_t LN_MAX_REG_NORM_SIZE =
        static_cast<std::size_t>(LN_REG_BLOCK) * LN_MAX_REG_ITEMS_PER_THREAD;

    // Single-pass register-cached fused LayerNorm (norm_size <= 4096), zero scratch workspace.
    // Preserves adaptive centered second pass when mean^2 > 64*var or m2 overflows (without re-reading VRAM).
    template <class T, int V, int MAX_VECS, bool HasBias>
    __global__ void fused_layernorm_reg_kernel(
        T* output, const T* input,
        const T* __restrict__ scale, const T* __restrict__ bias,
        std::int64_t loops, int nvec, float norm_size_f, float inv_n, float eps)
    {
        using vec_t = device::vector_type<T, V>;
        __shared__ float smem_a[32];
        __shared__ float smem_b[32];
        const int tid = threadIdx.x;
        const auto* s_v = reinterpret_cast<const vec_t*>(scale);
        const auto* b_v = HasBias ? reinterpret_cast<const vec_t*>(bias) : nullptr;

        for (std::int64_t row = blockIdx.x; row < loops; row += gridDim.x) {
            if (row != blockIdx.x && blockDim.x > GPU_WARP_SIZE)
                __syncthreads();
            const auto* in_v = reinterpret_cast<const vec_t*>(input) + row * nvec;
            auto* out_v = reinterpret_cast<vec_t*>(output) + row * nvec;

            float reg[MAX_VECS][V];
            float sum = 0.f, sqr_sum = 0.f;
#pragma unroll
            for (int i = 0; i < MAX_VECS; ++i) {
                const int vc = tid + i * LN_REG_BLOCK;
                if (vc < nvec) {
                    vec_t xv;
                    device::v_load(xv, in_v[vc]);
#pragma unroll
                    for (int j = 0; j < V; ++j) {
                        const float fx = static_cast<float>(xv.data[j]);
                        reg[i][j] = fx;
                        sum += fx;
                        sqr_sum += fx * fx;
                    }
                }
            }
            block_reduce_sum2_bcast(sum, sqr_sum, smem_a, smem_b);

            float mean = sum * inv_n;
            float m2 = sqr_sum - sum * mean;
            if (!(isfinite(m2) && mean * mean * norm_size_f <= 64.f * m2)) {
                if (blockDim.x > GPU_WARP_SIZE)
                    __syncthreads();
                float diff_sum = 0.f, diff_sq = 0.f;
#pragma unroll
                for (int i = 0; i < MAX_VECS; ++i) {
                    const int vc = tid + i * LN_REG_BLOCK;
                    if (vc < nvec) {
#pragma unroll
                        for (int j = 0; j < V; ++j) {
                            const float d = reg[i][j] - mean;
                            diff_sum += d;
                            diff_sq += d * d;
                        }
                    }
                }
                block_reduce_sum2_bcast(diff_sum, diff_sq, smem_a, smem_b);
                const float dmean = diff_sum * inv_n;
                mean += dmean;
                m2 = diff_sq - diff_sum * dmean;
            }
            const float inv_std = rsqrtf((m2 < 0.f ? 0.f : m2) * inv_n + eps);

#pragma unroll
            for (int i = 0; i < MAX_VECS; ++i) {
                const int vc = tid + i * LN_REG_BLOCK;
                if (vc < nvec) {
                    vec_t sv, bv, ov;
                    device::v_load(sv, s_v[vc]);
                    if (HasBias)
                        device::v_load(bv, b_v[vc]);
#pragma unroll
                    for (int j = 0; j < V; ++j) {
                        const float y = (reg[i][j] - mean) * (static_cast<float>(sv.data[j]) * inv_std);
                        ov.data[j] = static_cast<T>(HasBias ? (y + static_cast<float>(bv.data[j])) : y);
                    }
                    device::v_store(out_v[vc], ov);
                }
            }
        }
    }

    // Streaming fused LayerNorm for large rows (norm_size > 4096), zero scratch workspace.
    template <class T, int V, bool HasBias>
    __global__ void fused_layernorm_2pass_kernel(
        T* output, const T* input,
        const T* __restrict__ scale, const T* __restrict__ bias,
        std::int64_t loops, std::size_t nvec, float norm_size_f, float inv_n, float eps)
    {
        using vec_t = device::vector_type<T, V>;
        __shared__ float smem_a[32];
        __shared__ float smem_b[32];
        const int tid = threadIdx.x;
        const auto* s_v = reinterpret_cast<const vec_t*>(scale);
        const auto* b_v = HasBias ? reinterpret_cast<const vec_t*>(bias) : nullptr;

        for (std::int64_t row = blockIdx.x; row < loops; row += gridDim.x) {
            if (row != blockIdx.x)
                __syncthreads();
            const auto* in_v = reinterpret_cast<const vec_t*>(input) + row * static_cast<std::int64_t>(nvec);
            auto* out_v = reinterpret_cast<vec_t*>(output) + row * static_cast<std::int64_t>(nvec);

            float sum = 0.f, sqr_sum = 0.f;
            for (std::size_t vc = tid; vc < nvec; vc += blockDim.x) {
                vec_t xv;
                device::v_load(xv, in_v[vc]);
#pragma unroll
                for (int j = 0; j < V; ++j) {
                    const float fx = static_cast<float>(xv.data[j]);
                    sum += fx;
                    sqr_sum += fx * fx;
                }
            }
            block_reduce_sum2_bcast(sum, sqr_sum, smem_a, smem_b);

            float mean = sum * inv_n;
            float m2 = sqr_sum - sum * mean;
            if (!(isfinite(m2) && mean * mean * norm_size_f <= 64.f * m2)) {
                __syncthreads();
                float diff_sum = 0.f, diff_sq = 0.f;
                for (std::size_t vc = tid; vc < nvec; vc += blockDim.x) {
                    vec_t xv;
                    device::v_load(xv, in_v[vc]);
#pragma unroll
                    for (int j = 0; j < V; ++j) {
                        const float d = static_cast<float>(xv.data[j]) - mean;
                        diff_sum += d;
                        diff_sq += d * d;
                    }
                }
                block_reduce_sum2_bcast(diff_sum, diff_sq, smem_a, smem_b);
                const float dmean = diff_sum * inv_n;
                mean += dmean;
                m2 = diff_sq - diff_sum * dmean;
            }
            const float inv_std = rsqrtf((m2 < 0.f ? 0.f : m2) * inv_n + eps);

            for (std::size_t vc = tid; vc < nvec; vc += blockDim.x) {
                vec_t xv, sv, bv, ov;
                device::v_load(xv, in_v[vc]);
                device::v_load(sv, s_v[vc]);
                if (HasBias)
                    device::v_load(bv, b_v[vc]);
#pragma unroll
                for (int j = 0; j < V; ++j) {
                    const float y = (static_cast<float>(xv.data[j]) - mean) * (static_cast<float>(sv.data[j]) * inv_std);
                    ov.data[j] = static_cast<T>(HasBias ? (y + static_cast<float>(bv.data[j])) : y);
                }
                device::v_store(out_v[vc], ov);
            }
        }
    }

    template <class T, int V, bool HasBias>
    void launch_layernorm(const Stream& stream, T* out_p, const T* in_p,
                          const T* s_p, const T* b_p,
                          std::int64_t n_rows, std::size_t norm_size, float eps)
    {
        static_assert(LN_MAX_REG_ITEMS_PER_THREAD % V == 0, "LN_MAX_REG_ITEMS_PER_THREAD must be divisible by V");
        constexpr int FULL_VECS = LN_MAX_REG_ITEMS_PER_THREAD / V;
        const unsigned int grid = static_cast<unsigned int>(std::min<std::int64_t>(n_rows, 65535LL));
        const std::size_t nvec = norm_size / V;
        const float norm_size_f = static_cast<float>(norm_size);
        const float inv_n = 1.f / norm_size_f;

        if (norm_size <= LN_MAX_REG_NORM_SIZE) {
            const int nvec_i = static_cast<int>(nvec);
            CV_Assert(nvec_i <= FULL_VECS * LN_REG_BLOCK);
            if (nvec_i <= LN_REG_BLOCK) {
                const unsigned int block = static_cast<unsigned int>(
                    std::min<int>(LN_REG_BLOCK, std::max<int>(32, ((nvec_i + 31) / 32) * 32)));
                auto policy = execution_policy(dim3(grid), dim3(block), stream);
                auto kernel = fused_layernorm_reg_kernel<T, V, 1, HasBias>;
                launch_kernel(kernel, policy, out_p, in_p, s_p, b_p, n_rows, nvec_i, norm_size_f, inv_n, eps);
            } else if (FULL_VECS > 2 && nvec_i <= 2 * LN_REG_BLOCK) {
                auto policy = execution_policy(dim3(grid), dim3(LN_REG_BLOCK), stream);
                auto kernel = fused_layernorm_reg_kernel<T, V, 2, HasBias>;
                launch_kernel(kernel, policy, out_p, in_p, s_p, b_p, n_rows, nvec_i, norm_size_f, inv_n, eps);
            } else {
                auto policy = execution_policy(dim3(grid), dim3(LN_REG_BLOCK), stream);
                auto kernel = fused_layernorm_reg_kernel<T, V, FULL_VECS, HasBias>;
                launch_kernel(kernel, policy, out_p, in_p, s_p, b_p, n_rows, nvec_i, norm_size_f, inv_n, eps);
            }
        } else {
            auto policy = execution_policy(dim3(grid), dim3(LN_2PASS_BLOCK), stream);
            auto kernel = fused_layernorm_2pass_kernel<T, V, HasBias>;
            launch_kernel(kernel, policy, out_p, in_p, s_p, b_p, n_rows, nvec, norm_size_f, inv_n, eps);
        }
    }

    template <class T, bool HasBias>
    void dispatch_layernorm(const Stream& stream, Span<T> output, View<T> input,
                            View<T> scale, View<T> bias,
                            std::size_t loops, std::size_t norm_size, float eps)
    {
        T* out_p = output.data().get();
        const T* in_p = input.data().get();
        const T* s_p = scale.data().get();
        const T* b_p = HasBias ? bias.data().get() : nullptr;
        const std::int64_t n_rows = static_cast<std::int64_t>(loops);

        auto aligned = [&](std::size_t V) {
            return (norm_size % V == 0) &&
                   is_fully_aligned<T>(output, V) &&
                   is_fully_aligned<T>(input, V) &&
                   is_fully_aligned<T>(scale, V) &&
                   (!HasBias || is_fully_aligned<T>(bias, V));
        };

        constexpr std::size_t V16 = 16 / sizeof(T);
        if (aligned(V16)) {
            launch_layernorm<T, static_cast<int>(V16), HasBias>(stream, out_p, in_p, s_p, b_p, n_rows, norm_size, eps);
        } else if (V16 > 4 && aligned(4)) {
            launch_layernorm<T, 4, HasBias>(stream, out_p, in_p, s_p, b_p, n_rows, norm_size, eps);
        } else if (aligned(2)) {
            launch_layernorm<T, 2, HasBias>(stream, out_p, in_p, s_p, b_p, n_rows, norm_size, eps);
        } else {
            launch_layernorm<T, 1, HasBias>(stream, out_p, in_p, s_p, b_p, n_rows, norm_size, eps);
        }
    }

} // namespace layernorm_detail

template <class T>
void fused_layernorm(const Stream& stream, Span<T> output, View<T> input,
                     View<T> scale, View<T> bias,
                     std::size_t loops, std::size_t norm_size, float eps)
{
    if (loops == 0 || norm_size == 0)
        return;

    CV_Assert(output.size() == input.size());
    CV_Assert(static_cast<std::size_t>(input.size()) == loops * norm_size);
    CV_Assert(static_cast<std::size_t>(scale.size()) == norm_size);
    if (!bias.empty()) {
        CV_Assert(static_cast<std::size_t>(bias.size()) == norm_size);
        layernorm_detail::dispatch_layernorm<T, true>(stream, output, input, scale, bias, loops, norm_size, eps);
    } else {
        layernorm_detail::dispatch_layernorm<T, false>(stream, output, input, scale, bias, loops, norm_size, eps);
    }
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
template void fused_layernorm<__half>(const Stream&, Span<__half>, View<__half>, View<__half>, View<__half>, std::size_t, std::size_t, float);
#endif
template void fused_layernorm<float>(const Stream&, Span<float>, View<float>, View<float>, View<float>, std::size_t, std::size_t, float);

}}}} /* namespace cv::dnn::cuda4dnn::kernels */
