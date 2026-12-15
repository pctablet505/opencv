// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "grid_stride_range.hpp"
#include "execution.hpp"

#include "../cuda4dnn/csl/stream.hpp"
#include "../cuda4dnn/csl/span.hpp"

#include "../cuda4dnn/kernels/cast.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>

using namespace cv::dnn::cuda4dnn::csl;
using namespace cv::dnn::cuda4dnn::csl::device;

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

    namespace raw {
        template <class TOut, class TIn>
        struct Converter {
            __device__ static TOut apply(TIn v) { return static_cast<TOut>(v); }
        };

        template <class TIn>
        struct Converter<bool, TIn> {
            __device__ static bool apply(TIn v) { return v != TIn(0); }
        };

        template <>
        struct Converter<std::int32_t, std::int64_t> {
            __device__ static std::int32_t apply(std::int64_t v) {
                return v > INT32_MAX ? INT32_MAX : (v < INT32_MIN ? INT32_MIN : static_cast<std::int32_t>(v));
            }
        };

        // ONNX float->int truncates toward zero, as the CPU Cast does
        template <>
        struct Converter<std::int32_t, float> {
            __device__ static std::int32_t apply(float v) { return __float2int_rz(v); }
        };

        template <>
        struct Converter<std::int64_t, float> {
            __device__ static std::int64_t apply(float v) { return __float2ll_rz(v); }
        };

        // the FP16 target stores float tensors as half
        template <>
        struct Converter<__half, float> {
            __device__ static __half apply(float v) { return __float2half(v); }
        };
        template <>
        struct Converter<float, __half> {
            __device__ static float apply(__half v) { return __half2float(v); }
        };
        template <>
        struct Converter<__half, bool> {
            __device__ static __half apply(bool v) { return __float2half(v ? 1.f : 0.f); }
        };
        template <>
        struct Converter<__half, std::int32_t> {
            __device__ static __half apply(std::int32_t v) { return __int2half_rn(v); }
        };
        template <>
        struct Converter<__half, std::int64_t> {
            __device__ static __half apply(std::int64_t v) { return __ll2half_rn(v); }
        };
        template <>
        struct Converter<std::int32_t, __half> {
            __device__ static std::int32_t apply(__half v) { return __half2int_rz(v); }
        };
        template <>
        struct Converter<std::int64_t, __half> {
            __device__ static std::int64_t apply(__half v) { return __half2ll_rz(v); }
        };
        template <>
        struct Converter<bool, __half> {
            __device__ static bool apply(__half v) { return __half2float(v) != 0.f; }
        };

        template <class TOut, class TIn>
        __global__ void cast(Span<TOut> output, View<TIn> input) {
            for (auto i : grid_stride_range(output.size()))
                output[i] = Converter<TOut, TIn>::apply(input[i]);
        }
    }

    template <class TOut, class TIn>
    void cast(const Stream& stream, Span<TOut> output, View<TIn> input) {
        CV_Assert(output.size() == input.size());
        if (output.size() == 0)
            return;
        auto kernel = raw::cast<TOut, TIn>;
        auto policy = make_policy(kernel, output.size(), 0, stream);
        launch_kernel(kernel, policy, output, input);
    }

    template void cast(const Stream&, Span<bool>, View<bool>);
    template void cast(const Stream&, Span<bool>, View<std::int32_t>);
    template void cast(const Stream&, Span<bool>, View<std::int64_t>);
    template void cast(const Stream&, Span<bool>, View<float>);
    template void cast(const Stream&, Span<std::int32_t>, View<bool>);
    template void cast(const Stream&, Span<std::int32_t>, View<std::int32_t>);
    template void cast(const Stream&, Span<std::int32_t>, View<std::int64_t>);
    template void cast(const Stream&, Span<std::int32_t>, View<float>);
    template void cast(const Stream&, Span<std::int64_t>, View<bool>);
    template void cast(const Stream&, Span<std::int64_t>, View<std::int32_t>);
    template void cast(const Stream&, Span<std::int64_t>, View<std::int64_t>);
    template void cast(const Stream&, Span<std::int64_t>, View<float>);
    template void cast(const Stream&, Span<float>, View<bool>);
    template void cast(const Stream&, Span<float>, View<std::int32_t>);
    template void cast(const Stream&, Span<float>, View<std::int64_t>);
    template void cast(const Stream&, Span<float>, View<float>);
    template void cast(const Stream&, Span<__half>, View<bool>);
    template void cast(const Stream&, Span<__half>, View<std::int32_t>);
    template void cast(const Stream&, Span<__half>, View<std::int64_t>);
    template void cast(const Stream&, Span<__half>, View<float>);
    template void cast(const Stream&, Span<bool>, View<__half>);
    template void cast(const Stream&, Span<std::int32_t>, View<__half>);
    template void cast(const Stream&, Span<std::int64_t>, View<__half>);
    template void cast(const Stream&, Span<float>, View<__half>);
    template void cast(const Stream&, Span<__half>, View<__half>);

}}}} /* namespace cv::dnn::cuda4dnn::kernels */
