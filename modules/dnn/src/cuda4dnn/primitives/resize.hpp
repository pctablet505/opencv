// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_RESIZE_HPP
#define OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_RESIZE_HPP

#include "../../op_cuda.hpp"

#include "../csl/stream.hpp"

#include "../kernels/resize.hpp"

#include <utility>

namespace cv { namespace dnn { namespace cuda4dnn {

    enum class InterpolationType {
        NEAREST_NEIGHBOUR,
        BILINEAR
    };

    struct ResizeConfiguration {
        InterpolationType type;
        bool align_corners;
        bool half_pixel_centers;
        bool length1_at_zero = false;  // ONNX pytorch_half_pixel: an output axis of length 1 samples coordinate 0
    };

    template <class T>
    class ResizeOp final : public CUDABackendNode {
    public:
        using wrapper_type = GetCUDABackendWrapperType<T>;

        ResizeOp(csl::Stream stream_, const ResizeConfiguration& config)
            : stream(std::move(stream_))
        {
            type = config.type;
            align_corners = config.align_corners;
            half_pixel_centers = config.half_pixel_centers;
            length1_at_zero = config.length1_at_zero;
        }

        void forward(
            const std::vector<cv::Ptr<BackendWrapper>>& inputs,
            const std::vector<cv::Ptr<BackendWrapper>>& outputs,
            csl::Workspace& workspace) override
        {
            // sometimes the target shape is taken from the second input; we don't use it however
            CV_Assert((inputs.size() == 1 || inputs.size() == 2) && outputs.size() == 1);

            auto input_wrapper = inputs[0].dynamicCast<wrapper_type>();
            auto output_wrapper = outputs[0].dynamicCast<wrapper_type>();
            run(output_wrapper->getSpan(), input_wrapper->getView());
        }

        // the 5.x engine passes every input of Resize2 (roi, scales, sizes too); only the data is read
        void forward(
            const std::vector<UMat>& inputs,
            const std::vector<UMat>& outputs,
            csl::Workspace& workspace) override
        {
            CV_Assert(!inputs.empty() && outputs.size() == 1);
            // the kernels resize the last two axes: a 1-D resize of (N, C, W) runs as (N, C, 1, W)
            const auto as4d = [](const UMat& u) {
                if (u.dims != 3)
                    return u;
                const int sz[] = { u.size[0], u.size[1], 1, u.size[2] };
                return u.reshape(1, 4, sz);
            };
            run(csl::spanOf<T>(as4d(outputs[0])), csl::viewOf<T>(as4d(inputs[0])));
        }

    private:
        void run(csl::TensorSpan<T> output, csl::TensorView<T> input)
        {
            // the kernels resize the last two axes only
            CV_Assert(output.rank() == input.rank());
            for (std::size_t i = 0; i + 2 < input.rank(); i++)
                CV_Assert(output.get_axis_size(i) == input.get_axis_size(i));

            const auto compute_scale = [this](std::size_t input_size, std::size_t output_size) {
                return (align_corners && output_size > 1) ?
                            static_cast<float>(input_size - 1) / (output_size - 1) :
                            static_cast<float>(input_size) / output_size;
            };

            auto out_height = output.get_axis_size(-2), out_width = output.get_axis_size(-1);
            auto in_height = input.get_axis_size(-2), in_width = input.get_axis_size(-1);
            float scale_height = compute_scale(in_height, out_height),
                  scale_width = compute_scale(in_width, out_width);
            // a zero scale with half-pixel centers clamps every coordinate to 0
            if (length1_at_zero && out_height == 1)
                scale_height = 0.f;
            if (length1_at_zero && out_width == 1)
                scale_width = 0.f;

            if (type == InterpolationType::NEAREST_NEIGHBOUR)
                kernels::resize_nn<T>(stream, output, input, scale_height, scale_width, align_corners, half_pixel_centers);
            else if (type == InterpolationType::BILINEAR)
                kernels::resize_bilinear<T>(stream, output, input, scale_height, scale_width, half_pixel_centers);
        }

        csl::Stream stream;
        InterpolationType type;
        bool align_corners, half_pixel_centers, length1_at_zero;
    };

}}} /* namespace cv::dnn::cuda4dnn */

#endif /* OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_RESIZE_HPP */
