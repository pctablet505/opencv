// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_LAYER_NORM_HPP
#define OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_LAYER_NORM_HPP

#include "../../op_cuda.hpp"

#include "../csl/stream.hpp"
#include "../csl/span.hpp"
#include "../csl/tensor.hpp"
#include "../csl/workspace.hpp"

#include "../kernels/fill_copy.hpp"
#include "../kernels/mvn.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <vector>
#include <utility>

namespace cv { namespace dnn { namespace cuda4dnn {

    template <class T>
    class LayerNormOp final : public CUDABackendNode {
     public:
        using wrapper_type = GetCUDABackendWrapperType<T>;

        LayerNormOp(csl::Stream stream_, const Mat &scale, const Mat &bias, int normalized_axis, float epsilon_, size_t loops)
            : stream(std::move(stream_)), epsilon(epsilon_) {
            CV_CheckGE(normalized_axis, 0, "LayerNorm/CUDA: axis needs to be normalized");
            axis = static_cast<size_t>(normalized_axis);

            if (!scale.empty()) {
                input_scale_tensor = csl::makeTensorHeader<T>(scale);
                csl::copyMatToTensor<T>(scale, input_scale_tensor, stream);
            }
            if (!bias.empty()) {
                input_bias_tensor = csl::makeTensorHeader<T>(bias);
                csl::copyMatToTensor<T>(bias, input_bias_tensor, stream);
            }

            CV_UNUSED(loops);
            scratch_mem_in_bytes = 0;
        }

        void forward(const std::vector<cv::Ptr<BackendWrapper>>& inputs,
                     const std::vector<cv::Ptr<BackendWrapper>>& outputs,
                     csl::Workspace& workspace) override {
            auto input_wrapper = inputs[0].dynamicCast<wrapper_type>();
            auto input = input_wrapper->getView();

            csl::TensorView<T> scale;
            if (input_scale_tensor.empty()) {
                auto scale_wrapper = inputs[1].dynamicCast<wrapper_type>();
                scale = scale_wrapper->getView();
            } else {
                scale = csl::TensorView<T>(input_scale_tensor);
            }

            csl::TensorView<T> bias;
            if (input_bias_tensor.empty()) {
                if (inputs.size() >= 3) {
                    auto bias_wrapper = inputs[2].dynamicCast<wrapper_type>();
                    bias = bias_wrapper->getView();
                }
            } else {
                bias = csl::TensorView<T>(input_bias_tensor);
            }

            auto output_wrapper = outputs[0].dynamicCast<wrapper_type>();
            auto output = output_wrapper->getSpan();

            CV_UNUSED(workspace);
            auto loops = input.size_range(0, axis);
            auto norm_size = input.size_range(axis, input.rank());
            if (norm_size == 1 && bias.empty()) {
                kernels::fill<T>(stream, output, 0.f);
                return;
            }
            if (!bias.empty())
                kernels::fused_layernorm<T>(stream, output, input, scale, bias, loops, norm_size, epsilon);
            else
                kernels::fused_layernorm<T>(stream, output, input, scale, csl::View<T>(), loops, norm_size, epsilon);
        }

        void forward(const std::vector<UMat>& inputs,
                     const std::vector<UMat>& outputs,
                     csl::Workspace& workspace) override {
            CV_UNUSED(workspace);
            auto input = csl::viewOf<T>(inputs[0]);

            csl::TensorView<T> scale = input_scale_tensor.empty() ? csl::viewOf<T>(inputs[1])
                                                                  : csl::TensorView<T>(input_scale_tensor);
            csl::TensorView<T> bias;
            if (!input_bias_tensor.empty())
                bias = csl::TensorView<T>(input_bias_tensor);
            else if (input_scale_tensor.empty() && inputs.size() >= 3)
                bias = csl::viewOf<T>(inputs[2]);

            auto output = csl::spanOf<T>(outputs[0]);

            auto loops = input.size_range(0, axis);
            auto norm_size = input.size_range(axis, input.rank());
            if (norm_size == 1 && bias.empty()) {
                kernels::fill<T>(stream, output, 0.f);
                return;
            }

            if (!bias.empty())
                kernels::fused_layernorm<T>(stream, output, input, scale, bias, loops, norm_size, epsilon);
            else
                kernels::fused_layernorm<T>(stream, output, input, scale, csl::View<T>(), loops, norm_size, epsilon);
        }

        std::size_t get_workspace_memory_in_bytes() const noexcept override { return scratch_mem_in_bytes; }

     private:
        csl::Stream stream;
        csl::Tensor<T> input_scale_tensor;
        csl::Tensor<T> input_bias_tensor;

        float epsilon;
        size_t axis;

        std::size_t scratch_mem_in_bytes;
    };

}}} // cv::dnn::cuda4dnn

#endif // OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_LAYER_NORM_HPP
