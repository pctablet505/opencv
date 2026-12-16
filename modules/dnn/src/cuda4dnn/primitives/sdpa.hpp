// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_SDPA_HPP
#define OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_SDPA_HPP

#include "../../op_cuda.hpp"

#include "../csl/stream.hpp"
#include "../csl/cublas.hpp"
#include "../csl/cudnn.hpp"
#if defined(HAVE_CUDNNJIT) || (defined(HAVE_CUDNN) && defined(CUDNN_VERSION) && (CUDNN_VERSION >= 90000))
#define OPENCV_DNN_CUDA_HAVE_CUDNN_GRAPH 1
#include "../csl/cudnn/graph.hpp"
#endif
#include "../csl/tensor.hpp"
#include "../csl/workspace.hpp"

#include "../kernels/permute.hpp"
#include "../kernels/softmax.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace cv { namespace dnn { namespace cuda4dnn {

    struct SDPAConfiguration {
        std::size_t batch_size = 0;
        std::size_t num_heads = 0;
        std::size_t seq_len_q = 0;
        std::size_t seq_len_kv = 0;
        std::size_t head_dim_qk = 0;
        std::size_t head_dim_v = 0;
        float scale = 1.0f;
        bool k_transposed = true;   // true: K is [B,H,D,Skv]; false: K is [B,H,Skv,D]
        int output_layout = 0;      // 0: [B,Sq,H*Dv], 1: [B,H,Sq,Dv], 2: [B,Sq,H,Dv], 3: [Sq,B,H,Dv]
        bool has_bias = false;
        std::array<std::size_t, 4> bias_dims = {1, 1, 1, 1};
    };

    /** CUDA Scaled-Dot-Product Attention on pre-projected Q, K (or K^T), V and optional additive bias.
     *
     *  FP16 uses cuDNN 9+ Graph-API FlashAttention (O(S) memory, direct output layout, optional bias);
     *  FP32 (and FP16 shapes declined by cuDNN) uses Q-tiled cuBLAS + fused bias/softmax, writing
     *  directly into Y with zero transpose when layout/batch allows.
     */
    template <class T>
    class SDPAOp final : public CUDABackendNode {
    public:
        SDPAOp(csl::Stream stream_, csl::cublas::Handle cublas_, csl::cudnn::Handle cudnn_,
               const SDPAConfiguration& cfg)
            : stream(std::move(stream_)),
              cublasHandle(std::move(cublas_)),
#ifdef OPENCV_DNN_CUDA_HAVE_CUDNN_GRAPH
              cudnnHandle(std::move(cudnn_)),
#endif
              config(cfg)
        {
#ifndef OPENCV_DNN_CUDA_HAVE_CUDNN_GRAPH
            CV_UNUSED(cudnn_);
#endif
            const std::size_t B = cfg.batch_size;
            const std::size_t H = cfg.num_heads;
            const std::size_t S_q = cfg.seq_len_q;
            const std::size_t S_kv = cfg.seq_len_kv;
            const std::size_t D = cfg.head_dim_qk;
            const std::size_t D_v = cfg.head_dim_v;

            if (cfg.has_bias) {
                std::int64_t running = 1;
                for (int d = 3; d >= 0; --d) {
                    bias_step[d] = (cfg.bias_dims[d] == 1) ? 0 : running;
                    running *= static_cast<std::int64_t>(cfg.bias_dims[d]);
                }
            }

            direct_output = (cfg.output_layout == 1) || (cfg.output_layout == 3) ||
                            ((cfg.output_layout == 0 || cfg.output_layout == 2) && B == 1);

#ifdef OPENCV_DNN_CUDA_HAVE_CUDNN_GRAPH
            if (std::is_same<T, half>::value && cudnnHandle) {
                csl::cudnn::SDPAGraphParams sp;
                sp.B = static_cast<int64_t>(B);
                sp.H = static_cast<int64_t>(H);
                sp.S_q = static_cast<int64_t>(S_q);
                sp.S_kv = static_cast<int64_t>(S_kv);
                sp.D_qk = static_cast<int64_t>(D);
                sp.D_v = static_cast<int64_t>(D_v);
                sp.q_stride = { static_cast<int64_t>(H * S_q * D),    static_cast<int64_t>(S_q * D),    static_cast<int64_t>(D),   1 };
                sp.k_stride = { static_cast<int64_t>(H * S_kv * D),   static_cast<int64_t>(S_kv * D),   static_cast<int64_t>(D),   1 };
                sp.v_stride = { static_cast<int64_t>(H * S_kv * D_v), static_cast<int64_t>(S_kv * D_v), static_cast<int64_t>(D_v), 1 };
                const int64_t hd_v = static_cast<int64_t>(H * D_v);
                if (cfg.output_layout == 1) {
                    sp.o_stride = { static_cast<int64_t>(H * S_q * D_v), static_cast<int64_t>(S_q * D_v), static_cast<int64_t>(D_v), 1 };
                } else if (cfg.output_layout == 3) {
                    sp.o_stride = { hd_v, static_cast<int64_t>(D_v), static_cast<int64_t>(B) * hd_v, 1 };
                } else {
                    sp.o_stride = { static_cast<int64_t>(S_q) * hd_v, static_cast<int64_t>(D_v), hd_v, 1 };
                }
                sp.scale = cfg.scale;
                if (cfg.has_bias) {
                    sp.has_bias = true;
                    for (int d = 0; d < 4; ++d)
                        sp.bias_dim[d] = static_cast<int64_t>(cfg.bias_dims[d]);
                    int64_t run = 1;
                    for (int d = 3; d >= 0; --d) {
                        sp.bias_stride[d] = run;
                        run *= sp.bias_dim[d];
                    }
                }
                if (sdpaGraph.tryBuild(cudnnHandle, sp))
                    use_cudnn_sdpa = true;
            }
#endif

            csl::WorkspaceBuilder builder;
#ifdef OPENCV_DNN_CUDA_HAVE_CUDNN_GRAPH
            if (use_cudnn_sdpa) {
                if (cfg.k_transposed)
                    builder.require<T>(B * H * S_kv * D); // K permuted from K^T [B,H,D,Skv] -> [B,H,Skv,D]
                if (sdpaGraph.get_workspace_size() > 0)
                    builder.require(sdpaGraph.get_workspace_size());
            } else
#endif
            if (B > 0 && H > 0 && S_q > 0 && S_kv > 0 && D > 0 && D_v > 0) {
                const std::size_t max_score_bytes = 64u * 1024u * 1024u;
                const std::size_t row_bytes = std::max<std::size_t>(1, B * H * S_kv * sizeof(T));
                q_tile = std::min<std::size_t>(S_q, 256);
                if (q_tile * row_bytes > max_score_bytes) {
                    const std::size_t fitted = max_score_bytes / row_bytes;
                    q_tile = std::min<std::size_t>(S_q, std::max<std::size_t>(1, fitted));
                }
                CV_Assert(S_kv <= static_cast<std::size_t>(std::numeric_limits<int>::max()));
                CV_Assert(B * H * q_tile <= static_cast<std::size_t>(std::numeric_limits<int>::max()));
                builder.require<T>(B * H * q_tile * S_kv); // scores_tile
                if (!direct_output)
                    builder.require<T>(B * H * S_q * D_v); // context [B,H,Sq,Dv]
            }
            scratch_mem_in_bytes = builder.required_workspace_size();
        }

        void forward(
            const std::vector<UMat>& inputs,
            const std::vector<UMat>& outputs,
            csl::Workspace& workspace) override
        {
            CV_Assert(inputs.size() == (config.has_bias ? 4u : 3u));
            CV_Assert(outputs.size() == 1);

            const std::size_t B = config.batch_size;
            const std::size_t H = config.num_heads;
            const std::size_t S_q = config.seq_len_q;
            const std::size_t S_kv = config.seq_len_kv;
            const std::size_t D = config.head_dim_qk;
            const std::size_t D_v = config.head_dim_v;

            if (B == 0 || H == 0 || S_q == 0 || D_v == 0)
                return;
            CV_Assert(S_kv > 0 && D > 0);

            auto Q = csl::viewOf<T>(inputs[0]);
            auto K_in = csl::viewOf<T>(inputs[1]);
            auto V = csl::viewOf<T>(inputs[2]);
            auto Y = csl::spanOf<T>(outputs[0]);
            csl::DevicePtr<const T> bias_ptr(nullptr);
            csl::View<T> bias_view;
            if (config.has_bias) {
                auto Bv = csl::viewOf<T>(inputs[3]);
                bias_ptr = Bv.get();
                bias_view = csl::View<T>(Bv);
            }

            csl::WorkspaceAllocator allocator(workspace);

#ifdef OPENCV_DNN_CUDA_HAVE_CUDNN_GRAPH
            if (use_cudnn_sdpa) {
                csl::DevicePtr<const T> k_ptr = K_in.get();
                if (config.k_transposed) {
                    const std::array<std::size_t, 4> k_shape = { B, H, S_kv, D };
                    auto K_buf = allocator.get_tensor_span<T>(k_shape.begin(), k_shape.end());
                    kernels::permute<T>(stream, K_buf, K_in, { 0, 1, 3, 2 });
                    k_ptr = csl::DevicePtr<const T>(K_buf.get().get());
                }

                void* sdpa_ws = nullptr;
                if (sdpaGraph.get_workspace_size() > 0)
                    sdpa_ws = allocator.get_instance(sdpaGraph.get_workspace_size()).get().get();

                sdpaGraph.execute(cudnnHandle, Q.get(), k_ptr, V.get(), Y.get(), sdpa_ws, bias_ptr);
                return;
            }
#endif

            auto scores_tile = allocator.get_span<T>(B * H * q_tile * S_kv);
            csl::TensorSpan<T> context;
            if (!direct_output) {
                const std::array<std::size_t, 4> ctx_shape = { B, H, S_q, D_v };
                context = allocator.get_tensor_span<T>(ctx_shape.begin(), ctx_shape.end());
            }

            const std::size_t bmm2_ldc = (config.output_layout == 1 || !direct_output) ? D_v : (B * H * D_v);
            const std::size_t bmm2_strideC = (config.output_layout == 1 || !direct_output) ? (S_q * D_v) : D_v;
            const std::size_t bmm2_qstep = (config.output_layout == 1 || !direct_output) ? D_v : (B * H * D_v);

            for (std::size_t q_start = 0; q_start < S_q; q_start += q_tile) {
                const std::size_t qlen = std::min(q_tile, S_q - q_start);

                // Q_tile [B*H, qlen, D] @ K^T [B*H, D, S_kv] * scale -> scores_tile [B*H, qlen, S_kv]
                csl::cublas::gemmStridedBatched<T>(
                    cublasHandle,
                    !config.k_transposed, false,
                    S_kv, qlen, D,
                    static_cast<T>(config.scale),
                    K_in.get(), config.k_transposed ? S_kv : D, D * S_kv,
                    Q.get() + q_start * D, D, S_q * D,
                    static_cast<T>(0.0),
                    scores_tile.data(), S_kv, qlen * S_kv,
                    B * H);

                const std::size_t tile_scores_elems = B * H * qlen * S_kv;
                csl::Span<T> scores_span(scores_tile.data(), tile_scores_elems);
                csl::View<T> scores_view(scores_tile.data(), tile_scores_elems);
                if (config.has_bias) {
                    kernels::softmax_with_bias<T>(
                        stream, scores_span, scores_view, bias_view,
                        static_cast<int>(B), static_cast<int>(H),
                        static_cast<int>(q_start), static_cast<int>(qlen), static_cast<int>(S_kv),
                        bias_step[0], bias_step[1], bias_step[2], bias_step[3]);
                } else {
                    kernels::softmax<T>(
                        stream, scores_span, scores_view,
                        static_cast<int>(S_kv), static_cast<int>(B * H * qlen), 1, false);
                }

                // scores_tile [B*H, qlen, S_kv] @ V [B*H, S_kv, D_v] -> Y (direct) or context
                auto c_base = direct_output ? Y.get() : context.get();
                csl::cublas::gemmStridedBatched<T>(
                    cublasHandle,
                    false, false,
                    D_v, qlen, S_kv,
                    static_cast<T>(1.0),
                    V.get(), D_v, S_kv * D_v,
                    scores_tile.data(), S_kv, qlen * S_kv,
                    static_cast<T>(0.0),
                    c_base + q_start * bmm2_qstep, bmm2_ldc, bmm2_strideC,
                    B * H);
            }

            if (!direct_output) {
                // context [B, H, S_q, D_v] -> Y [B, S_q, H, D_v]
                auto out4 = csl::TensorSpan<T>(Y);
                while (out4.rank() < 4) out4.unsqueeze();
                out4.reshape(B, S_q, H, D_v);
                kernels::permute<T>(stream, out4, csl::TensorView<T>(context), { 0, 2, 1, 3 });
            }
        }

        std::size_t get_workspace_memory_in_bytes() const noexcept override { return scratch_mem_in_bytes; }

    private:
        csl::Stream stream;
        csl::cublas::Handle cublasHandle;
#ifdef OPENCV_DNN_CUDA_HAVE_CUDNN_GRAPH
        csl::cudnn::Handle cudnnHandle;
        csl::cudnn::SDPAGraph<T> sdpaGraph;
        bool use_cudnn_sdpa = false;
#endif
        SDPAConfiguration config;
        std::array<std::int64_t, 4> bias_step = {0, 0, 0, 0};
        bool direct_output = false;
        std::size_t q_tile = 256;
        std::size_t scratch_mem_in_bytes = 0;
    };

}}} /* namespace cv::dnn::cuda4dnn */

#undef OPENCV_DNN_CUDA_HAVE_CUDNN_GRAPH

#endif /* OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_SDPA_HPP */
