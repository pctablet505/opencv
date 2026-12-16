// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "../precomp.hpp"
#include "../net_impl.hpp"
#include "../op_cuda.hpp"
#include "cpu_kernels/mlas_gemm.hpp"
#include "cpu_kernels/flash_attention.hpp"

#ifdef HAVE_CUDA
#include "../cuda4dnn/primitives/sdpa.hpp"
#endif

namespace cv { namespace dnn {

// Scaled-Dot-Product Attention on pre-projected Q, K^T, V. Fuses
// QK^T -> [scale] -> softmax -> ·V -> Transpose -> Reshape into one
// flash attention call. Used by the SR-attention fusion pass.
class SDPALayerImpl CV_FINAL : public SDPALayer {
public:
    SDPALayerImpl(const LayerParams &params) {
        setParamsFrom(params);
        scale = params.get<float>("scale", 1.f);
        k_transposed = params.get<bool>("k_transposed", true);
        output_layout = params.get<int>("output_layout", 0);
    }

    virtual bool supportBackend(int backendId) CV_OVERRIDE {
#ifdef HAVE_CUDA
        if (backendId == DNN_BACKEND_CUDA) {
            Net::Impl* netimpl_ = getNetImpl(this);
            if (!netimpl_ || (this->inputs.size() != 3 && this->inputs.size() != 4) || this->outputs.size() != 1)
                return false;
            for (const Arg& a : this->inputs) {
                const int t = netimpl_->argData(a).type;
                if (t >= 0 && t != CV_32F)
                    return false;
            }
            return true;
        }
#endif
        return backendId == DNN_BACKEND_OPENCV;
    }

#ifdef HAVE_CUDA
    Ptr<BackendNode> initCUDA(void* context_,
                              InputArrayOfArrays inputs_arr,
                              InputArrayOfArrays) CV_OVERRIDE
    {
        auto context = reinterpret_cast<cuda4dnn::csl::CSLContext*>(context_);
        const MatShape q = inputs_arr.shape(0), v = inputs_arr.shape(2);
        cuda4dnn::SDPAConfiguration cfg;
        cfg.batch_size = static_cast<size_t>(q[0]);
        cfg.num_heads = static_cast<size_t>(q[1]);
        cfg.seq_len_q = static_cast<size_t>(q[2]);
        cfg.seq_len_kv = static_cast<size_t>(v[2]);
        cfg.head_dim_qk = static_cast<size_t>(q[3]);
        cfg.head_dim_v = static_cast<size_t>(v[3]);
        cfg.scale = (scale > 0.f) ? (1.f / scale) : 1.f;
        cfg.k_transposed = k_transposed;
        cfg.output_layout = output_layout;
        if (inputs_arr.total(-1) >= 4) {
            const MatShape bs = inputs_arr.shape(3);
            cfg.has_bias = true;
            for (int d = 0; d < 4; ++d) {
                const int src_d = bs.dims - 4 + d;
                cfg.bias_dims[d] = (src_d >= 0) ? static_cast<size_t>(bs[src_d]) : 1u;
            }
        }
        return make_cuda_node<cuda4dnn::SDPAOp>(preferableTarget, std::move(context->stream),
                                                std::move(context->cublas_handle),
                                                std::move(context->cudnn_handle), cfg);
    }
#endif

    virtual bool getMemoryShapes(const std::vector<MatShape> &inputs,
                                 const int requiredOutputs,
                                 std::vector<MatShape> &outputs,
                                 std::vector<MatShape> &internals) const CV_OVERRIDE {
        CV_Check(inputs.size(), inputs.size() == 3u || inputs.size() == 4u, "DNN/SDPA: expects Q, K, V [, bias]");
        const auto &q = inputs[0];   // (B, H, S_q,  D)
        const auto &k = inputs[1];   // (B, H, D, S_kv) if k_transposed else (B, H, S_kv, D)
        const auto &v = inputs[2];   // (B, H, S_kv, D_v)
        CV_CheckEQ(q.dims, 4, "DNN/SDPA: Q must be 4D");
        CV_CheckEQ(k.dims, 4, "DNN/SDPA: K must be 4D");
        CV_CheckEQ(v.dims, 4, "DNN/SDPA: V must be 4D");
        const int B  = q[0], H = q[1], S_q = q[2], D = q[3];
        const int S_kv = v[2], D_v = v[3];
        CV_CheckEQ(k[0], B, "DNN/SDPA: K batch");
        CV_CheckEQ(k[1], H, "DNN/SDPA: K heads");
        if (k_transposed) {
            CV_CheckEQ(k[2], D,    "DNN/SDPA: K^T inner dim must equal Q's head_dim");
            CV_CheckEQ(k[3], S_kv, "DNN/SDPA: K^T outer dim must equal V's seq len");
        } else {
            CV_CheckEQ(k[2], S_kv, "DNN/SDPA: K seq len must equal V's seq len");
            CV_CheckEQ(k[3], D,    "DNN/SDPA: K head_dim must equal Q's head_dim");
        }
        CV_CheckEQ(v[0], B, "DNN/SDPA: V batch");
        CV_CheckEQ(v[1], H, "DNN/SDPA: V heads");
        if (inputs.size() == 4u) {
            const auto &bs = inputs[3];
            CV_Check(bs.dims, bs.dims >= 1 && bs.dims <= 4, "DNN/SDPA: bias rank must be 1..4");
            const int target[4] = {B, H, S_q, S_kv};
            for (int d = 0; d < bs.dims; ++d) {
                const int td = target[4 - bs.dims + d];
                CV_Check(bs[d], bs[d] == 1 || bs[d] == td, "DNN/SDPA: bias shape not broadcastable to [B,H,Sq,Skv]");
            }
        }

        if (output_layout == 1)
            outputs.assign(1, MatShape{B, H, S_q, D_v});
        else if (output_layout == 2)
            outputs.assign(1, MatShape{B, S_q, H, D_v});
        else if (output_layout == 3)
            outputs.assign(1, MatShape{S_q, B, H, D_v});
        else
            outputs.assign(1, MatShape{B, S_q, H * D_v});

        internals.clear();
        if (k_transposed && inputs.size() == 3u && (output_layout == 0 || output_layout == 2) &&
            mlasAvailable() && !flashAttentionEnabled())
            internals.push_back(MatShape{B * H * S_kv * D});
        return false;
    }

    virtual int64 getFLOPS(const std::vector<MatShape> &inputs,
                           const std::vector<MatShape> &outputs) const CV_OVERRIDE {
        const auto &q = inputs[0];
        const auto &v = inputs[2];
        const int64 B = q[0], H = q[1], S_q = q[2], D = q[3];
        const int64 S_kv = v[2], D_v = v[3];
        return B * H * (CV_BIG_INT(2) * S_q * S_kv * D + 4 * S_q * S_kv
                        + CV_BIG_INT(2) * S_q * S_kv * D_v);
    }

    void forward(InputArrayOfArrays inputs_arr,
                 OutputArrayOfArrays outputs_arr,
                 OutputArrayOfArrays internals_arr) CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(name, "name", name.c_str());

        if (inputs_arr.depth() == CV_16F) {
            forward_fallback(inputs_arr, outputs_arr, internals_arr);
            return;
        }

        std::vector<Mat> inputs, outputs, internals;
        inputs_arr.getMatVector(inputs);
        outputs_arr.getMatVector(outputs);
        internals_arr.getMatVector(internals);

        const Mat& Q  = inputs[0];   // (B, H, S_q,  D)
        const Mat& Ki = inputs[1];   // (B, H, D, S_kv) or (B, H, S_kv, D)
        const Mat& V  = inputs[2];   // (B, H, S_kv, D_v)
        Mat&       Y  = outputs[0];

        const int B   = Q.size[0];
        const int H   = Q.size[1];
        const int S_q = Q.size[2];
        const int D   = Q.size[3];
        const int S_kv = V.size[2];
        const int D_v  = V.size[3];

        const float* mask_ptr = nullptr;
        size_t mask_steps[4] = {0, 0, 0, 0};
        Mat mask_contig;
        if (inputs.size() >= 4u) {
            mask_contig = inputs[3].isContinuous() ? inputs[3] : inputs[3].clone();
            mask_ptr = mask_contig.ptr<float>();
            size_t dims4[4] = {1, 1, 1, 1};
            for (int d = 0; d < mask_contig.dims; ++d)
                dims4[4 - mask_contig.dims + d] = (size_t)mask_contig.size[d];
            size_t run = 1;
            for (int d = 3; d >= 0; --d) {
                mask_steps[d] = (dims4[d] == 1) ? 0 : run;
                run *= dims4[d];
            }
        }

        const bool direct_bshd = (output_layout == 0 || output_layout == 2 || (output_layout == 3 && B == 1));
        Mat bshd_buf;
        float* dst_bshd = nullptr;
        if (direct_bshd) {
            dst_bshd = Y.ptr<float>();
        } else {
            bshd_buf.create(MatShape{B, S_q, H, D_v}, CV_32F);
            dst_bshd = bshd_buf.ptr<float>();
        }

        const int q_block  = std::min(256, S_q);
        const int kv_block = std::min(256, S_kv);
        const int threads  = std::max(1, cv::getNumThreads());
        const float effective_scale = (scale > 0.f) ? (1.f / scale) : 1.f;
        const size_t per_thread =
            mlasFlashAttentionBufferBytesPerThread(q_block, kv_block, D_v);

        bool done = false;
        if (!mask_ptr && mlasAvailable() && per_thread > 0) {
            const float* k_ptr = nullptr;
            if (!k_transposed) {
                k_ptr = Ki.ptr<const float>();
            } else if (!internals.empty()) {
                Mat &K = internals[0];
                const float* kT_data = Ki.ptr<const float>();
                float*       k_data  = K.ptr<float>();
                const size_t kT_bhd_stride = (size_t)D * S_kv;
                const size_t k_bhd_stride  = (size_t)S_kv * D;
                cv::parallel_for_(cv::Range(0, B * H), [&](const cv::Range& r) {
                    for (int bh = r.start; bh < r.end; bh++) {
                        const float* src = kT_data + (size_t)bh * kT_bhd_stride;
                        float*       dst = k_data  + (size_t)bh * k_bhd_stride;
                        for (int s = 0; s < S_kv; s++)
                            for (int d = 0; d < D; d++)
                                dst[(size_t)s * D + d] = src[(size_t)d * S_kv + s];
                    }
                });
                k_ptr = K.ptr<float>();
            }
            if (k_ptr) {
                flash_scratch.resize((size_t)threads * per_thread);
                done = mlasFlashAttention(Q.ptr<float>(), k_ptr, V.ptr<float>(),
                                          dst_bshd, B, H, S_q, S_kv, D, D_v, effective_scale,
                                          q_block, kv_block, flash_scratch.data(), threads);
            }
        }

        if (!done) {
            flashAttention(Q.ptr<float>(), Ki.ptr<float>(), V.ptr<float>(), dst_bshd,
                           B, H, S_q, S_kv, D, D_v, effective_scale,
                           mask_ptr, mask_ptr ? mask_steps : nullptr, k_transposed);
        }

        if (!direct_bshd) {
            float* y_ptr = Y.ptr<float>();
            if (output_layout == 1) {
                // [B, S_q, H, D_v] -> [B, H, S_q, D_v]
                for (int b = 0; b < B; ++b)
                    for (int s = 0; s < S_q; ++s)
                        for (int h = 0; h < H; ++h)
                            std::memcpy(y_ptr + (((size_t)b * H + h) * S_q + s) * D_v,
                                        dst_bshd + (((size_t)b * S_q + s) * H + h) * D_v,
                                        (size_t)D_v * sizeof(float));
            } else if (output_layout == 3) {
                // [B, S_q, H, D_v] -> [S_q, B, H, D_v]
                const size_t hd = (size_t)H * D_v;
                for (int b = 0; b < B; ++b)
                    for (int s = 0; s < S_q; ++s)
                        std::memcpy(y_ptr + ((size_t)s * B + b) * hd,
                                    dst_bshd + ((size_t)b * S_q + s) * hd,
                                    hd * sizeof(float));
            }
        }
    }

private:
    float scale;
    bool k_transposed = true;
    int output_layout = 0;
    std::vector<unsigned char> flash_scratch;
};

Ptr<SDPALayer> SDPALayer::create(const LayerParams &params) {
    return makePtr<SDPALayerImpl>(params);
}

}} // cv::dnn
