// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// spark-m5nano: Native SM121 (DGX Spark GB10, sm_121a) CUDA Custom Ops for vLLM
//   1. m5nano_sm121::moe_mxfp4_forward       (Non-gated MXFP4 x MXFP8 Clamped-ReLU^2 Routed MoE, 100% CUDA-Graph safe)
//   2. m5nano_sm121::cake_gdp_mtp            (Fused 1-launch Register-Resident J=3 Gated DeltaProduct Decode / MTP / CopyVerify)
//   3. m5nano_sm121::gdp_prefill_in_pool     (96-CTA x 4-Warp 16-Token SMEM-Batched Register-Resident GDP Prefill in Pool)
//   4. m5nano_sm121::sparse_mqa_fp8_decode   (Double-Buffered cp.async Split-K 528B fp8_ds_mla Sparse-MQA Decode/Verify)
//   5. m5nano_sm121::lm_head_exact_screen_*  (Certified Lossless 6-Bit Planar Upper-Bound Screen + Exact BF16 Argmax, KL=0)
//   6. m5nano_sm121::mxfp8_small_m_gemv      (M <= 8 Launch-Free Inline-Quant & Swizzled-QA MXFP8 GEMV)
//   7. m5nano_sm121::dsa_indexer_score_4h_*  (4-Head SM121 FP8 TC ReLU Indexer + 36 MiB Static Sub-Chunk Buffer)
//   8. m5nano_sm121::bf16_small_m_gemv       (M <= 8 Streaming BF16 GEMV + Fused RMSNorm / Gated-RMSNorm Prologues)
//   9. m5nano_sm121::bf16_dual_gemv          (M <= 8 Single-Launch Dual-Matrix BF16 GEMV for Router+DownProj)
//  10. m5nano_sm121::sparse_mqa_fp8_prefill  (Multi-Token Zero-Waste m16n8k16 Permuted-V^T 528B fp8_ds_mla Sparse-MQA Prefill)
//  11. m5nano_sm121::gdp_conv_wy_prefill_in_pool (7-Warp Fused Sliding CausalConv1d(K=4)+SiLU + WY Schur Prefill + Boundary Snapshots)

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <torch/types.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <type_traits>
#include <unordered_map>

namespace spark_m5nano {
namespace {

#define M5_DEVICE __device__ __forceinline__
#define M5_HD __host__ __device__ __forceinline__

constexpr uint32_t kMoeDecodeMaxTokens = 32U;
constexpr uint32_t kMoeTiledDecodeMaxTokens = 128U;
constexpr uint32_t kMoeTiledTileM = 16U;
constexpr uint32_t kMoeMaxExperts = 2048U;
constexpr uint32_t kMoeMaxTopK = 32U;
constexpr uint32_t kMoeMaxCsrBatches = 8U;

inline bool moe_hybrid_csr_enabled() noexcept {
    const char* env = std::getenv("SPARK_M5_MOE_HYBRID_CSR");
    if (env == nullptr || env[0] == '\0') return true;
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 ||
        std::strcmp(env, "OFF") == 0 || std::strcmp(env, "false") == 0 ||
        std::strcmp(env, "False") == 0) {
        return false;
    }
    return true;
}

inline bool moe_tma_prefill_enabled() noexcept {
    const char* env = std::getenv("SPARK_M5_MOE_TMA_PREFILL");
    if (env == nullptr || env[0] == '\0') return true;
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 ||
        std::strcmp(env, "OFF") == 0 || std::strcmp(env, "false") == 0 ||
        std::strcmp(env, "False") == 0) {
        return false;
    }
    return true;
}

inline uint32_t moe_tma_min_m() noexcept {
    const char* env = std::getenv("SPARK_M5_MOE_TMA_MIN_M");
    if (env == nullptr || env[0] == '\0') return kMoeTiledDecodeMaxTokens + 1U;
    const long v = std::strtol(env, nullptr, 10);
    if (v <= 33L) return 33U;
    if (v >= 8448L) return 8448U;
    return static_cast<uint32_t>(v);
}

inline bool moe_tma_router_order_enabled() noexcept {
    const char* env = std::getenv("SPARK_M5_MOE_TMA_ROUTER_ORDER");
    if (env == nullptr || env[0] == '\0') return true;
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 ||
        std::strcmp(env, "OFF") == 0 || std::strcmp(env, "false") == 0 ||
        std::strcmp(env, "False") == 0) {
        return false;
    }
    return true;
}

inline uint32_t moe_tma_router_max_m() noexcept {
    const char* env = std::getenv("SPARK_M5_MOE_TMA_ROUTER_MAX_M");
    if (env == nullptr || env[0] == '\0') return 1536U;
    const long v = std::strtol(env, nullptr, 10);
    if (v <= 0L) return 0U;
    if (v >= 16896L) return 16896U;
    return static_cast<uint32_t>(v);
}

inline uint32_t moe_tma_router_slice_cap() noexcept {
    const char* env = std::getenv("SPARK_M5_MOE_TMA_ROUTER_SLICE_CAP");
    if (env == nullptr || env[0] == '\0') return 8448U;
    const long v = std::strtol(env, nullptr, 10);
    if (v <= 256L) return 256U;
    if (v >= 8448L) return 8448U;
    return static_cast<uint32_t>(v);
}

inline bool moe_descending_csr_enabled() noexcept {
    static const bool enabled = []() noexcept {
        const char* env = std::getenv("SPARK_M5_MOE_DESCENDING_CSR");
        if (env == nullptr || env[0] == '\0') return true;
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 ||
            std::strcmp(env, "OFF") == 0 || std::strcmp(env, "false") == 0 ||
            std::strcmp(env, "False") == 0) {
            return false;
        }
        return true;
    }();
    return enabled;
}

inline uint32_t moe_csr_batches() noexcept {
    const char* env = std::getenv("SPARK_M5_MOE_CSR_BATCHES");
    if (env == nullptr || env[0] == '\0') return 1U;
    const long v = std::strtol(env, nullptr, 10);
    if (v <= 1L) return 1U;
    if (v >= static_cast<long>(kMoeMaxCsrBatches)) return kMoeMaxCsrBatches;
    return static_cast<uint32_t>(v);
}

inline bool moe_sparse_m8_enabled() noexcept {
    const char* env = std::getenv("SPARK_M5_MOE_SPARSE_M8");
    if (env == nullptr || env[0] == '\0') return true;
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 ||
        std::strcmp(env, "OFF") == 0 || std::strcmp(env, "false") == 0 ||
        std::strcmp(env, "False") == 0) {
        return false;
    }
    return true;
}

inline uint32_t moe_tiled_max_m() noexcept {
    const char* env = std::getenv("SPARK_M5_MOE_TILED_MAX_M");
    if (env == nullptr || env[0] == '\0') return kMoeTiledDecodeMaxTokens;
    const long v = std::strtol(env, nullptr, 10);
    if (v <= 8L) return 8U;
    if (v >= static_cast<long>(kMoeTiledDecodeMaxTokens)) return kMoeTiledDecodeMaxTokens;
    return static_cast<uint32_t>(v);
}

inline uint32_t moe_tile8_max_m() noexcept {
    const char* env = std::getenv("SPARK_M5_MOE_TILE8_MAX_M");
    if (env == nullptr || env[0] == '\0') return 48U;
    const long v = std::strtol(env, nullptr, 10);
    if (v <= 8L) return 8U;
    if (v >= static_cast<long>(kMoeTiledDecodeMaxTokens)) return kMoeTiledDecodeMaxTokens;
    return static_cast<uint32_t>(v);
}

inline uint32_t moe_sparse_prefill_max_rows() noexcept {
    const char* env = std::getenv("SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS");
    if (env == nullptr || env[0] == '\0') return 0U;
    const long v = std::strtol(env, nullptr, 10);
    if (v <= 0L) return 0U;
    if (v >= 8L) return 8U;
    return static_cast<uint32_t>(v);
}

inline bool dsa_indexer_4h_bm64_enabled() noexcept {
    const char* env = std::getenv("SPARK_M5_INDEXER_4H_BM64");
    if (env == nullptr || env[0] == '\0') return true;
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 ||
        std::strcmp(env, "OFF") == 0 || std::strcmp(env, "false") == 0 ||
        std::strcmp(env, "False") == 0) {
        return false;
    }
    return true;
}

M5_DEVICE float bf16_u16_to_f32(uint16_t b) noexcept {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

M5_DEVICE uint16_t f32_to_bf16_u16(float v) noexcept {
    const uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040U);
    }
    const uint32_t lsb = (bits >> 16) & 1U;
    return static_cast<uint16_t>((bits + 0x00007FFFU + lsb) >> 16);
}

M5_DEVICE uint8_t f32_to_fp8_e4m3_rtne(float x) noexcept {
    const uint32_t bits = __float_as_uint(x);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80U);
    const uint32_t abs_bits = bits & 0x7FFFFFFFU;
    if (abs_bits > 0x7F800000U) {
        return static_cast<uint8_t>(sign | 0x7FU);
    }
    const float ax = __uint_as_float(abs_bits);
    if (ax >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7EU);
    }
    if (ax < (1.0f / 64.0f)) {
        const float scaled = ax * 512.0f;
        int idx = static_cast<int>(scaled);
        const float frac = scaled - static_cast<float>(idx);
        if (frac > 0.5f || (frac == 0.5f && ((idx & 1) != 0))) {
            ++idx;
        }
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(idx));
    }
    const int f32_exp = static_cast<int>((abs_bits >> 23) & 0xFFU) - 127;
    const int e4 = f32_exp + 7;
    const uint32_t mant23 = abs_bits & 0x7FFFFFU;
    uint32_t m3 = mant23 >> 20;
    const uint32_t rem = mant23 & 0xFFFFFU;
    if (rem > 0x80000U || (rem == 0x80000U && ((m3 & 1U) != 0U))) {
        ++m3;
        if (m3 == 8U) {
            m3 = 0U;
            const int e4_next = e4 + 1;
            if (e4_next > 15 || (e4_next == 15 && m3 >= 7U)) {
                return static_cast<uint8_t>(sign | 0x7EU);
            }
            return static_cast<uint8_t>(sign | static_cast<uint8_t>((e4_next << 3) | m3));
        }
    }
    if (e4 == 15 && m3 >= 7U) {
        return static_cast<uint8_t>(sign | 0x7EU);
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>((e4 << 3) | m3));
}

M5_DEVICE void warp_quantize_lane_mxfp8(
    float val,
    uint8_t* dst_fp8_32,
    uint8_t* dst_ue8m0,
    uint32_t lane
) noexcept {
    float amax = fabsf(val);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));

    const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
    const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFFU);
    const uint32_t mantissa = bits & 0x7FFFFFU;
    const int32_t round_up =
        ((mantissa != 0U) && ((exponent != 0) || (mantissa > 0x400000U))) ? 1 : 0;
    const int32_t e8m0 = (exponent + round_up < 254) ? (exponent + round_up) : 254;
    const float inv_scale =
        (e8m0 == 0) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254 - e8m0) << 23);

    float q = val * inv_scale;
    if (q > 448.0f) q = 448.0f;
    if (q < -448.0f) q = -448.0f;
    dst_fp8_32[lane] = f32_to_fp8_e4m3_rtne(q);
    if (lane == 0U) {
        *dst_ue8m0 = static_cast<uint8_t>(e8m0);
    }
}

M5_DEVICE void warp_quantize_lane_mxfp8_cs(
    float val,
    uint8_t* dst_fp8_32,
    uint8_t* dst_ue8m0,
    uint32_t lane
) noexcept {
    float amax = fabsf(val);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));

    const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
    const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFFU);
    const uint32_t mantissa = bits & 0x7FFFFFU;
    const int32_t round_up =
        ((mantissa != 0U) && ((exponent != 0) || (mantissa > 0x400000U))) ? 1 : 0;
    const int32_t e8m0 = (exponent + round_up < 254) ? (exponent + round_up) : 254;
    const float inv_scale =
        (e8m0 == 0) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254 - e8m0) << 23);

    float q = val * inv_scale;
    if (q > 448.0f) q = 448.0f;
    if (q < -448.0f) q = -448.0f;
    const uint32_t b0 = static_cast<uint32_t>(f32_to_fp8_e4m3_rtne(q));
    uint32_t pack4 = b0 | (__shfl_down_sync(0xFFFFFFFFU, b0, 1) << 8);
    pack4 |= (__shfl_down_sync(0xFFFFFFFFU, pack4, 2) << 16);
    if ((lane & 3U) == 0U) {
        uint8_t* ptr = dst_fp8_32 + lane;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if ((reinterpret_cast<uintptr_t>(ptr) & 3ULL) == 0ULL) {
            asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(ptr), "r"(pack4) : "memory");
        } else {
            ptr[0] = static_cast<uint8_t>(pack4 & 0xFFU);
            ptr[1] = static_cast<uint8_t>((pack4 >> 8) & 0xFFU);
            ptr[2] = static_cast<uint8_t>((pack4 >> 16) & 0xFFU);
            ptr[3] = static_cast<uint8_t>((pack4 >> 24) & 0xFFU);
        }
#else
        *reinterpret_cast<uint32_t*>(ptr) = pack4;
#endif
    }
    if (lane == 0U) {
        *dst_ue8m0 = static_cast<uint8_t>(e8m0);
    }
}

// Exact ML5 MoE tanh-clamped squared ReLU with intermediate BF16 rounding point (moe.py::clamped_relu2)
// Uses hardware MUFU tanh.approx.f32 (22-bit mantissa accuracy -> 0-ULP after BF16 7-bit mantissa rounding!).
M5_DEVICE float moe_fast_tanh(float z) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(z));
    return r;
#else
    return tanhf(z);
#endif
}

M5_DEVICE float moe_clamped_relu2_f32(float x, float clamp_scale) noexcept {
    const float t = clamp_scale * moe_fast_tanh(x * (1.0f / clamp_scale));
    const float c_bf16 = bf16_u16_to_f32(f32_to_bf16_u16(t));
    const float r = (c_bf16 > 0.0f) ? c_bf16 : 0.0f;
    return bf16_u16_to_f32(f32_to_bf16_u16(r * r));
}

// CuTe 6D MMA physical scale index: physical shape [E, Rows/128, Blocks/4, 32, 4, 4]
M5_DEVICE size_t cute_mma_scale_index(
    uint32_t expert,
    uint32_t row,
    uint32_t block,
    uint32_t total_rows,
    uint32_t total_blocks
) noexcept {
    const size_t r128 = row >> 7;
    const size_t r4 = (row >> 5) & 3U;
    const size_t r32 = row & 31U;
    const size_t b4 = block >> 2;
    const size_t b_in = block & 3U;
    const size_t r_tiles = total_rows >> 7;
    const size_t b_tiles = total_blocks >> 2;
    return (((((static_cast<size_t>(expert) * r_tiles + r128) * b_tiles + b4) * 32ULL + r32) * 4ULL + r4) * 4ULL) + b_in;
}

M5_DEVICE uint32_t fetch_cute_ue8m0_x4(
    const uint8_t* scale_base,
    uint32_t e,
    uint32_t r,
    uint32_t b_aligned4,
    uint32_t rows,
    uint32_t blocks
) noexcept {
    const size_t off = cute_mma_scale_index(e, r, b_aligned4, rows, blocks);
    return *reinterpret_cast<const uint32_t*>(scale_base + off);
}

M5_DEVICE void moe_expand_e2m1x8_prmt(
    uint32_t w_lo32,
    uint32_t w_hi32,
    uint32_t tid,
    uint32_t& b0,
    uint32_t& b1
) noexcept {
    const uint32_t packed4 = __byte_perm(w_lo32, w_hi32, (tid & 1U) ? 0x7632U : 0x5410U);
    const uint32_t lo = (packed4 & 0x0F0F0F0FU) << 2;
    const uint32_t hi = (packed4 & 0xF0F0F0F0U) >> 2;
    b0 = __byte_perm(lo, hi, 0x5140U);
    b1 = __byte_perm(lo, hi, 0x7362U);
}

M5_DEVICE uint4 moe_ld_u4_cs(const void* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 r;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr)
    );
    return r;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

M5_DEVICE uint2 moe_ld_u2_cs(const void* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint2 r;
    asm volatile(
        "ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
        : "=r"(r.x), "=r"(r.y)
        : "l"(ptr)
    );
    return r;
#else
    return *reinterpret_cast<const uint2*>(ptr);
#endif
}

M5_DEVICE void moe_atomic_add_f32x2(float* addr, float v0, float v1) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "red.global.gpu.add.v2.f32 [%0], {%1, %2};\n"
        :
        : "l"(addr), "f"(v0), "f"(v1)
        : "memory"
    );
#else
    atomicAdd(addr, v0);
    atomicAdd(addr + 1, v1);
#endif
}

M5_DEVICE uint4 moe_ld_u4_l1na(const void* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 r;
    asm volatile(
        "ld.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr)
    );
    return r;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

M5_DEVICE uint32_t m5_ldg_l1na_u32(const uint32_t* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t r;
    asm volatile(
        "ld.global.L1::no_allocate.u32 %0, [%1];\n"
        : "=r"(r)
        : "l"(ptr)
    );
    return r;
#else
    return *ptr;
#endif
}

M5_DEVICE float m5_ue8m0_to_f32(uint8_t e8m0) noexcept {
    if (e8m0 == 0U) return __uint_as_float(0x00400000U); // 2^-127
    return __uint_as_float(static_cast<uint32_t>(e8m0) << 23);
}

M5_DEVICE float m5_e2m1_x2_to_f32(uint32_t nib) noexcept {
    const int32_t mag2 = static_cast<int32_t>((0xC8643210U >> ((nib & 7U) << 2U)) & 0xFU);
    return static_cast<float>((nib & 8U) ? -mag2 : mag2);
}

M5_DEVICE float m5_e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t sign = static_cast<uint32_t>(b & 0x80U) << 24;
    const uint32_t exp4 = (static_cast<uint32_t>(b) >> 3U) & 0xFU;
    const uint32_t mant3 = static_cast<uint32_t>(b) & 0x7U;
    if (exp4 == 0U) {
        if (mant3 == 0U) return __uint_as_float(sign);
        const float mag = static_cast<float>(mant3) * (1.0f / 512.0f);
        return (b & 0x80U) ? -mag : mag;
    }
    if (exp4 == 15U && mant3 == 7U) {
        return __uint_as_float(sign | 0x7FC00000U);
    }
    return __uint_as_float(sign | ((exp4 + 120U) << 23) | (mant3 << 20));
}

// ============================================================================
// PART 1: SM121 Non-Gated MXFP4 x MXFP8 Clamped-ReLU^2 Routed MoE Kernels
// ============================================================================

struct MoeCsrWorkTile {
    uint32_t eid;
    uint32_t csr_off;
    uint32_t cnt;
};

// Decode / Verify (M <= 16) single-CTA active-expert grouping + optional BF16->MXFP8 input quant
// Safely ignores negative / padded topk_ids (< 0 or >= num_experts).
template <typename IdT, bool kQuantizeBf16>
__global__ void sm121_moe_group_from_topk_kernel(
    const uint16_t* __restrict__ in_bf16,
    const IdT* __restrict__ topk_ids,
    uint32_t num_tokens,
    uint32_t latent_dim,
    uint32_t num_experts,
    uint32_t topk,
    uint8_t* __restrict__ out_lat_fp8,
    uint8_t* __restrict__ out_lat_scale,
    uint32_t* __restrict__ out_num_unique,
    uint32_t* __restrict__ out_unique_eids,
    uint32_t* __restrict__ out_group_cnt,
    uint32_t* __restrict__ out_group_tok,
    uint32_t* __restrict__ out_group_slot
) {
    __shared__ int16_t s_eid_to_u[kMoeMaxExperts];

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;

    for (uint32_t e = tid; e < num_experts; e += 256U) {
        s_eid_to_u[e] = -1;
    }

    if constexpr (kQuantizeBf16) {
        const uint32_t latent_blocks = latent_dim >> 5;
        const uint32_t total_b32 = num_tokens * latent_blocks;
        for (uint32_t blk_idx = wid; blk_idx < total_b32; blk_idx += 8U) {
            const size_t elem_idx = (static_cast<size_t>(blk_idx) << 5) + lane;
            const float val = bf16_u16_to_f32(in_bf16[elem_idx]);
            warp_quantize_lane_mxfp8(val, out_lat_fp8 + (static_cast<size_t>(blk_idx) << 5), out_lat_scale + blk_idx, lane);
        }
    }
    __syncthreads();

    if (tid == 0U) {
        uint32_t n_uniq = 0U;
        const uint32_t total_slots = num_tokens * topk;
        for (uint32_t slot = 0U; slot < total_slots; ++slot) {
            const int64_t raw_eid = static_cast<int64_t>(topk_ids[slot]);
            if (raw_eid < 0 || raw_eid >= static_cast<int64_t>(num_experts)) {
                continue;
            }
            const uint32_t eid = static_cast<uint32_t>(raw_eid);
            const int16_t u_idx = s_eid_to_u[eid];
            uint32_t found = static_cast<uint32_t>(u_idx);
            if (u_idx < 0) {
                found = n_uniq;
                s_eid_to_u[eid] = static_cast<int16_t>(n_uniq);
                out_unique_eids[n_uniq] = eid;
                out_group_cnt[n_uniq] = 0U;
                ++n_uniq;
            }
            const uint32_t g = out_group_cnt[found];
            out_group_tok[found * kMoeDecodeMaxTokens + g] = slot / topk;
            out_group_slot[found * kMoeDecodeMaxTokens + g] = slot;
            out_group_cnt[found] = g + 1U;
        }
        *out_num_unique = n_uniq;
    }
}

template <uint32_t kMaxSlots, bool kMultiPass = false>
__global__ void __launch_bounds__(256, 2) sm121_moe_tc_grouped_w1_kernel(
    const uint8_t* __restrict__ all_lat_fp8,
    const uint8_t* __restrict__ all_lat_scale,
    const uint32_t* __restrict__ num_unique_d,
    const uint32_t* __restrict__ unique_eids,
    const uint32_t* __restrict__ group_cnt,
    const uint32_t* __restrict__ group_tok,
    const uint32_t* __restrict__ group_slot,
    const uint8_t* __restrict__ experts_w1_mxfp4,
    const uint8_t* __restrict__ experts_w1_scale,
    uint32_t latent_dim,
    uint32_t local_expert_inter,
    float clamp_scale,
    uint8_t* __restrict__ out_inter_fp8,
    uint8_t* __restrict__ out_inter_scale
) {
    const uint32_t u = blockIdx.y;
    if (u >= *num_unique_d) return;

    constexpr uint32_t kWarps = 8U;
    __shared__ uint4 s_b[kWarps][8][5];
    __shared__ uint32_t s_bs[kWarps][8];
    __shared__ uint32_t s_gt[kMoeDecodeMaxTokens];
    __shared__ uint32_t s_gs[kMoeDecodeMaxTokens];
    __shared__ float s_epi[kMaxSlots][64];
    extern __shared__ uint8_t smem_a[];

    const uint32_t eid = unique_eids[u];
    const uint32_t cnt = group_cnt[u];
    const uint32_t latent_blocks = latent_dim >> 5;
    const uint32_t inter_blocks = local_expert_inter >> 5;
    const uint32_t packed_latent = latent_dim >> 1;
    const uint32_t k16 = latent_dim >> 4;
    const uint32_t cta_n0 = blockIdx.x * 64U;
    if (cta_n0 >= local_expert_inter) return;

    if (threadIdx.x < kMoeDecodeMaxTokens) {
        const bool ok = (threadIdx.x < cnt);
        s_gt[threadIdx.x] = ok ? group_tok[u * kMoeDecodeMaxTokens + threadIdx.x] : 0U;
        s_gs[threadIdx.x] = ok ? group_slot[u * kMoeDecodeMaxTokens + threadIdx.x] : 0U;
    }
    __syncthreads();

    uint8_t* s_a = smem_a;
    uint8_t* s_sa = smem_a + static_cast<size_t>(kMaxSlots) * latent_dim;

    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid = lane & 3U;
    const uint32_t n_base = cta_n0 + wid * 8U;

    const uint32_t r_sub = lane >> 2;
    const uint32_t c_u4 = lane & 3U;
    const uint32_t nr = n_base + r_sub;
    const uint8_t* w1_row =
        (nr < local_expert_inter)
            ? (experts_w1_mxfp4 + (static_cast<size_t>(eid) * local_expert_inter + nr) * packed_latent)
            : nullptr;
    const uint32_t sc_nr = n_base + lane;
    const uint32_t n_it4 = latent_blocks >> 2;
    const uint32_t num_m_passes =
        kMultiPass ? ((cnt > kMaxSlots) ? ((cnt + kMaxSlots - 1U) / kMaxSlots) : 1U) : 1U;

    for (uint32_t m_pass = 0U; m_pass < num_m_passes; ++m_pass) {
        const uint32_t slot_base = m_pass * kMaxSlots;
        const uint32_t pass_cnt = ((cnt - slot_base) < kMaxSlots) ? (cnt - slot_base) : kMaxSlots;

        for (uint32_t idx = threadIdx.x; idx < kMaxSlots * k16; idx += 256U) {
            const uint32_t r = idx / k16;
            const uint32_t c = idx % k16;
            reinterpret_cast<uint4*>(s_a)[idx] =
                (r < pass_cnt) ? reinterpret_cast<const uint4*>(all_lat_fp8 + static_cast<size_t>(s_gt[slot_base + r]) * latent_dim)[c]
                               : make_uint4(0U, 0U, 0U, 0U);
        }
        for (uint32_t idx = threadIdx.x; idx < kMaxSlots * latent_blocks; idx += 256U) {
            const uint32_t r = idx / latent_blocks;
            const uint32_t c = idx % latent_blocks;
            s_sa[idx] = (r < pass_cnt) ? all_lat_scale[static_cast<size_t>(s_gt[slot_base + r]) * latent_blocks + c] : 127U;
        }
        __syncthreads();

        uint4 pre = (n_it4 > 0U && w1_row != nullptr)
                        ? moe_ld_u4_l1na(reinterpret_cast<const uint4*>(w1_row) + c_u4)
                        : make_uint4(0U, 0U, 0U, 0U);
        uint32_t pre_sc = (n_it4 > 0U && lane < 8U && sc_nr < local_expert_inter)
                              ? fetch_cute_ue8m0_x4(experts_w1_scale, eid, sc_nr, 0U, local_expert_inter, latent_blocks)
                              : 0x7f7f7f7fU;

        uint32_t d[4] = {0U, 0U, 0U, 0U};

        if (n_base < local_expert_inter) {
            for (uint32_t it = 0U; it < n_it4; ++it) {
                s_b[wid][r_sub][c_u4] = pre;
                if (lane < 8U) s_bs[wid][lane] = pre_sc;
                __syncwarp();

                if (it + 1U < n_it4) {
                    const uint32_t next_blk = (it + 1U) << 2;
                    pre = (w1_row != nullptr)
                              ? moe_ld_u4_l1na(reinterpret_cast<const uint4*>(w1_row + (next_blk << 4)) + c_u4)
                              : make_uint4(0U, 0U, 0U, 0U);
                    if (lane < 8U && sc_nr < local_expert_inter) {
                        pre_sc = fetch_cute_ue8m0_x4(experts_w1_scale, eid, sc_nr, next_blk, local_expert_inter, latent_blocks);
                    }
                }

                const uint32_t blk = it << 2;
                const uint32_t sfb_w = (tid == 0U) ? s_bs[wid][gid] : 0x7f7f7f7fU;
                uint32_t sfa_w = 0x7f7f7f7fU;
                if (tid == 0U && gid < kMaxSlots) {
                    sfa_w = *reinterpret_cast<const uint32_t*>(s_sa + static_cast<size_t>(gid) * latent_blocks + blk);
                } else if (tid == 1U && gid + 8U < kMaxSlots) {
                    sfa_w = *reinterpret_cast<const uint32_t*>(s_sa + static_cast<size_t>(gid + 8U) * latent_blocks + blk);
                }

                #pragma unroll
                for (uint32_t s = 0U; s < 4U; ++s) {
                    const uint32_t cur_blk = blk + s;
                    const uint32_t k0 = (cur_blk << 5) + (tid << 2);
                    uint32_t a_reg[4];
                    a_reg[0] = (gid < kMaxSlots) ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid) * latent_dim + k0) : 0U;
                    a_reg[1] = (gid + 8U < kMaxSlots) ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid + 8U) * latent_dim + k0) : 0U;
                    a_reg[2] = (gid < kMaxSlots) ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid) * latent_dim + k0 + 16U) : 0U;
                    a_reg[3] = (gid + 8U < kMaxSlots) ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid + 8U) * latent_dim + k0 + 16U) : 0U;

                    const uint4 bv = s_b[wid][gid][s];
                    const uint32_t w_lo32 = (tid & 2U) ? bv.y : bv.x;
                    const uint32_t w_hi32 = (tid & 2U) ? bv.w : bv.z;
                    uint32_t b0 = 0U, b1 = 0U;
                    moe_expand_e2m1x8_prmt(w_lo32, w_hi32, tid, b0, b1);
                    const uint16_t bid = static_cast<uint16_t>(s);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%12, 0}, %11, {%12, 0};\n"
                        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                        : "r"(a_reg[0]), "r"(a_reg[1]), "r"(a_reg[2]), "r"(a_reg[3]),
                          "r"(b0), "r"(b1), "r"(sfa_w), "r"(sfb_w), "h"(bid)
                    );
#endif
                }
                __syncwarp();
            }
        }

        const uint32_t col_in64 = wid * 8U + (tid << 1);
        if (gid < kMaxSlots) {
            s_epi[gid][col_in64 + 0U] =
                (gid < pass_cnt && (cta_n0 + col_in64 + 0U) < local_expert_inter)
                    ? moe_clamped_relu2_f32(__uint_as_float(d[0]), clamp_scale)
                    : 0.0f;
            s_epi[gid][col_in64 + 1U] =
                (gid < pass_cnt && (cta_n0 + col_in64 + 1U) < local_expert_inter)
                    ? moe_clamped_relu2_f32(__uint_as_float(d[1]), clamp_scale)
                    : 0.0f;
        }
        if (gid + 8U < kMaxSlots) {
            s_epi[gid + 8U][col_in64 + 0U] =
                ((gid + 8U) < pass_cnt && (cta_n0 + col_in64 + 0U) < local_expert_inter)
                    ? moe_clamped_relu2_f32(__uint_as_float(d[2]), clamp_scale)
                    : 0.0f;
            s_epi[gid + 8U][col_in64 + 1U] =
                ((gid + 8U) < pass_cnt && (cta_n0 + col_in64 + 1U) < local_expert_inter)
                    ? moe_clamped_relu2_f32(__uint_as_float(d[3]), clamp_scale)
                    : 0.0f;
        }
        __syncthreads();

        for (uint32_t q_idx = wid; q_idx < pass_cnt * 2U; q_idx += kWarps) {
            const uint32_t r = q_idx >> 1;
            const uint32_t half_blk = q_idx & 1U;
            const uint32_t col_glob = cta_n0 + (half_blk << 5);
            if (col_glob < local_expert_inter) {
                const size_t slot = static_cast<size_t>(s_gs[slot_base + r]);
                warp_quantize_lane_mxfp8(
                    s_epi[r][(half_blk << 5) + lane],
                    out_inter_fp8 + slot * local_expert_inter + col_glob,
                    out_inter_scale + slot * inter_blocks + (col_glob >> 5),
                    lane
                );
            }
        }
        if (m_pass + 1U < num_m_passes) {
            __syncthreads();
        }
    }
}

template <uint32_t kMaxSlots, bool kMultiPass = false>
__global__ void __launch_bounds__(128, 2) sm121_moe_tc_grouped_w2_kernel(
    const uint8_t* __restrict__ all_inter_fp8,
    const uint8_t* __restrict__ all_inter_scale,
    const uint32_t* __restrict__ num_unique_d,
    const uint32_t* __restrict__ unique_eids,
    const uint32_t* __restrict__ group_cnt,
    const uint32_t* __restrict__ group_slot,
    const uint8_t* __restrict__ experts_w2_mxfp4,
    const uint8_t* __restrict__ experts_w2_scale,
    uint32_t latent_dim,
    uint32_t local_expert_inter,
    float* __restrict__ out_slot_w2
) {
    const uint32_t u = blockIdx.y;
    if (u >= *num_unique_d) return;

    constexpr uint32_t kWarps = 4U;
    __shared__ uint4 s_b[kWarps][8][5];
    __shared__ uint32_t s_bs[kWarps][8];
    __shared__ uint32_t s_gs[kMoeDecodeMaxTokens];
    extern __shared__ uint8_t smem_a[];

    const uint32_t eid = unique_eids[u];
    const uint32_t cnt = group_cnt[u];
    const uint32_t inter_blocks = local_expert_inter >> 5;
    const uint32_t packed_inter = local_expert_inter >> 1;
    const uint32_t k16 = local_expert_inter >> 4;

    if (threadIdx.x < kMoeDecodeMaxTokens) {
        s_gs[threadIdx.x] = (threadIdx.x < cnt) ? group_slot[u * kMoeDecodeMaxTokens + threadIdx.x] : 0U;
    }
    __syncthreads();

    uint8_t* s_a = smem_a;
    uint8_t* s_sa = smem_a + static_cast<size_t>(kMaxSlots) * local_expert_inter;

    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid = lane & 3U;
    const uint32_t n_base = (blockIdx.x * kWarps + wid) * 8U;

    const uint32_t r_sub = lane >> 2;
    const uint32_t c_u4 = lane & 3U;
    const uint32_t nr = n_base + r_sub;
    const uint8_t* w2_row =
        (n_base < latent_dim && nr < latent_dim)
            ? (experts_w2_mxfp4 + (static_cast<size_t>(eid) * latent_dim + nr) * packed_inter)
            : nullptr;
    const uint32_t sc_nr = n_base + lane;
    const uint32_t n_it4 = inter_blocks >> 2;
    const uint32_t num_m_passes =
        kMultiPass ? ((cnt > kMaxSlots) ? ((cnt + kMaxSlots - 1U) / kMaxSlots) : 1U) : 1U;

    for (uint32_t m_pass = 0U; m_pass < num_m_passes; ++m_pass) {
        const uint32_t slot_base = m_pass * kMaxSlots;
        const uint32_t pass_cnt = ((cnt - slot_base) < kMaxSlots) ? (cnt - slot_base) : kMaxSlots;

        for (uint32_t idx = threadIdx.x; idx < kMaxSlots * k16; idx += 128U) {
            const uint32_t r = idx / k16;
            const uint32_t c = idx % k16;
            reinterpret_cast<uint4*>(s_a)[idx] =
                (r < pass_cnt) ? reinterpret_cast<const uint4*>(all_inter_fp8 + static_cast<size_t>(s_gs[slot_base + r]) * local_expert_inter)[c]
                               : make_uint4(0U, 0U, 0U, 0U);
        }
        for (uint32_t idx = threadIdx.x; idx < kMaxSlots * inter_blocks; idx += 128U) {
            const uint32_t r = idx / inter_blocks;
            const uint32_t c = idx % inter_blocks;
            s_sa[idx] = (r < pass_cnt) ? all_inter_scale[static_cast<size_t>(s_gs[slot_base + r]) * inter_blocks + c] : 127U;
        }
        __syncthreads();

        if (n_base < latent_dim) {
            uint4 pre = (n_it4 > 0U && w2_row != nullptr)
                            ? moe_ld_u4_l1na(reinterpret_cast<const uint4*>(w2_row) + c_u4)
                            : make_uint4(0U, 0U, 0U, 0U);
            uint32_t pre_sc = (n_it4 > 0U && lane < 8U && sc_nr < latent_dim)
                                  ? fetch_cute_ue8m0_x4(experts_w2_scale, eid, sc_nr, 0U, latent_dim, inter_blocks)
                                  : 0x7f7f7f7fU;

            uint32_t d[4] = {0U, 0U, 0U, 0U};

            for (uint32_t it = 0U; it < n_it4; ++it) {
                s_b[wid][r_sub][c_u4] = pre;
                if (lane < 8U) s_bs[wid][lane] = pre_sc;
                __syncwarp();

                if (it + 1U < n_it4) {
                    const uint32_t next_blk = (it + 1U) << 2;
                    pre = (w2_row != nullptr)
                              ? moe_ld_u4_l1na(reinterpret_cast<const uint4*>(w2_row + (next_blk << 4)) + c_u4)
                              : make_uint4(0U, 0U, 0U, 0U);
                    if (lane < 8U && sc_nr < latent_dim) {
                        pre_sc = fetch_cute_ue8m0_x4(experts_w2_scale, eid, sc_nr, next_blk, latent_dim, inter_blocks);
                    }
                }

                const uint32_t blk = it << 2;
                const uint32_t sfb_w = (tid == 0U) ? s_bs[wid][gid] : 0x7f7f7f7fU;
                uint32_t sfa_w = 0x7f7f7f7fU;
                if (tid == 0U && gid < kMaxSlots) {
                    sfa_w = *reinterpret_cast<const uint32_t*>(s_sa + static_cast<size_t>(gid) * inter_blocks + blk);
                } else if (tid == 1U && gid + 8U < kMaxSlots) {
                    sfa_w = *reinterpret_cast<const uint32_t*>(s_sa + static_cast<size_t>(gid + 8U) * inter_blocks + blk);
                }

                #pragma unroll
                for (uint32_t s = 0U; s < 4U; ++s) {
                    const uint32_t cur_blk = blk + s;
                    const uint32_t k0 = (cur_blk << 5) + (tid << 2);
                    uint32_t a_reg[4];
                    a_reg[0] = (gid < kMaxSlots) ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid) * local_expert_inter + k0) : 0U;
                    a_reg[1] = (gid + 8U < kMaxSlots) ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid + 8U) * local_expert_inter + k0) : 0U;
                    a_reg[2] = (gid < kMaxSlots) ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid) * local_expert_inter + k0 + 16U) : 0U;
                    a_reg[3] = (gid + 8U < kMaxSlots) ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid + 8U) * local_expert_inter + k0 + 16U) : 0U;

                    const uint4 bv = s_b[wid][gid][s];
                    const uint32_t w_lo32 = (tid & 2U) ? bv.y : bv.x;
                    const uint32_t w_hi32 = (tid & 2U) ? bv.w : bv.z;
                    uint32_t b0 = 0U, b1 = 0U;
                    moe_expand_e2m1x8_prmt(w_lo32, w_hi32, tid, b0, b1);
                    const uint16_t bid = static_cast<uint16_t>(s);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%12, 0}, %11, {%12, 0};\n"
                        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                        : "r"(a_reg[0]), "r"(a_reg[1]), "r"(a_reg[2]), "r"(a_reg[3]),
                          "r"(b0), "r"(b1), "r"(sfa_w), "r"(sfb_w), "h"(bid)
                    );
#endif
                }
                __syncwarp();
            }

            const uint32_t c0 = n_base + (tid << 1);
            const uint32_t c1 = c0 + 1U;
            if (gid < pass_cnt) {
                const size_t slot_off = static_cast<size_t>(s_gs[slot_base + gid]) * latent_dim;
                if (c0 < latent_dim) out_slot_w2[slot_off + c0] = __uint_as_float(d[0]);
                if (c1 < latent_dim) out_slot_w2[slot_off + c1] = __uint_as_float(d[1]);
            }
            if (gid + 8U < pass_cnt) {
                const size_t slot_off = static_cast<size_t>(s_gs[slot_base + gid + 8U]) * latent_dim;
                if (c0 < latent_dim) out_slot_w2[slot_off + c0] = __uint_as_float(d[2]);
                if (c1 < latent_dim) out_slot_w2[slot_off + c1] = __uint_as_float(d[3]);
            }
        }
        if (m_pass + 1U < num_m_passes) {
            __syncthreads();
        }
    }
}

// Wave 3B-1 (Stage 7 M1~M4): Co-scheduled 512-thread parallel tile planner + multi-SM BF16->MXFP8 input quant,
// division-free SMEM loads, cnt <= 8 sparse-tile fast path, and __launch_bounds__(128, 3) occupancy for M <= 64.
template <typename IdT, bool kQuantizeBf16, uint32_t kTileM = 16U>
__global__ void __launch_bounds__(512, 2) sm121_moe_group_tiles_quant_kernel(
    const uint16_t* __restrict__ in_bf16,
    const IdT* __restrict__ topk_ids,
    uint32_t num_tokens,
    uint32_t latent_dim,
    uint32_t num_experts,
    uint32_t topk,
    uint8_t* __restrict__ out_lat_fp8,
    uint8_t* __restrict__ out_lat_scale,
    uint32_t* __restrict__ out_num_tiles,
    uint32_t* __restrict__ out_tile_eid,
    uint32_t* __restrict__ out_tile_start,
    uint32_t* __restrict__ out_tile_cnt,
    uint32_t* __restrict__ out_sorted_tok,
    uint32_t* __restrict__ out_sorted_slot
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;

    if (blockIdx.x > 0U) {
        if constexpr (kQuantizeBf16) {
            const uint32_t latent_blocks = latent_dim >> 5;
            const uint32_t total_b32 = num_tokens * latent_blocks;
            const uint32_t q_warps = (gridDim.x - 1U) * 16U;
            for (uint32_t blk_idx = (blockIdx.x - 1U) * 16U + wid; blk_idx < total_b32; blk_idx += q_warps) {
                const size_t elem_idx = (static_cast<size_t>(blk_idx) << 5) + lane;
                const float val = bf16_u16_to_f32(in_bf16[elem_idx]);
                warp_quantize_lane_mxfp8_cs(
                    val,
                    out_lat_fp8 + (static_cast<size_t>(blk_idx) << 5),
                    out_lat_scale + blk_idx,
                    lane
                );
            }
        }
        return;
    }

    __shared__ uint32_t s_count[kMoeMaxExperts];
    __shared__ uint32_t s_next[kMoeMaxExperts];
    __shared__ uint32_t s_wsum_c[16];
    __shared__ uint32_t s_wsum_t[16];
    __shared__ uint32_t s_woff_c[16];
    __shared__ uint32_t s_woff_t[16];
    __shared__ uint32_t s_run_c;
    __shared__ uint32_t s_run_t;

    for (uint32_t e = tid; e < num_experts; e += 512U) {
        s_count[e] = 0U;
    }
    if (tid == 0U) {
        s_run_c = 0U;
        s_run_t = 0U;
        if constexpr (kQuantizeBf16) {
            // When gridDim.x == 1 (tiny edge fallback), CTA 0 handles quantization below.
        }
    }
    __syncthreads();

    if constexpr (kQuantizeBf16) {
        if (gridDim.x == 1U) {
            const uint32_t latent_blocks = latent_dim >> 5;
            const uint32_t total_b32 = num_tokens * latent_blocks;
            for (uint32_t blk_idx = wid; blk_idx < total_b32; blk_idx += 16U) {
                const size_t elem_idx = (static_cast<size_t>(blk_idx) << 5) + lane;
                const float val = bf16_u16_to_f32(in_bf16[elem_idx]);
                warp_quantize_lane_mxfp8_cs(
                    val,
                    out_lat_fp8 + (static_cast<size_t>(blk_idx) << 5),
                    out_lat_scale + blk_idx,
                    lane
                );
            }
        }
    }

    const uint32_t total_slots = num_tokens * topk;
    for (uint32_t slot = tid; slot < total_slots; slot += 512U) {
        const int64_t raw_eid = static_cast<int64_t>(topk_ids[slot]);
        if (raw_eid >= 0 && raw_eid < static_cast<int64_t>(num_experts)) {
            atomicAdd(&s_count[static_cast<uint32_t>(raw_eid)], 1U);
        }
    }
    __syncthreads();

    for (uint32_t base_e = 0U; base_e < num_experts; base_e += 512U) {
        const uint32_t e = base_e + tid;
        static_assert(kTileM == 8U || kTileM == 16U, "kTileM must be 8 or 16");
        constexpr uint32_t kTileShift = (kTileM == 8U) ? 3U : 4U;
        const uint32_t c = (e < num_experts) ? s_count[e] : 0U;
        const uint32_t nt = (c + kTileM - 1U) >> kTileShift;
        uint32_t sc = c;
        uint32_t st = nt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t pc = __shfl_up_sync(0xFFFFFFFFU, sc, off);
            const uint32_t pt = __shfl_up_sync(0xFFFFFFFFU, st, off);
            if (static_cast<int>(lane) >= off) {
                sc += pc;
                st += pt;
            }
        }
        if (lane == 31U) {
            s_wsum_c[wid] = sc;
            s_wsum_t[wid] = st;
        }
        __syncthreads();

        if (wid == 0U) {
            const uint32_t base_c = s_run_c;
            const uint32_t base_t = s_run_t;
            __syncwarp();
            uint32_t wc = (lane < 16U) ? s_wsum_c[lane] : 0U;
            uint32_t wt = (lane < 16U) ? s_wsum_t[lane] : 0U;
            const uint32_t orig_c = wc;
            const uint32_t orig_t = wt;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const uint32_t pc = __shfl_up_sync(0xFFFFFFFFU, wc, off);
                const uint32_t pt = __shfl_up_sync(0xFFFFFFFFU, wt, off);
                if (static_cast<int>(lane) >= off) {
                    wc += pc;
                    wt += pt;
                }
            }
            if (lane < 16U) {
                s_woff_c[lane] = base_c + wc - orig_c;
                s_woff_t[lane] = base_t + wt - orig_t;
            }
            if (lane == 15U) {
                s_run_c = base_c + wc;
                s_run_t = base_t + wt;
            }
        }
        __syncthreads();

        if (e < num_experts) {
            const uint32_t first = s_woff_c[wid] + sc - c;
            const uint32_t tbase = s_woff_t[wid] + st - nt;
            s_next[e] = first;
            for (uint32_t m = 0U; m < nt; ++m) {
                const uint32_t off = m << kTileShift;
                out_tile_eid[tbase + m] = e;
                out_tile_start[tbase + m] = first + off;
                out_tile_cnt[tbase + m] = ((c - off) < kTileM) ? (c - off) : kTileM;
            }
        }
        __syncthreads();
    }

    if (tid == 0U) {
        *out_num_tiles = s_run_t;
    }

    for (uint32_t slot = tid; slot < total_slots; slot += 512U) {
        const int64_t raw_eid = static_cast<int64_t>(topk_ids[slot]);
        if (raw_eid >= 0 && raw_eid < static_cast<int64_t>(num_experts)) {
            const uint32_t pos = atomicAdd(&s_next[static_cast<uint32_t>(raw_eid)], 1U);
            const uint32_t tok = (topk == 10U) ? (__umulhi(slot, 0xCCCCCCCDU) >> 3) : (slot / topk);
            out_sorted_tok[pos] = tok;
            out_sorted_slot[pos] = slot;
        }
    }
}

template <uint32_t kMaxSlots>
__global__ void __launch_bounds__(128, 3) sm121_moe_tc_tiled_w1_kernel(
    const uint8_t* __restrict__ all_lat_fp8,
    const uint8_t* __restrict__ all_lat_scale,
    const uint32_t* __restrict__ num_tiles_d,
    const uint32_t* __restrict__ tile_eid,
    const uint32_t* __restrict__ tile_start,
    const uint32_t* __restrict__ tile_cnt,
    const uint32_t* __restrict__ sorted_tok,
    const uint32_t* __restrict__ sorted_slot,
    const uint8_t* __restrict__ experts_w1_mxfp4,
    const uint8_t* __restrict__ experts_w1_scale,
    uint32_t latent_dim,
    uint32_t local_expert_inter,
    float clamp_scale,
    uint8_t* __restrict__ out_inter_fp8,
    uint8_t* __restrict__ out_inter_scale
) {
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *num_tiles_d) return;

    constexpr uint32_t kWarps = 4U;
    __shared__ uint4 s_b[kWarps][2][8][5];
    __shared__ uint32_t s_bs[kWarps][16];
    __shared__ uint32_t s_gt[kMaxSlots];
    __shared__ uint32_t s_gs[kMaxSlots];
    extern __shared__ uint8_t smem_a[];

    const uint32_t eid = tile_eid[tile_idx];
    const uint32_t t_start = tile_start[tile_idx];
    const uint32_t cnt = tile_cnt[tile_idx];
    const uint32_t latent_blocks = latent_dim >> 5;
    const uint32_t inter_blocks = local_expert_inter >> 5;
    const uint32_t packed_latent = latent_dim >> 1;
    const uint32_t k16 = latent_dim >> 4;
    const uint32_t cta_n0 = blockIdx.x * 64U;
    if (cta_n0 >= local_expert_inter) return;

    if (threadIdx.x < cnt) {
        s_gt[threadIdx.x] = sorted_tok[t_start + threadIdx.x];
        s_gs[threadIdx.x] = sorted_slot[t_start + threadIdx.x];
    }
    __syncthreads();

    uint8_t* s_a = smem_a;
    uint8_t* s_sa = smem_a + static_cast<size_t>(kMaxSlots) * latent_dim;

    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid = lane & 3U;

    // Division-free cooperative load of ONLY the `cnt` active rows (zero SMEM zero-pad stores).
    for (uint32_t r = wid; r < cnt; r += kWarps) {
        const size_t tok = static_cast<size_t>(s_gt[r]);
        const uint4* src_a = reinterpret_cast<const uint4*>(all_lat_fp8 + tok * latent_dim);
        uint4* dst_a = reinterpret_cast<uint4*>(s_a + static_cast<size_t>(r) * latent_dim);
        for (uint32_t c = lane; c < k16; c += 32U) {
            dst_a[c] = src_a[c];
        }
        const uint8_t* src_sa = all_lat_scale + tok * latent_blocks;
        uint8_t* dst_sa = s_sa + static_cast<size_t>(r) * latent_blocks;
        for (uint32_t c = lane; c < latent_blocks; c += 32U) {
            dst_sa[c] = src_sa[c];
        }
    }
    __syncthreads();

    const uint32_t n_warp0 = cta_n0 + wid * 16U;
    const uint32_t r_sub = lane >> 2;
    const uint32_t c_u4 = lane & 3U;
    const uint32_t nr0 = n_warp0 + r_sub;
    const uint32_t nr1 = nr0 + 8U;
    const uint8_t* w1_row0 =
        (nr0 < local_expert_inter)
            ? (experts_w1_mxfp4 + (static_cast<size_t>(eid) * local_expert_inter + nr0) * packed_latent)
            : nullptr;
    const uint8_t* w1_row1 =
        (nr1 < local_expert_inter)
            ? (experts_w1_mxfp4 + (static_cast<size_t>(eid) * local_expert_inter + nr1) * packed_latent)
            : nullptr;
    const uint32_t sc_nr = n_warp0 + lane;
    const uint32_t n_it4 = latent_blocks >> 2;

    uint32_t d0[4] = {0U, 0U, 0U, 0U};
    uint32_t d1[4] = {0U, 0U, 0U, 0U};

    if (n_warp0 < local_expert_inter) {
        const bool sub1_valid = (n_warp0 + 8U < local_expert_inter);
        uint4 pre0 = (n_it4 > 0U && w1_row0 != nullptr)
                         ? moe_ld_u4_l1na(reinterpret_cast<const uint4*>(w1_row0) + c_u4)
                         : make_uint4(0U, 0U, 0U, 0U);
        uint4 pre1 = (n_it4 > 0U && w1_row1 != nullptr)
                         ? moe_ld_u4_l1na(reinterpret_cast<const uint4*>(w1_row1) + c_u4)
                         : make_uint4(0U, 0U, 0U, 0U);
        uint32_t pre_sc = (n_it4 > 0U && lane < 16U && sc_nr < local_expert_inter)
                              ? fetch_cute_ue8m0_x4(experts_w1_scale, eid, sc_nr, 0U, local_expert_inter, latent_blocks)
                              : 0x7f7f7f7fU;

        const bool g0_ok = (gid < cnt);
        if (kMaxSlots <= 8U || cnt <= 8U) {
            for (uint32_t it = 0U; it < n_it4; ++it) {
                s_b[wid][0][r_sub][c_u4] = pre0;
                s_b[wid][1][r_sub][c_u4] = pre1;
                if (lane < 16U) s_bs[wid][lane] = pre_sc;
                __syncwarp();

                if (it + 1U < n_it4) {
                    const uint32_t next_blk = (it + 1U) << 2;
                    pre0 = (w1_row0 != nullptr)
                               ? moe_ld_u4_l1na(reinterpret_cast<const uint4*>(w1_row0 + (next_blk << 4)) + c_u4)
                               : make_uint4(0U, 0U, 0U, 0U);
                    pre1 = (w1_row1 != nullptr)
                               ? moe_ld_u4_l1na(reinterpret_cast<const uint4*>(w1_row1 + (next_blk << 4)) + c_u4)
                               : make_uint4(0U, 0U, 0U, 0U);
                    if (lane < 16U && sc_nr < local_expert_inter) {
                        pre_sc = fetch_cute_ue8m0_x4(experts_w1_scale, eid, sc_nr, next_blk, local_expert_inter, latent_blocks);
                    }
                }

                const uint32_t blk = it << 2;
                const uint32_t sfb0 = (tid == 0U) ? s_bs[wid][gid] : 0x7f7f7f7fU;
                const uint32_t sfb1 = (tid == 0U) ? s_bs[wid][gid + 8U] : 0x7f7f7f7fU;
                const uint32_t sfa_w =
                    (tid == 0U && g0_ok)
                        ? *reinterpret_cast<const uint32_t*>(s_sa + static_cast<size_t>(gid) * latent_blocks + blk)
                        : 0x7f7f7f7fU;

                #pragma unroll
                for (uint32_t s = 0U; s < 4U; ++s) {
                    const uint32_t k0 = ((blk + s) << 5) + (tid << 2);
                    const uint32_t a0 = g0_ok ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid) * latent_dim + k0) : 0U;
                    const uint32_t a2 = g0_ok ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid) * latent_dim + k0 + 16U) : 0U;
                    const uint32_t zero_r = 0U;
                    const uint16_t bid = static_cast<uint16_t>(s);

                    {
                        const uint4 bv = s_b[wid][0][gid][s];
                        const uint32_t w_lo32 = (tid & 2U) ? bv.y : bv.x;
                        const uint32_t w_hi32 = (tid & 2U) ? bv.w : bv.z;
                        uint32_t b0 = 0U, b1 = 0U;
                        moe_expand_e2m1x8_prmt(w_lo32, w_hi32, tid, b0, b1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%12, 0}, %11, {%12, 0};\n"
                            : "+r"(d0[0]), "+r"(d0[1]), "+r"(d0[2]), "+r"(d0[3])
                            : "r"(a0), "r"(zero_r), "r"(a2), "r"(zero_r),
                              "r"(b0), "r"(b1), "r"(sfa_w), "r"(sfb0), "h"(bid)
                        );
#endif
                    }
                    if (sub1_valid) {
                        const uint4 bv = s_b[wid][1][gid][s];
                        const uint32_t w_lo32 = (tid & 2U) ? bv.y : bv.x;
                        const uint32_t w_hi32 = (tid & 2U) ? bv.w : bv.z;
                        uint32_t b0 = 0U, b1 = 0U;
                        moe_expand_e2m1x8_prmt(w_lo32, w_hi32, tid, b0, b1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%12, 0}, %11, {%12, 0};\n"
                            : "+r"(d1[0]), "+r"(d1[1]), "+r"(d1[2]), "+r"(d1[3])
                            : "r"(a0), "r"(zero_r), "r"(a2), "r"(zero_r),
                              "r"(b0), "r"(b1), "r"(sfa_w), "r"(sfb1), "h"(bid)
                        );
#endif
                    }
                }
                __syncwarp();
            }
        } else if constexpr (kMaxSlots > 8U) {
            const bool g1_ok = (gid + 8U < cnt);
            for (uint32_t it = 0U; it < n_it4; ++it) {
                s_b[wid][0][r_sub][c_u4] = pre0;
                s_b[wid][1][r_sub][c_u4] = pre1;
                if (lane < 16U) s_bs[wid][lane] = pre_sc;
                __syncwarp();

                if (it + 1U < n_it4) {
                    const uint32_t next_blk = (it + 1U) << 2;
                    pre0 = (w1_row0 != nullptr)
                               ? moe_ld_u4_l1na(reinterpret_cast<const uint4*>(w1_row0 + (next_blk << 4)) + c_u4)
                               : make_uint4(0U, 0U, 0U, 0U);
                    pre1 = (w1_row1 != nullptr)
                               ? moe_ld_u4_l1na(reinterpret_cast<const uint4*>(w1_row1 + (next_blk << 4)) + c_u4)
                               : make_uint4(0U, 0U, 0U, 0U);
                    if (lane < 16U && sc_nr < local_expert_inter) {
                        pre_sc = fetch_cute_ue8m0_x4(experts_w1_scale, eid, sc_nr, next_blk, local_expert_inter, latent_blocks);
                    }
                }

                const uint32_t blk = it << 2;
                const uint32_t sfb0 = (tid == 0U) ? s_bs[wid][gid] : 0x7f7f7f7fU;
                const uint32_t sfb1 = (tid == 0U) ? s_bs[wid][gid + 8U] : 0x7f7f7f7fU;
                uint32_t sfa_w = 0x7f7f7f7fU;
                if (tid == 0U && g0_ok) {
                    sfa_w = *reinterpret_cast<const uint32_t*>(s_sa + static_cast<size_t>(gid) * latent_blocks + blk);
                } else if (tid == 1U && g1_ok) {
                    sfa_w = *reinterpret_cast<const uint32_t*>(s_sa + static_cast<size_t>(gid + 8U) * latent_blocks + blk);
                }

                #pragma unroll
                for (uint32_t s = 0U; s < 4U; ++s) {
                    const uint32_t k0 = ((blk + s) << 5) + (tid << 2);
                    const uint32_t a0 = g0_ok ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid) * latent_dim + k0) : 0U;
                    const uint32_t a1 = g1_ok ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid + 8U) * latent_dim + k0) : 0U;
                    const uint32_t a2 = g0_ok ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid) * latent_dim + k0 + 16U) : 0U;
                    const uint32_t a3 = g1_ok ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid + 8U) * latent_dim + k0 + 16U) : 0U;
                    const uint16_t bid = static_cast<uint16_t>(s);

                    {
                        const uint4 bv = s_b[wid][0][gid][s];
                        const uint32_t w_lo32 = (tid & 2U) ? bv.y : bv.x;
                        const uint32_t w_hi32 = (tid & 2U) ? bv.w : bv.z;
                        uint32_t b0 = 0U, b1 = 0U;
                        moe_expand_e2m1x8_prmt(w_lo32, w_hi32, tid, b0, b1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%12, 0}, %11, {%12, 0};\n"
                            : "+r"(d0[0]), "+r"(d0[1]), "+r"(d0[2]), "+r"(d0[3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                              "r"(b0), "r"(b1), "r"(sfa_w), "r"(sfb0), "h"(bid)
                        );
#endif
                    }
                    if (sub1_valid) {
                        const uint4 bv = s_b[wid][1][gid][s];
                        const uint32_t w_lo32 = (tid & 2U) ? bv.y : bv.x;
                        const uint32_t w_hi32 = (tid & 2U) ? bv.w : bv.z;
                        uint32_t b0 = 0U, b1 = 0U;
                        moe_expand_e2m1x8_prmt(w_lo32, w_hi32, tid, b0, b1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%12, 0}, %11, {%12, 0};\n"
                            : "+r"(d1[0]), "+r"(d1[1]), "+r"(d1[2]), "+r"(d1[3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                              "r"(b0), "r"(b1), "r"(sfa_w), "r"(sfb1), "h"(bid)
                        );
#endif
                    }
                }
                __syncwarp();
            }
        }
    }
    __syncthreads();

    // Reuse smem_a for bank-conflict-free epilogue staging `s_epi[kMaxSlots][65]` (cuts SMEM by 4 KiB/CTA).
    float (*s_epi)[65] = reinterpret_cast<float (*)[65]>(smem_a);
    const uint32_t col0 = wid * 16U + (tid << 1);
    const uint32_t col1 = col0 + 8U;
    if (gid < cnt) {
        s_epi[gid][col0 + 0U] =
            ((cta_n0 + col0 + 0U) < local_expert_inter)
                ? moe_clamped_relu2_f32(__uint_as_float(d0[0]), clamp_scale)
                : 0.0f;
        s_epi[gid][col0 + 1U] =
            ((cta_n0 + col0 + 1U) < local_expert_inter)
                ? moe_clamped_relu2_f32(__uint_as_float(d0[1]), clamp_scale)
                : 0.0f;
        s_epi[gid][col1 + 0U] =
            ((cta_n0 + col1 + 0U) < local_expert_inter)
                ? moe_clamped_relu2_f32(__uint_as_float(d1[0]), clamp_scale)
                : 0.0f;
        s_epi[gid][col1 + 1U] =
            ((cta_n0 + col1 + 1U) < local_expert_inter)
                ? moe_clamped_relu2_f32(__uint_as_float(d1[1]), clamp_scale)
                : 0.0f;
    }
    if constexpr (kMaxSlots > 8U) {
        if (gid + 8U < cnt) {
            s_epi[gid + 8U][col0 + 0U] =
                ((cta_n0 + col0 + 0U) < local_expert_inter)
                    ? moe_clamped_relu2_f32(__uint_as_float(d0[2]), clamp_scale)
                    : 0.0f;
            s_epi[gid + 8U][col0 + 1U] =
                ((cta_n0 + col0 + 1U) < local_expert_inter)
                    ? moe_clamped_relu2_f32(__uint_as_float(d0[3]), clamp_scale)
                    : 0.0f;
            s_epi[gid + 8U][col1 + 0U] =
                ((cta_n0 + col1 + 0U) < local_expert_inter)
                    ? moe_clamped_relu2_f32(__uint_as_float(d1[2]), clamp_scale)
                    : 0.0f;
            s_epi[gid + 8U][col1 + 1U] =
                ((cta_n0 + col1 + 1U) < local_expert_inter)
                    ? moe_clamped_relu2_f32(__uint_as_float(d1[3]), clamp_scale)
                    : 0.0f;
        }
    }
    __syncthreads();

    for (uint32_t q_idx = wid; q_idx < cnt * 2U; q_idx += kWarps) {
        const uint32_t r = q_idx >> 1;
        const uint32_t half_blk = q_idx & 1U;
        const uint32_t col_glob = cta_n0 + (half_blk << 5);
        if (col_glob < local_expert_inter) {
            const size_t slot = static_cast<size_t>(s_gs[r]);
            warp_quantize_lane_mxfp8_cs(
                s_epi[r][(half_blk << 5) + lane],
                out_inter_fp8 + slot * local_expert_inter + col_glob,
                out_inter_scale + slot * inter_blocks + (col_glob >> 5),
                lane
            );
        }
    }
}

template <uint32_t kMaxSlots>
__global__ void __launch_bounds__(128, 3) sm121_moe_tc_tiled_w2_kernel(
    const uint8_t* __restrict__ all_inter_fp8,
    const uint8_t* __restrict__ all_inter_scale,
    const uint32_t* __restrict__ num_tiles_d,
    const uint32_t* __restrict__ tile_eid,
    const uint32_t* __restrict__ tile_start,
    const uint32_t* __restrict__ tile_cnt,
    const uint32_t* __restrict__ sorted_slot,
    const uint8_t* __restrict__ experts_w2_mxfp4,
    const uint8_t* __restrict__ experts_w2_scale,
    uint32_t latent_dim,
    uint32_t local_expert_inter,
    float* __restrict__ out_slot_w2
) {
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *num_tiles_d) return;

    constexpr uint32_t kWarps = 4U;
    __shared__ uint4 s_b[kWarps][8][5];
    __shared__ uint32_t s_bs[kWarps][8];
    __shared__ uint32_t s_gs[kMaxSlots];
    extern __shared__ uint8_t smem_a[];

    const uint32_t eid = tile_eid[tile_idx];
    const uint32_t t_start = tile_start[tile_idx];
    const uint32_t cnt = tile_cnt[tile_idx];
    const uint32_t inter_blocks = local_expert_inter >> 5;
    const uint32_t packed_inter = local_expert_inter >> 1;
    const uint32_t k16 = local_expert_inter >> 4;

    if (threadIdx.x < cnt) {
        s_gs[threadIdx.x] = sorted_slot[t_start + threadIdx.x];
    }
    __syncthreads();

    uint8_t* s_a = smem_a;
    uint8_t* s_sa = smem_a + static_cast<size_t>(kMaxSlots) * local_expert_inter;

    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid = lane & 3U;

    for (uint32_t r = wid; r < cnt; r += kWarps) {
        const size_t slot = static_cast<size_t>(s_gs[r]);
        const uint4* src_a = reinterpret_cast<const uint4*>(all_inter_fp8 + slot * local_expert_inter);
        uint4* dst_a = reinterpret_cast<uint4*>(s_a + static_cast<size_t>(r) * local_expert_inter);
        for (uint32_t c = lane; c < k16; c += 32U) {
            dst_a[c] = src_a[c];
        }
        const uint8_t* src_sa = all_inter_scale + slot * inter_blocks;
        uint8_t* dst_sa = s_sa + static_cast<size_t>(r) * inter_blocks;
        for (uint32_t c = lane; c < inter_blocks; c += 32U) {
            dst_sa[c] = src_sa[c];
        }
    }
    __syncthreads();

    const uint32_t n_base = (blockIdx.x * kWarps + wid) * 8U;
    if (n_base >= latent_dim) return;

    const uint32_t r_sub = lane >> 2;
    const uint32_t c_u4 = lane & 3U;
    const uint32_t nr = n_base + r_sub;
    const uint8_t* w2_row =
        (nr < latent_dim)
            ? (experts_w2_mxfp4 + (static_cast<size_t>(eid) * latent_dim + nr) * packed_inter)
            : nullptr;
    const uint32_t sc_nr = n_base + lane;
    const uint32_t n_it4 = inter_blocks >> 2;

    uint4 pre = (n_it4 > 0U && w2_row != nullptr)
                    ? moe_ld_u4_l1na(reinterpret_cast<const uint4*>(w2_row) + c_u4)
                    : make_uint4(0U, 0U, 0U, 0U);
    uint32_t pre_sc = (n_it4 > 0U && lane < 8U && sc_nr < latent_dim)
                          ? fetch_cute_ue8m0_x4(experts_w2_scale, eid, sc_nr, 0U, latent_dim, inter_blocks)
                          : 0x7f7f7f7fU;

    uint32_t d[4] = {0U, 0U, 0U, 0U};
    const bool g0_ok = (gid < cnt);

    if (kMaxSlots <= 8U || cnt <= 8U) {
        for (uint32_t it = 0U; it < n_it4; ++it) {
            s_b[wid][r_sub][c_u4] = pre;
            if (lane < 8U) s_bs[wid][lane] = pre_sc;
            __syncwarp();

            if (it + 1U < n_it4) {
                const uint32_t next_blk = (it + 1U) << 2;
                pre = (w2_row != nullptr)
                          ? moe_ld_u4_l1na(reinterpret_cast<const uint4*>(w2_row + (next_blk << 4)) + c_u4)
                          : make_uint4(0U, 0U, 0U, 0U);
                if (lane < 8U && sc_nr < latent_dim) {
                    pre_sc = fetch_cute_ue8m0_x4(experts_w2_scale, eid, sc_nr, next_blk, latent_dim, inter_blocks);
                }
            }

            const uint32_t blk = it << 2;
            const uint32_t sfb_w = (tid == 0U) ? s_bs[wid][gid] : 0x7f7f7f7fU;
            const uint32_t sfa_w =
                (tid == 0U && g0_ok)
                    ? *reinterpret_cast<const uint32_t*>(s_sa + static_cast<size_t>(gid) * inter_blocks + blk)
                    : 0x7f7f7f7fU;

            #pragma unroll
            for (uint32_t s = 0U; s < 4U; ++s) {
                const uint32_t k0 = ((blk + s) << 5) + (tid << 2);
                const uint32_t a0 = g0_ok ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid) * local_expert_inter + k0) : 0U;
                const uint32_t a2 = g0_ok ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid) * local_expert_inter + k0 + 16U) : 0U;
                const uint32_t zero_r = 0U;
                const uint4 bv = s_b[wid][gid][s];
                const uint32_t w_lo32 = (tid & 2U) ? bv.y : bv.x;
                const uint32_t w_hi32 = (tid & 2U) ? bv.w : bv.z;
                uint32_t b0 = 0U, b1 = 0U;
                moe_expand_e2m1x8_prmt(w_lo32, w_hi32, tid, b0, b1);
                const uint16_t bid = static_cast<uint16_t>(s);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%12, 0}, %11, {%12, 0};\n"
                    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                    : "r"(a0), "r"(zero_r), "r"(a2), "r"(zero_r),
                      "r"(b0), "r"(b1), "r"(sfa_w), "r"(sfb_w), "h"(bid)
                );
#endif
            }
            __syncwarp();
        }
    } else if constexpr (kMaxSlots > 8U) {
        const bool g1_ok = (gid + 8U < cnt);
        for (uint32_t it = 0U; it < n_it4; ++it) {
            s_b[wid][r_sub][c_u4] = pre;
            if (lane < 8U) s_bs[wid][lane] = pre_sc;
            __syncwarp();

            if (it + 1U < n_it4) {
                const uint32_t next_blk = (it + 1U) << 2;
                pre = (w2_row != nullptr)
                          ? moe_ld_u4_l1na(reinterpret_cast<const uint4*>(w2_row + (next_blk << 4)) + c_u4)
                          : make_uint4(0U, 0U, 0U, 0U);
                if (lane < 8U && sc_nr < latent_dim) {
                    pre_sc = fetch_cute_ue8m0_x4(experts_w2_scale, eid, sc_nr, next_blk, latent_dim, inter_blocks);
                }
            }

            const uint32_t blk = it << 2;
            const uint32_t sfb_w = (tid == 0U) ? s_bs[wid][gid] : 0x7f7f7f7fU;
            uint32_t sfa_w = 0x7f7f7f7fU;
            if (tid == 0U && g0_ok) {
                sfa_w = *reinterpret_cast<const uint32_t*>(s_sa + static_cast<size_t>(gid) * inter_blocks + blk);
            } else if (tid == 1U && g1_ok) {
                sfa_w = *reinterpret_cast<const uint32_t*>(s_sa + static_cast<size_t>(gid + 8U) * inter_blocks + blk);
            }

            #pragma unroll
            for (uint32_t s = 0U; s < 4U; ++s) {
                const uint32_t k0 = ((blk + s) << 5) + (tid << 2);
                const uint32_t a0 = g0_ok ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid) * local_expert_inter + k0) : 0U;
                const uint32_t a1 = g1_ok ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid + 8U) * local_expert_inter + k0) : 0U;
                const uint32_t a2 = g0_ok ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid) * local_expert_inter + k0 + 16U) : 0U;
                const uint32_t a3 = g1_ok ? *reinterpret_cast<const uint32_t*>(s_a + static_cast<size_t>(gid + 8U) * local_expert_inter + k0 + 16U) : 0U;
                const uint4 bv = s_b[wid][gid][s];
                const uint32_t w_lo32 = (tid & 2U) ? bv.y : bv.x;
                const uint32_t w_hi32 = (tid & 2U) ? bv.w : bv.z;
                uint32_t b0 = 0U, b1 = 0U;
                moe_expand_e2m1x8_prmt(w_lo32, w_hi32, tid, b0, b1);
                const uint16_t bid = static_cast<uint16_t>(s);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%12, 0}, %11, {%12, 0};\n"
                    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1), "r"(sfa_w), "r"(sfb_w), "h"(bid)
                );
#endif
            }
            __syncwarp();
        }
    }

    const uint32_t c0 = n_base + (tid << 1);
    const uint32_t c1 = c0 + 1U;
    if (g0_ok) {
        const size_t slot_off = static_cast<size_t>(s_gs[gid]) * latent_dim;
        if (c1 < latent_dim && ((slot_off + c0) & 1ULL) == 0ULL) {
            *reinterpret_cast<float2*>(&out_slot_w2[slot_off + c0]) =
                make_float2(__uint_as_float(d[0]), __uint_as_float(d[1]));
        } else {
            if (c0 < latent_dim) out_slot_w2[slot_off + c0] = __uint_as_float(d[0]);
            if (c1 < latent_dim) out_slot_w2[slot_off + c1] = __uint_as_float(d[1]);
        }
    }
    if constexpr (kMaxSlots > 8U) {
        if (gid + 8U < cnt) {
            const size_t slot_off = static_cast<size_t>(s_gs[gid + 8U]) * latent_dim;
            if (c1 < latent_dim && ((slot_off + c0) & 1ULL) == 0ULL) {
                *reinterpret_cast<float2*>(&out_slot_w2[slot_off + c0]) =
                    make_float2(__uint_as_float(d[2]), __uint_as_float(d[3]));
            } else {
                if (c0 < latent_dim) out_slot_w2[slot_off + c0] = __uint_as_float(d[2]);
                if (c1 < latent_dim) out_slot_w2[slot_off + c1] = __uint_as_float(d[3]);
            }
        }
    }
}

// CSR path (M > 16: CopyDrafter verify M=17..64 & Large Prefill M=65..8448+)
template <typename IdT, bool kQuantizeBf16>
__global__ void sm121_moe_count_and_quant_kernel(
    const uint16_t* __restrict__ in_bf16,
    const IdT* __restrict__ topk_ids,
    uint32_t num_tokens,
    uint32_t latent_dim,
    uint32_t num_experts,
    uint32_t topk,
    uint8_t* __restrict__ out_lat_fp8,
    uint8_t* __restrict__ out_lat_scale,
    uint32_t* __restrict__ exp_counts
) {
    const uint32_t t = blockIdx.x;
    if (t >= num_tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;

    if constexpr (kQuantizeBf16) {
        const uint32_t latent_blocks = latent_dim >> 5;
        const uint16_t* src_row = in_bf16 + static_cast<size_t>(t) * latent_dim;
        uint8_t* fp8_row = out_lat_fp8 + static_cast<size_t>(t) * latent_dim;
        uint8_t* sc_row = out_lat_scale + static_cast<size_t>(t) * latent_blocks;
        for (uint32_t b = wid; b < latent_blocks; b += 8U) {
            const float val = bf16_u16_to_f32(src_row[(b << 5) + lane]);
            warp_quantize_lane_mxfp8(val, fp8_row + (b << 5), sc_row + b, lane);
        }
    }

    for (uint32_t k = tid; k < topk; k += 256U) {
        const int64_t raw_eid = static_cast<int64_t>(topk_ids[static_cast<size_t>(t) * topk + k]);
        if (raw_eid >= 0 && raw_eid < static_cast<int64_t>(num_experts)) {
            atomicAdd(&exp_counts[static_cast<uint32_t>(raw_eid)], 1U);
        }
    }
}

template <uint32_t kTileM>
__global__ void sm121_moe_build_csr_tiles_kernel(
    const uint32_t* __restrict__ exp_counts,
    uint32_t num_experts,
    uint32_t* __restrict__ exp_cursor,
    MoeCsrWorkTile* __restrict__ out_tiles,
    uint32_t* __restrict__ out_num_tiles
) {
    if (threadIdx.x == 0U) {
        uint32_t cur_off = 0U;
        uint32_t n_tiles = 0U;
        for (uint32_t e = 0U; e < num_experts; ++e) {
            const uint32_t c = exp_counts[e];
            exp_cursor[e] = cur_off;
            for (uint32_t sub = 0U; sub < c; sub += kTileM) {
                const uint32_t cnt = (c - sub < kTileM) ? (c - sub) : kTileM;
                out_tiles[n_tiles++] = MoeCsrWorkTile{e, cur_off + sub, cnt};
            }
            cur_off += c;
        }
        *out_num_tiles = n_tiles;
    }
}

// Wave 4B-1: Parallel Hybrid BM=128 (cnt > 64) + BM=64 (1 <= cnt <= 64) L2-Batched CSR Tile Partitioner.
// Eliminates half-idle wid_m=1 warps on 1..64 remainder tails AND partitions experts into B <= 8 batches
// (~10.3 MiB inter_fp8/batch @ M=8192, B=4) so W2 consumes inter_fp8 directly out of GB10's 24 MiB L2 cache.
__global__ void sm121_moe_build_hybrid_batched_csr_tiles_kernel(
    const uint32_t* __restrict__ exp_counts,
    uint32_t num_experts,
    uint32_t num_batches,
    uint32_t e_per_batch,
    uint32_t max_128_per_batch,
    bool descending_order,
    uint32_t* __restrict__ exp_cursor,
    MoeCsrWorkTile* __restrict__ tiles128_base,
    MoeCsrWorkTile* __restrict__ tiles64_base,
    uint32_t* __restrict__ out_batch_counts  // [16]: [0..7]=n128[b], [8..15]=n64[b]
) {
    __shared__ uint32_t s_cnt[kMoeMaxExperts];
    __shared__ uint32_t s_off[kMoeMaxExperts];
    __shared__ uint32_t s_warp_tot[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;

    if (num_experts <= kMoeMaxExperts) {
        for (uint32_t e = tid; e < num_experts; e += 256U) {
            s_cnt[e] = exp_counts[e];
        }
        __syncthreads();

        // 8-warp parallel exclusive prefix sum across <= 2048 experts (256 experts/warp)
        const uint32_t w_lo = wid * 256U;
        const uint32_t w_hi = (w_lo + 256U < num_experts) ? (w_lo + 256U) : num_experts;
        uint32_t run = 0U;
        for (uint32_t base = w_lo; base < w_hi; base += 32U) {
            const uint32_t idx = base + lane;
            const uint32_t val = (idx < w_hi) ? s_cnt[idx] : 0U;
            uint32_t scan = val;
            #pragma unroll
            for (uint32_t d = 1U; d < 32U; d <<= 1U) {
                const uint32_t n = __shfl_up_sync(0xFFFFFFFFU, scan, d);
                if (lane >= d) scan += n;
            }
            if (idx < w_hi) {
                s_off[idx] = run + scan - val;
            }
            run += __shfl_sync(0xFFFFFFFFU, scan, 31);
        }
        if (lane == 0U) {
            s_warp_tot[wid] = (w_lo < num_experts) ? run : 0U;
        }
        __syncthreads();

        if (wid == 0U) {
            uint32_t wv = (lane < 8U) ? s_warp_tot[lane] : 0U;
            uint32_t ws = wv;
            #pragma unroll
            for (uint32_t d = 1U; d < 8U; d <<= 1U) {
                const uint32_t n = __shfl_up_sync(0xFFFFFFFFU, ws, d);
                if (lane >= d) ws += n;
            }
            if (lane < 8U) {
                s_warp_tot[lane] = ws - wv;
            }
        }
        __syncthreads();

        const uint32_t w_base_off = s_warp_tot[wid];
        for (uint32_t idx = w_lo + lane; idx < w_hi; idx += 32U) {
            const uint32_t off = s_off[idx] + w_base_off;
            s_off[idx] = off;
            exp_cursor[idx] = off;
        }
        __syncthreads();

        // Warp `wid` (lane 0) emits tiles for batch `wid` in parallel across all B <= 8 batches!
        if (lane == 0U && wid < kMoeMaxCsrBatches) {
            if (wid < num_batches) {
                const uint32_t e_lo = (wid * e_per_batch < num_experts) ? (wid * e_per_batch) : num_experts;
                const uint32_t e_hi = ((wid + 1U) * e_per_batch < num_experts) ? ((wid + 1U) * e_per_batch) : num_experts;
                MoeCsrWorkTile* out128 = tiles128_base + static_cast<size_t>(wid) * max_128_per_batch;
                MoeCsrWorkTile* out64 = tiles64_base + e_lo;
                uint32_t n128 = 0U;
                uint32_t n64 = 0U;
                if (descending_order) {
                    // 4-bucket m16-quantum Longest-Processing-Time (LPT) ordering:
                    //   tiles128 buckets: [113..128], [97..112], [81..96], [65..80]
                    //   tiles64  buckets: [49..64],   [33..48],  [17..32], [1..16]
                    uint32_t b128[4] = {0U, 0U, 0U, 0U};
                    uint32_t b64[4] = {0U, 0U, 0U, 0U};
                    for (uint32_t e = e_lo; e < e_hi; ++e) {
                        const uint32_t c = s_cnt[e];
                        uint32_t sub = 0U;
                        while (c - sub > 64U) {
                            const uint32_t cnt = (c - sub < 128U) ? (c - sub) : 128U;
                            ++b128[(128U - cnt) >> 4U];
                            sub += cnt;
                        }
                        if (sub < c) {
                            ++b64[(64U - (c - sub)) >> 4U];
                        }
                    }
                    uint32_t p128[4];
                    uint32_t p64[4];
                    p128[0] = 0U;
                    p64[0] = 0U;
                    #pragma unroll
                    for (uint32_t bk = 1U; bk < 4U; ++bk) {
                        p128[bk] = p128[bk - 1U] + b128[bk - 1U];
                        p64[bk] = p64[bk - 1U] + b64[bk - 1U];
                    }
                    n128 = p128[3] + b128[3];
                    n64 = p64[3] + b64[3];
                    for (uint32_t e = e_lo; e < e_hi; ++e) {
                        const uint32_t c = s_cnt[e];
                        const uint32_t off = s_off[e];
                        uint32_t sub = 0U;
                        while (c - sub > 64U) {
                            const uint32_t cnt = (c - sub < 128U) ? (c - sub) : 128U;
                            out128[p128[(128U - cnt) >> 4U]++] = MoeCsrWorkTile{e, off + sub, cnt};
                            sub += cnt;
                        }
                        if (sub < c) {
                            const uint32_t rem = c - sub;
                            out64[p64[(64U - rem) >> 4U]++] = MoeCsrWorkTile{e, off + sub, rem};
                        }
                    }
                } else {
                    for (uint32_t e = e_lo; e < e_hi; ++e) {
                        const uint32_t c = s_cnt[e];
                        const uint32_t off = s_off[e];
                        uint32_t sub = 0U;
                        while (c - sub > 64U) {
                            const uint32_t cnt = (c - sub < 128U) ? (c - sub) : 128U;
                            out128[n128++] = MoeCsrWorkTile{e, off + sub, cnt};
                            sub += cnt;
                        }
                        if (sub < c) {
                            out64[n64++] = MoeCsrWorkTile{e, off + sub, c - sub};
                        }
                    }
                }
                out_batch_counts[wid] = n128;
                out_batch_counts[kMoeMaxCsrBatches + wid] = n64;
            } else {
                out_batch_counts[wid] = 0U;
                out_batch_counts[kMoeMaxCsrBatches + wid] = 0U;
            }
        }
        return;
    }

    // Fallback for E > kMoeMaxExperts
    if (tid == 0U) {
        uint32_t cur_off = 0U;
        for (uint32_t b = 0U; b < kMoeMaxCsrBatches; ++b) {
            out_batch_counts[b] = 0U;
            out_batch_counts[kMoeMaxCsrBatches + b] = 0U;
        }
        for (uint32_t b = 0U; b < num_batches; ++b) {
            const uint32_t e_lo = (b * e_per_batch < num_experts) ? (b * e_per_batch) : num_experts;
            const uint32_t e_hi = ((b + 1U) * e_per_batch < num_experts) ? ((b + 1U) * e_per_batch) : num_experts;
            MoeCsrWorkTile* out128 = tiles128_base + static_cast<size_t>(b) * max_128_per_batch;
            MoeCsrWorkTile* out64 = tiles64_base + e_lo;
            uint32_t n128 = 0U;
            uint32_t n64 = 0U;
            for (uint32_t e = e_lo; e < e_hi; ++e) {
                const uint32_t c = exp_counts[e];
                exp_cursor[e] = cur_off;
                uint32_t sub = 0U;
                while (c - sub > 64U) {
                    const uint32_t cnt = (c - sub < 128U) ? (c - sub) : 128U;
                    out128[n128++] = MoeCsrWorkTile{e, cur_off + sub, cnt};
                    sub += cnt;
                }
                if (sub < c) {
                    out64[n64++] = MoeCsrWorkTile{e, cur_off + sub, c - sub};
                }
                cur_off += c;
            }
            out_batch_counts[b] = n128;
            out_batch_counts[kMoeMaxCsrBatches + b] = n64;
        }
    }
}

template <typename IdT>
__global__ void sm121_moe_scatter_csr_kernel(
    const IdT* __restrict__ topk_ids,
    uint32_t total_routes,
    uint32_t num_experts,
    uint32_t topk,
    uint32_t* __restrict__ exp_cursor,
    uint32_t* __restrict__ csr_tok,
    uint32_t* __restrict__ csr_slot
) {
    const uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= total_routes) return;
    const int64_t raw_eid = static_cast<int64_t>(topk_ids[slot]);
    if (raw_eid < 0 || raw_eid >= static_cast<int64_t>(num_experts)) return;
    const uint32_t pos = atomicAdd(&exp_cursor[static_cast<uint32_t>(raw_eid)], 1U);
    csr_tok[pos] = slot / topk;
    csr_slot[pos] = slot;
}

// Templated CSR W1 + Clamped-ReLU^2 + Contiguous-CSR MXFP8 Quant (kNTilesPerWarp N-tiles/warp, zero scatter on inter_fp8!):
//   - <64,  1, 8, 2> -> BM=64,  BN=128, BK=128 (18 KiB SMEM)
//   - <128, 2, 4, 4> -> BM=128, BN=128, BK=128 (28 KiB SMEM, 1x expert weight read + 1/2 N-CTAs!)
template <uint32_t kTileM, uint32_t kMSubGroups, uint32_t kNWarps, uint32_t kNTilesPerWarp = 2U>
__global__ void __launch_bounds__(256, 2) sm121_moe_tc_csr_w1_quant_kernel(
    const uint8_t* __restrict__ all_lat_fp8,
    const uint8_t* __restrict__ all_lat_scale,
    const MoeCsrWorkTile* __restrict__ tiles,
    const uint32_t* __restrict__ num_tiles_d,
    const uint32_t* __restrict__ csr_tok,
    const uint8_t* __restrict__ experts_w1_mxfp4,
    const uint8_t* __restrict__ experts_w1_scale,
    uint32_t latent_dim,
    uint32_t local_expert_inter,
    float clamp_scale,
    uint8_t* __restrict__ out_inter_fp8,
    uint8_t* __restrict__ out_inter_scale
) {
    static_assert(kMSubGroups * kNWarps == 8U, "8 warps per CTA");
    static_assert(kTileM == kMSubGroups * 64U, "64 M-rows per M-subgroup");
    constexpr uint32_t kNTiles = kNWarps * kNTilesPerWarp;
    constexpr uint32_t kTileN = kNTiles * 8U;
    static_assert(kMSubGroups * 16U * kTileN * sizeof(float) <= kTileM * 144U, "s_epi must fit inside s_a");

    const uint32_t ti = blockIdx.y;
    if (ti >= *num_tiles_d) return;

    // Pad stride 128 -> 144 bytes (36 banks = 32 + 4) to eliminate 8-way SMEM bank conflicts on m16n8k32 A loads.
    __shared__ __align__(16) uint8_t s_a[kTileM][144];
    __shared__ uint32_t s_sa4[kTileM];
    __shared__ uint4 s_b[kNTiles][8][5];
    __shared__ uint32_t s_bs[kNTiles][8];
    __shared__ uint32_t s_gt[kTileM];

    const MoeCsrWorkTile tile = tiles[ti];
    const uint32_t eid = tile.eid;
    const uint32_t cnt = tile.cnt;
    const uint32_t csr_off = tile.csr_off;
    const uint32_t latent_blocks = latent_dim >> 5;
    const uint32_t inter_blocks = local_expert_inter >> 5;
    const uint32_t packed_latent = latent_dim >> 1;
    const uint32_t cta_n0 = blockIdx.x * kTileN;
    if (cta_n0 >= local_expert_inter) return;

    if (threadIdx.x < kTileM) {
        s_gt[threadIdx.x] = (threadIdx.x < cnt) ? csr_tok[csr_off + threadIdx.x] : 0U;
    }
    __syncthreads();

    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t wid_m = wid / kNWarps;
    const uint32_t wid_n = wid % kNWarps;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid = lane & 3U;

    constexpr uint32_t kBPasses = (kNTiles + 7U) / 8U;
    constexpr uint32_t kLoadPasses = (kTileM * 8U) / 256U;
    const uint32_t r_sub = lane >> 2;
    const uint32_t c_u4 = lane & 3U;
    const uint32_t n_it4 = latent_blocks >> 2;

    uint4 pre_a[kLoadPasses];
    #pragma unroll
    for (uint32_t pass = 0U; pass < kLoadPasses; ++pass) {
        const uint32_t idx = pass * 256U + threadIdx.x;
        const uint32_t r = idx >> 3;
        const uint32_t c16 = idx & 7U;
        pre_a[pass] =
            (n_it4 > 0U && r < cnt)
                ? reinterpret_cast<const uint4*>(all_lat_fp8 + static_cast<size_t>(s_gt[r]) * latent_dim)[c16]
                : make_uint4(0U, 0U, 0U, 0U);
    }
    uint4 pre[kBPasses];
    #pragma unroll
    for (uint32_t bp = 0U; bp < kBPasses; ++bp) {
        const uint32_t nt = bp * 8U + wid;
        const uint32_t nr = cta_n0 + nt * 8U + r_sub;
        if (n_it4 > 0U && nt < kNTiles && nr < local_expert_inter) {
            const uint8_t* w1_row = experts_w1_mxfp4 + (static_cast<size_t>(eid) * local_expert_inter + nr) * packed_latent;
            pre[bp] = moe_ld_u4_cs(reinterpret_cast<const uint4*>(w1_row) + c_u4);
        } else {
            pre[bp] = make_uint4(0U, 0U, 0U, 0U);
        }
    }

    uint32_t d[kNTilesPerWarp][4][4] = {};

    for (uint32_t it = 0U; it < n_it4; ++it) {
        const uint32_t cur_blk = it << 2;
        uint8_t* const sa_store =
            &s_a[0][0] + static_cast<uint32_t>(threadIdx.x >> 3) * 144U +
            static_cast<uint32_t>(threadIdx.x & 7U) * 16U;
        #pragma unroll
        for (uint32_t pass = 0U; pass < kLoadPasses; ++pass) {
            *reinterpret_cast<uint4*>(sa_store + pass * (32U * 144U)) = pre_a[pass];
        }
        if (threadIdx.x < kTileM) {
            uint32_t sa4 = 0x7f7f7f7fU;
            if (threadIdx.x < cnt) {
                const uint8_t* sp = all_lat_scale + static_cast<size_t>(s_gt[threadIdx.x]) * latent_blocks + cur_blk;
                sa4 = ((reinterpret_cast<uintptr_t>(sp) & 3ULL) == 0ULL)
                          ? *reinterpret_cast<const uint32_t*>(sp)
                          : (static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8) |
                             (static_cast<uint32_t>(sp[2]) << 16) | (static_cast<uint32_t>(sp[3]) << 24));
            }
            s_sa4[threadIdx.x] = sa4;
        }
        #pragma unroll
        for (uint32_t bp = 0U; bp < kBPasses; ++bp) {
            const uint32_t nt = bp * 8U + wid;
            if (nt < kNTiles) {
                s_b[nt][r_sub][c_u4] = pre[bp];
                if (lane < 8U) {
                    const uint32_t sc_nr = cta_n0 + nt * 8U + lane;
                    s_bs[nt][lane] = (sc_nr < local_expert_inter)
                                         ? fetch_cute_ue8m0_x4(experts_w1_scale, eid, sc_nr, cur_blk, local_expert_inter, latent_blocks)
                                         : 0x7f7f7f7fU;
                }
            }
        }
        __syncthreads();

        if (it + 1U < n_it4) {
            const uint32_t next_blk = (it + 1U) << 2;
            #pragma unroll
            for (uint32_t pass = 0U; pass < kLoadPasses; ++pass) {
                const uint32_t idx = pass * 256U + threadIdx.x;
                const uint32_t r = idx >> 3;
                const uint32_t c16 = idx & 7U;
                pre_a[pass] =
                    (r < cnt)
                        ? reinterpret_cast<const uint4*>(all_lat_fp8 + static_cast<size_t>(s_gt[r]) * latent_dim + (next_blk << 5))[c16]
                        : make_uint4(0U, 0U, 0U, 0U);
            }
            #pragma unroll
            for (uint32_t bp = 0U; bp < kBPasses; ++bp) {
                const uint32_t nt = bp * 8U + wid;
                const uint32_t nr = cta_n0 + nt * 8U + r_sub;
                if (nt < kNTiles && nr < local_expert_inter) {
                    const uint8_t* w1_row = experts_w1_mxfp4 + (static_cast<size_t>(eid) * local_expert_inter + nr) * packed_latent;
                    pre[bp] = moe_ld_u4_cs(reinterpret_cast<const uint4*>(w1_row + (next_blk << 4)) + c_u4);
                }
            }
        }

        const uint32_t m_off = wid_m * 64U;
        const uint32_t nt0 = wid_n * kNTilesPerWarp;

        #pragma unroll
        for (uint32_t s = 0U; s < 4U; ++s) {
            const uint32_t k0 = (s << 5) + (tid << 2);
            const uint16_t bid = static_cast<uint16_t>(s);

            uint32_t b0[kNTilesPerWarp], b1[kNTilesPerWarp];
            #pragma unroll
            for (uint32_t ni = 0U; ni < kNTilesPerWarp; ++ni) {
                const uint4 bv = s_b[nt0 + ni][gid][s];
                moe_expand_e2m1x8_prmt((tid & 2U) ? bv.y : bv.x, (tid & 2U) ? bv.w : bv.z, tid, b0[ni], b1[ni]);
            }

            #pragma unroll
            for (uint32_t mt = 0U; mt < 4U; ++mt) {
                if (m_off + mt * 16U < cnt) {
                    const uint32_t rm = m_off + mt * 16U + gid;
                    uint32_t a_reg[4];
                    a_reg[0] = *reinterpret_cast<const uint32_t*>(&s_a[rm][k0]);
                    a_reg[1] = *reinterpret_cast<const uint32_t*>(&s_a[rm + 8U][k0]);
                    a_reg[2] = *reinterpret_cast<const uint32_t*>(&s_a[rm][k0 + 16U]);
                    a_reg[3] = *reinterpret_cast<const uint32_t*>(&s_a[rm + 8U][k0 + 16U]);
                    const uint32_t sfa_v =
                        (tid == 0U) ? static_cast<volatile const uint32_t*>(&s_sa4[rm])[0]
                                    : ((tid == 1U) ? static_cast<volatile const uint32_t*>(&s_sa4[rm + 8U])[0]
                                                   : 0x7f7f7f7fU);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                    #pragma unroll
                    for (uint32_t ni = 0U; ni < kNTilesPerWarp; ++ni) {
                        const uint32_t sfb_v =
                            (tid == 0U) ? static_cast<volatile const uint32_t*>(&s_bs[nt0 + ni][gid])[0]
                                        : 0x7f7f7f7fU;
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%12, 0}, %11, {%12, 0};\n"
                            : "+r"(d[ni][mt][0]), "+r"(d[ni][mt][1]), "+r"(d[ni][mt][2]), "+r"(d[ni][mt][3])
                            : "r"(a_reg[0]), "r"(a_reg[1]), "r"(a_reg[2]), "r"(a_reg[3]),
                              "r"(b0[ni]), "r"(b1[ni]), "r"(sfa_v), "r"(sfb_v), "h"(bid)
                        );
                    }
#endif
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: reuse s_a (8..32 KiB) as float s_epi[kMSubGroups * 16][kTileN], write CONTIGUOUS CSR order!
    constexpr uint32_t kEpiRows = kMSubGroups * 16U;
    constexpr uint32_t kBlocks32PerTileN = kTileN >> 5;
    float (*s_epi)[kTileN] = reinterpret_cast<float(*)[kTileN]>(&s_a[0][0]);

    for (uint32_t mt = 0U; mt < 4U; ++mt) {
        if (mt * 16U >= cnt) break;
        const uint32_t r_sub_base = wid_m * 64U + mt * 16U;
        const uint32_t epi_base = wid_m * 16U;
        if (r_sub_base < cnt) {
            #pragma unroll
            for (uint32_t ni = 0U; ni < kNTilesPerWarp; ++ni) {
                const uint32_t col_in_tile = (wid_n * kNTilesPerWarp + ni) * 8U + (tid << 1);
                s_epi[epi_base + gid][col_in_tile + 0U] =
                    ((r_sub_base + gid) < cnt && (cta_n0 + col_in_tile + 0U) < local_expert_inter)
                        ? moe_clamped_relu2_f32(__uint_as_float(d[ni][mt][0]), clamp_scale)
                        : 0.0f;
                s_epi[epi_base + gid][col_in_tile + 1U] =
                    ((r_sub_base + gid) < cnt && (cta_n0 + col_in_tile + 1U) < local_expert_inter)
                        ? moe_clamped_relu2_f32(__uint_as_float(d[ni][mt][1]), clamp_scale)
                        : 0.0f;
                s_epi[epi_base + gid + 8U][col_in_tile + 0U] =
                    ((r_sub_base + gid + 8U) < cnt && (cta_n0 + col_in_tile + 0U) < local_expert_inter)
                        ? moe_clamped_relu2_f32(__uint_as_float(d[ni][mt][2]), clamp_scale)
                        : 0.0f;
                s_epi[epi_base + gid + 8U][col_in_tile + 1U] =
                    ((r_sub_base + gid + 8U) < cnt && (cta_n0 + col_in_tile + 1U) < local_expert_inter)
                        ? moe_clamped_relu2_f32(__uint_as_float(d[ni][mt][3]), clamp_scale)
                        : 0.0f;
            }
        }
        __syncthreads();

        for (uint32_t q_idx = wid; q_idx < kEpiRows * kBlocks32PerTileN; q_idx += 8U) {
            const uint32_t er = q_idx / kBlocks32PerTileN;
            const uint32_t b32 = q_idx % kBlocks32PerTileN;
            const uint32_t tile_row = (er / 16U) * 64U + mt * 16U + (er % 16U);
            const uint32_t col_glob = cta_n0 + (b32 << 5);
            if (tile_row < cnt && col_glob < local_expert_inter) {
                const size_t csr_pos = static_cast<size_t>(csr_off + tile_row);
                warp_quantize_lane_mxfp8_cs(
                    s_epi[er][(b32 << 5) + lane],
                    out_inter_fp8 + csr_pos * local_expert_inter + col_glob,
                    out_inter_scale + csr_pos * inter_blocks + (col_glob >> 5),
                    lane
                );
            }
        }
        __syncthreads();
    }
}

template <uint32_t kTileM, uint32_t kMSubGroups, uint32_t kNWarps, bool kAtomicCombine = false, uint32_t kNTilesPerWarp = 2U>
__global__ void __launch_bounds__(256, 2) sm121_moe_tc_csr_w2_kernel(
    const uint8_t* __restrict__ all_inter_fp8,
    const uint8_t* __restrict__ all_inter_scale,
    const MoeCsrWorkTile* __restrict__ tiles,
    const uint32_t* __restrict__ num_tiles_d,
    const uint32_t* __restrict__ csr_tok,
    const uint32_t* __restrict__ csr_slot,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ experts_w2_mxfp4,
    const uint8_t* __restrict__ experts_w2_scale,
    uint32_t latent_dim,
    uint32_t local_expert_inter,
    float* __restrict__ out_f32
) {
    static_assert(kMSubGroups * kNWarps == 8U, "8 warps per CTA");
    static_assert(kTileM == kMSubGroups * 64U, "64 M-rows per M-subgroup");
    constexpr uint32_t kNTiles = kNWarps * kNTilesPerWarp;
    constexpr uint32_t kTileN = kNTiles * 8U;

    const uint32_t ti = blockIdx.y;
    if (ti >= *num_tiles_d) return;

    // Pad stride 128 -> 144 bytes (36 banks = 32 + 4) to eliminate 8-way SMEM bank conflicts on m16n8k32 A loads.
    __shared__ __align__(16) uint8_t s_a[kTileM][144];
    __shared__ uint32_t s_sa4[kTileM];
    __shared__ uint4 s_b[kNTiles][8][5];
    __shared__ uint32_t s_bs[kNTiles][8];
    __shared__ uint32_t s_idx[kTileM];
    __shared__ float s_gw[kTileM];

    const MoeCsrWorkTile tile = tiles[ti];
    const uint32_t eid = tile.eid;
    const uint32_t cnt = tile.cnt;
    const uint32_t csr_off = tile.csr_off;
    const uint32_t inter_blocks = local_expert_inter >> 5;
    const uint32_t packed_inter = local_expert_inter >> 1;
    const uint32_t cta_n0 = blockIdx.x * kTileN;
    if (cta_n0 >= latent_dim) return;

    if (threadIdx.x < kTileM) {
        if (threadIdx.x < cnt) {
            const uint32_t slot = csr_slot[csr_off + threadIdx.x];
            if constexpr (kAtomicCombine) {
                s_idx[threadIdx.x] = csr_tok[csr_off + threadIdx.x];
                s_gw[threadIdx.x] = topk_weights[slot];
            } else {
                s_idx[threadIdx.x] = slot;
            }
        } else {
            s_idx[threadIdx.x] = 0U;
            if constexpr (kAtomicCombine) {
                s_gw[threadIdx.x] = 0.0f;
            }
        }
    }
    __syncthreads();

    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t wid_m = wid / kNWarps;
    const uint32_t wid_n = wid % kNWarps;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid = lane & 3U;

    constexpr uint32_t kBPasses = (kNTiles + 7U) / 8U;
    constexpr uint32_t kLoadPasses = (kTileM * 8U) / 256U;
    const uint32_t r_sub = lane >> 2;
    const uint32_t c_u4 = lane & 3U;
    const uint32_t n_it4 = inter_blocks >> 2;

    uint4 pre_a[kLoadPasses];
    #pragma unroll
    for (uint32_t pass = 0U; pass < kLoadPasses; ++pass) {
        const uint32_t idx = pass * 256U + threadIdx.x;
        const uint32_t r = idx >> 3;
        const uint32_t c16 = idx & 7U;
        pre_a[pass] =
            (n_it4 > 0U && r < cnt)
                ? moe_ld_u4_cs(reinterpret_cast<const uint4*>(all_inter_fp8 + static_cast<size_t>(csr_off + r) * local_expert_inter) + c16)
                : make_uint4(0U, 0U, 0U, 0U);
    }
    uint4 pre[kBPasses];
    #pragma unroll
    for (uint32_t bp = 0U; bp < kBPasses; ++bp) {
        const uint32_t nt = bp * 8U + wid;
        const uint32_t nr = cta_n0 + nt * 8U + r_sub;
        if (n_it4 > 0U && nt < kNTiles && nr < latent_dim) {
            const uint8_t* w2_row = experts_w2_mxfp4 + (static_cast<size_t>(eid) * latent_dim + nr) * packed_inter;
            pre[bp] = moe_ld_u4_cs(reinterpret_cast<const uint4*>(w2_row) + c_u4);
        } else {
            pre[bp] = make_uint4(0U, 0U, 0U, 0U);
        }
    }

    uint32_t d[kNTilesPerWarp][4][4] = {};

    for (uint32_t it = 0U; it < n_it4; ++it) {
        const uint32_t cur_blk = it << 2;
        uint8_t* const sa_store =
            &s_a[0][0] + static_cast<uint32_t>(threadIdx.x >> 3) * 144U +
            static_cast<uint32_t>(threadIdx.x & 7U) * 16U;
        #pragma unroll
        for (uint32_t pass = 0U; pass < kLoadPasses; ++pass) {
            *reinterpret_cast<uint4*>(sa_store + pass * (32U * 144U)) = pre_a[pass];
        }
        if (threadIdx.x < kTileM) {
            uint32_t sa4 = 0x7f7f7f7fU;
            if (threadIdx.x < cnt) {
                const uint8_t* sp = all_inter_scale + static_cast<size_t>(csr_off + threadIdx.x) * inter_blocks + cur_blk;
                sa4 = *reinterpret_cast<const uint32_t*>(sp);
            }
            s_sa4[threadIdx.x] = sa4;
        }
        #pragma unroll
        for (uint32_t bp = 0U; bp < kBPasses; ++bp) {
            const uint32_t nt = bp * 8U + wid;
            if (nt < kNTiles) {
                s_b[nt][r_sub][c_u4] = pre[bp];
                if (lane < 8U) {
                    const uint32_t sc_nr = cta_n0 + nt * 8U + lane;
                    s_bs[nt][lane] = (sc_nr < latent_dim)
                                         ? fetch_cute_ue8m0_x4(experts_w2_scale, eid, sc_nr, cur_blk, latent_dim, inter_blocks)
                                         : 0x7f7f7f7fU;
                }
            }
        }
        __syncthreads();

        if (it + 1U < n_it4) {
            const uint32_t next_blk = (it + 1U) << 2;
            #pragma unroll
            for (uint32_t pass = 0U; pass < kLoadPasses; ++pass) {
                const uint32_t idx = pass * 256U + threadIdx.x;
                const uint32_t r = idx >> 3;
                const uint32_t c16 = idx & 7U;
                pre_a[pass] =
                    (r < cnt)
                        ? moe_ld_u4_cs(reinterpret_cast<const uint4*>(all_inter_fp8 + static_cast<size_t>(csr_off + r) * local_expert_inter + (next_blk << 5)) + c16)
                        : make_uint4(0U, 0U, 0U, 0U);
            }
            #pragma unroll
            for (uint32_t bp = 0U; bp < kBPasses; ++bp) {
                const uint32_t nt = bp * 8U + wid;
                const uint32_t nr = cta_n0 + nt * 8U + r_sub;
                if (nt < kNTiles && nr < latent_dim) {
                    const uint8_t* w2_row = experts_w2_mxfp4 + (static_cast<size_t>(eid) * latent_dim + nr) * packed_inter;
                    pre[bp] = moe_ld_u4_cs(reinterpret_cast<const uint4*>(w2_row + (next_blk << 4)) + c_u4);
                }
            }
        }

        const uint32_t m_off = wid_m * 64U;
        const uint32_t nt0 = wid_n * kNTilesPerWarp;

        #pragma unroll
        for (uint32_t s = 0U; s < 4U; ++s) {
            const uint32_t k0 = (s << 5) + (tid << 2);
            const uint16_t bid = static_cast<uint16_t>(s);

            uint32_t b0[kNTilesPerWarp], b1[kNTilesPerWarp];
            #pragma unroll
            for (uint32_t ni = 0U; ni < kNTilesPerWarp; ++ni) {
                const uint4 bv = s_b[nt0 + ni][gid][s];
                moe_expand_e2m1x8_prmt((tid & 2U) ? bv.y : bv.x, (tid & 2U) ? bv.w : bv.z, tid, b0[ni], b1[ni]);
            }

            #pragma unroll
            for (uint32_t mt = 0U; mt < 4U; ++mt) {
                if (m_off + mt * 16U < cnt) {
                    const uint32_t rm = m_off + mt * 16U + gid;
                    uint32_t a_reg[4];
                    a_reg[0] = *reinterpret_cast<const uint32_t*>(&s_a[rm][k0]);
                    a_reg[1] = *reinterpret_cast<const uint32_t*>(&s_a[rm + 8U][k0]);
                    a_reg[2] = *reinterpret_cast<const uint32_t*>(&s_a[rm][k0 + 16U]);
                    a_reg[3] = *reinterpret_cast<const uint32_t*>(&s_a[rm + 8U][k0 + 16U]);
                    const uint32_t sfa_v =
                        (tid == 0U) ? static_cast<volatile const uint32_t*>(&s_sa4[rm])[0]
                                    : ((tid == 1U) ? static_cast<volatile const uint32_t*>(&s_sa4[rm + 8U])[0]
                                                   : 0x7f7f7f7fU);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                    #pragma unroll
                    for (uint32_t ni = 0U; ni < kNTilesPerWarp; ++ni) {
                        const uint32_t sfb_v =
                            (tid == 0U) ? static_cast<volatile const uint32_t*>(&s_bs[nt0 + ni][gid])[0]
                                        : 0x7f7f7f7fU;
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%12, 0}, %11, {%12, 0};\n"
                            : "+r"(d[ni][mt][0]), "+r"(d[ni][mt][1]), "+r"(d[ni][mt][2]), "+r"(d[ni][mt][3])
                            : "r"(a_reg[0]), "r"(a_reg[1]), "r"(a_reg[2]), "r"(a_reg[3]),
                              "r"(b0[ni]), "r"(b1[ni]), "r"(sfa_v), "r"(sfb_v), "h"(bid)
                        );
                    }
#endif
                }
            }
        }
        __syncthreads();
    }

    const uint32_t m_off = wid_m * 64U;
    if (m_off >= cnt) return;
    #pragma unroll
    for (uint32_t ni = 0U; ni < kNTilesPerWarp; ++ni) {
        const uint32_t c0 = cta_n0 + (wid_n * kNTilesPerWarp + ni) * 8U + (tid << 1);
        const uint32_t c1 = c0 + 1U;
        if (c0 < latent_dim) {
            #pragma unroll
            for (uint32_t mt = 0U; mt < 4U; ++mt) {
                const uint32_t r_lo = m_off + mt * 16U + gid;
                const uint32_t r_hi = r_lo + 8U;
                if (r_lo < cnt) {
                    const size_t dst_off = static_cast<size_t>(s_idx[r_lo]) * latent_dim;
                    if constexpr (kAtomicCombine) {
                        const float w = s_gw[r_lo];
                        if (c1 < latent_dim) {
                            moe_atomic_add_f32x2(&out_f32[dst_off + c0], w * __uint_as_float(d[ni][mt][0]), w * __uint_as_float(d[ni][mt][1]));
                        } else {
                            atomicAdd(&out_f32[dst_off + c0], w * __uint_as_float(d[ni][mt][0]));
                        }
                    } else {
                        out_f32[dst_off + c0] = __uint_as_float(d[ni][mt][0]);
                        if (c1 < latent_dim) out_f32[dst_off + c1] = __uint_as_float(d[ni][mt][1]);
                    }
                }
                if (r_hi < cnt) {
                    const size_t dst_off = static_cast<size_t>(s_idx[r_hi]) * latent_dim;
                    if constexpr (kAtomicCombine) {
                        const float w = s_gw[r_hi];
                        if (c1 < latent_dim) {
                            moe_atomic_add_f32x2(&out_f32[dst_off + c0], w * __uint_as_float(d[ni][mt][2]), w * __uint_as_float(d[ni][mt][3]));
                        } else {
                            atomicAdd(&out_f32[dst_off + c0], w * __uint_as_float(d[ni][mt][2]));
                        }
                    } else {
                        out_f32[dst_off + c0] = __uint_as_float(d[ni][mt][2]);
                        if (c1 < latent_dim) out_f32[dst_off + c1] = __uint_as_float(d[ni][mt][3]);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Wave 5D: Clean-Room Lossless (0-ULP) ReLU^2-Sparse Column-Major MoE W2 (w2_col)
//   - w2_col layout:       [E, N_inter, K_latent / 2] uint8 (384 B = 12 DRAM sectors/neuron)
//   - w2_col_scale layout: [E, N_inter / 32, K_latent] uint8 (contiguous UE8M0 block scales)
//   - Steady-state extra VRAM: 0 B (replaces w2_row & CuTe 6D w2_scale in-place per layer)
// ============================================================================

__global__ void __launch_bounds__(256, 4) sm121_moe_pack_w2_col_weights_kernel(
    const uint8_t* __restrict__ src_w2_row,
    uint8_t* __restrict__ dst_w2_col,
    uint32_t K_src,
    uint32_t N_src,
    uint32_t K_dst,
    uint32_t N_dst
) {
    __shared__ uint8_t s_nib[32][33];

    const uint32_t tile_n = blockIdx.x;
    const uint32_t tile_k = blockIdx.y;
    const uint32_t e = blockIdx.z;
    const uint32_t n0 = tile_n << 5U;
    const uint32_t k0 = tile_k << 5U;
    const uint32_t src_packed_n = N_src >> 1U;
    const uint32_t dst_packed_k = K_dst >> 1U;

    const uint8_t* src_e = src_w2_row + static_cast<size_t>(e) * K_src * src_packed_n;
    uint8_t* dst_e = dst_w2_col + static_cast<size_t>(e) * N_dst * dst_packed_k;

    #pragma unroll
    for (uint32_t pass = 0U; pass < 2U; ++pass) {
        const uint32_t idx = pass * 256U + threadIdx.x;
        const uint32_t rk = idx >> 4U;
        const uint32_t cb = idx & 15U;
        const uint32_t gk = k0 + rk;
        const uint32_t gnb = (tile_n << 4U) + cb;
        const uint8_t raw = (gk < K_src && gnb < src_packed_n)
            ? src_e[static_cast<size_t>(gk) * src_packed_n + gnb]
            : 0U;
        s_nib[rk][(cb << 1U) + 0U] = raw & 0xFU;
        s_nib[rk][(cb << 1U) + 1U] = raw >> 4U;
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t pass = 0U; pass < 2U; ++pass) {
        const uint32_t idx = pass * 256U + threadIdx.x;
        const uint32_t rn = idx >> 4U;
        const uint32_t ck2 = idx & 15U;
        const uint32_t gn = n0 + rn;
        const uint32_t gk2 = (tile_k << 4U) + ck2;
        if (gn < N_dst && gk2 < dst_packed_k) {
            const uint8_t lo = s_nib[(ck2 << 1U) + 0U][rn];
            const uint8_t hi = s_nib[(ck2 << 1U) + 1U][rn];
            dst_e[static_cast<size_t>(gn) * dst_packed_k + gk2] =
                static_cast<uint8_t>(lo | (hi << 4U));
        }
    }
}

__global__ void __launch_bounds__(256, 4) sm121_moe_pack_w2_col_scales_linear_kernel(
    const uint8_t* __restrict__ src_scale_lin,
    uint8_t* __restrict__ dst_w2_col_scale,
    uint32_t K_src,
    uint32_t B_src,
    uint32_t K_dst,
    uint32_t B_dst
) {
    __shared__ uint8_t s_sc[32][33];

    const uint32_t tile_b = blockIdx.x;
    const uint32_t tile_k = blockIdx.y;
    const uint32_t e = blockIdx.z;
    const uint32_t b0 = tile_b << 5U;
    const uint32_t k0 = tile_k << 5U;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t wid = threadIdx.x >> 5U;

    const uint8_t* src_e = src_scale_lin + static_cast<size_t>(e) * K_src * B_src;
    uint8_t* dst_e = dst_w2_col_scale + static_cast<size_t>(e) * B_dst * K_dst;

    #pragma unroll
    for (uint32_t r = wid; r < 32U; r += 8U) {
        const uint32_t gk = k0 + r;
        const uint32_t gb = b0 + lane;
        s_sc[r][lane] = (gk < K_src && gb < B_src)
            ? src_e[static_cast<size_t>(gk) * B_src + gb]
            : 127U;
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t r = wid; r < 32U; r += 8U) {
        const uint32_t gb = b0 + r;
        const uint32_t gk = k0 + lane;
        if (gb < B_dst && gk < K_dst) {
            dst_e[static_cast<size_t>(gb) * K_dst + gk] = s_sc[lane][r];
        }
    }
}

__global__ void __launch_bounds__(256, 4) sm121_moe_pack_w2_col_scales_cute_kernel(
    const uint8_t* __restrict__ src_scale_cute,
    uint8_t* __restrict__ dst_w2_col_scale,
    uint32_t K_dst,
    uint32_t B_dst
) {
    const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t e = blockIdx.z;
    if (k >= K_dst || b >= B_dst) return;
    dst_w2_col_scale[(static_cast<size_t>(e) * B_dst + b) * K_dst + k] =
        src_scale_cute[cute_mma_scale_index(e, k, b, K_dst, B_dst)];
}

template <uint32_t kColsPerCta, uint32_t kPassSlots, bool kGroupedMode = false>
__global__ void __launch_bounds__(128, 4) sm121_moe_relu2_sparse_w2_col_kernel(
    const uint8_t* __restrict__ all_inter_fp8,
    const uint8_t* __restrict__ all_inter_scale,
    const uint32_t* __restrict__ num_groups_d,
    const uint32_t* __restrict__ group_eid,
    const uint32_t* __restrict__ tile_start,
    const uint32_t* __restrict__ group_cnt,
    const uint32_t* __restrict__ slot_indices,
    const uint8_t* __restrict__ experts_w2_col,
    const uint8_t* __restrict__ experts_w2_col_scale,
    uint32_t latent_dim,
    uint32_t local_expert_inter,
    float* __restrict__ out_slot_w2
) {
    static_assert(kColsPerCta == 64U || kColsPerCta == 256U, "kColsPerCta must be 64 or 256");
    constexpr uint32_t kWarps = 4U;
    constexpr uint32_t kOutputsPerLane = kColsPerCta >> 5U; // 2 or 8
    constexpr uint32_t kMaxTileSlots = kGroupedMode ? kMoeDecodeMaxTokens : 16U;

    const uint32_t g_idx = blockIdx.y;
    if (g_idx >= *num_groups_d) return;
    const uint32_t col_cta = blockIdx.x * kColsPerCta;
    if (col_cta >= latent_dim) return;

    __shared__ uint32_t s_gs[kMaxTileSlots];
    __shared__ float s_warp_sum[kWarps][kColsPerCta];

    const uint32_t eid = group_eid[g_idx];
    const uint32_t cnt = group_cnt[g_idx];
    if (cnt == 0U) return;

    if constexpr (kGroupedMode) {
        if (threadIdx.x < kMaxTileSlots) {
            s_gs[threadIdx.x] = (threadIdx.x < cnt)
                ? slot_indices[g_idx * kMoeDecodeMaxTokens + threadIdx.x]
                : 0U;
        }
    } else {
        const uint32_t t_start = tile_start[g_idx];
        if (threadIdx.x < kMaxTileSlots) {
            s_gs[threadIdx.x] = (threadIdx.x < cnt)
                ? slot_indices[t_start + threadIdx.x]
                : 0U;
        }
    }
    __syncthreads();

    const uint32_t wid = threadIdx.x >> 5U;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t inter_blocks = local_expert_inter >> 5U;
    const uint32_t packed_k = latent_dim >> 1U;
    const uint32_t out_col0 = col_cta + lane * kOutputsPerLane;
    const bool col_valid = (out_col0 < latent_dim);

    for (uint32_t slot_base = 0U; slot_base < cnt; slot_base += kPassSlots) {
        const uint32_t pass_cnt = ((cnt - slot_base) < kPassSlots) ? (cnt - slot_base) : kPassSlots;
        float acc[kPassSlots][kOutputsPerLane];
        #pragma unroll
        for (uint32_t r = 0U; r < kPassSlots; ++r) {
            #pragma unroll
            for (uint32_t j = 0U; j < kOutputsPerLane; ++j) {
                acc[r][j] = 0.0f;
            }
        }

        for (uint32_t b = wid; b < inter_blocks; b += kWarps) {
            const uint32_t n_lane = (b << 5U) + lane;
            uint32_t lane_nz = 0U;
            float lane_act[kPassSlots];
            #pragma unroll
            for (uint32_t r = 0U; r < kPassSlots; ++r) {
                if (r < pass_cnt) {
                    const size_t sl = static_cast<size_t>(s_gs[slot_base + r]);
                    const uint8_t fp8_b = all_inter_fp8[sl * local_expert_inter + n_lane];
                    const uint32_t mag7 = static_cast<uint32_t>(fp8_b) & 0x7FU;
                    lane_nz |= mag7;
                    lane_act[r] = (mag7 != 0U)
                        ? (m5_e4m3_to_f32(fp8_b) * m5_ue8m0_to_f32(all_inter_scale[sl * inter_blocks + b]))
                        : 0.0f;
                } else {
                    lane_act[r] = 0.0f;
                }
            }

            uint32_t mask = __ballot_sync(0xFFFFFFFFU, lane_nz != 0U);
            if (mask == 0U) continue;

            float sb[kOutputsPerLane];
            const uint8_t* wsc_ptr =
                experts_w2_col_scale + (static_cast<size_t>(eid) * inter_blocks + b) * latent_dim + out_col0;
            if constexpr (kOutputsPerLane == 2U) {
                const uint32_t sc2 = col_valid
                    ? static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(wsc_ptr))
                    : 0x7F7FU;
                sb[0] = 0.5f * m5_ue8m0_to_f32(static_cast<uint8_t>(sc2 & 0xFFU));
                sb[1] = 0.5f * m5_ue8m0_to_f32(static_cast<uint8_t>((sc2 >> 8U) & 0xFFU));
            } else {
                const uint2 sc8 = col_valid
                    ? *reinterpret_cast<const uint2*>(wsc_ptr)
                    : make_uint2(0x7F7F7F7FU, 0x7F7F7F7FU);
                #pragma unroll
                for (uint32_t i = 0U; i < 4U; ++i) {
                    sb[i] = 0.5f * m5_ue8m0_to_f32(static_cast<uint8_t>((sc8.x >> (i * 8U)) & 0xFFU));
                    sb[4U + i] = 0.5f * m5_ue8m0_to_f32(static_cast<uint8_t>((sc8.y >> (i * 8U)) & 0xFFU));
                }
            }

            while (mask != 0U) {
                const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                mask &= (mask - 1U);
                const uint32_t n = (b << 5U) + bit;

                float a_val[kPassSlots];
                #pragma unroll
                for (uint32_t r = 0U; r < kPassSlots; ++r) {
                    a_val[r] = __shfl_sync(0xFFFFFFFFU, lane_act[r], static_cast<int>(bit));
                }

                const uint8_t* w_ptr =
                    experts_w2_col + (static_cast<size_t>(eid) * local_expert_inter + n) * packed_k + (out_col0 >> 1U);
                float w_f[kOutputsPerLane];
                if constexpr (kOutputsPerLane == 2U) {
                    const uint32_t wb = col_valid ? static_cast<uint32_t>(__ldg(w_ptr)) : 0U;
                    w_f[0] = m5_e2m1_x2_to_f32(wb & 0xFU) * sb[0];
                    w_f[1] = m5_e2m1_x2_to_f32(wb >> 4U) * sb[1];
                } else {
                    const uint32_t wb4 = col_valid
                        ? m5_ldg_l1na_u32(reinterpret_cast<const uint32_t*>(w_ptr))
                        : 0U;
                    #pragma unroll
                    for (uint32_t i = 0U; i < 4U; ++i) {
                        const uint32_t bi = (wb4 >> (i * 8U)) & 0xFFU;
                        w_f[2U * i + 0U] = m5_e2m1_x2_to_f32(bi & 0xFU) * sb[2U * i + 0U];
                        w_f[2U * i + 1U] = m5_e2m1_x2_to_f32(bi >> 4U) * sb[2U * i + 1U];
                    }
                }

                #pragma unroll
                for (uint32_t r = 0U; r < kPassSlots; ++r) {
                    #pragma unroll
                    for (uint32_t j = 0U; j < kOutputsPerLane; ++j) {
                        acc[r][j] = fmaf(a_val[r], w_f[j], acc[r][j]);
                    }
                }
            }
        }

        for (uint32_t r = 0U; r < pass_cnt; ++r) {
            #pragma unroll
            for (uint32_t j = 0U; j < kOutputsPerLane; ++j) {
                s_warp_sum[wid][lane * kOutputsPerLane + j] = acc[r][j];
            }
            __syncthreads();
            const size_t slot_off = static_cast<size_t>(s_gs[slot_base + r]) * latent_dim;
            for (uint32_t c = threadIdx.x; c < kColsPerCta; c += 128U) {
                if (col_cta + c < latent_dim) {
                    out_slot_w2[slot_off + col_cta + c] =
                        (s_warp_sum[0][c] + s_warp_sum[1][c]) +
                        (s_warp_sum[2][c] + s_warp_sum[3][c]);
                }
            }
            if (r + 1U < pass_cnt || slot_base + kPassSlots < cnt) {
                __syncthreads();
            }
        }
    }
}

template <bool kAtomicCombine>
__global__ void __launch_bounds__(128, 4) sm121_moe_relu2_sparse_csr_w2_col_kernel(
    const uint8_t* __restrict__ all_inter_fp8,
    const uint8_t* __restrict__ all_inter_scale,
    const MoeCsrWorkTile* __restrict__ tiles,
    const uint32_t* __restrict__ num_tiles_d,
    const uint32_t* __restrict__ csr_tok,
    const uint32_t* __restrict__ csr_slot,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ experts_w2_col,
    const uint8_t* __restrict__ experts_w2_col_scale,
    uint32_t latent_dim,
    uint32_t local_expert_inter,
    float* __restrict__ out_f32
) {
    constexpr uint32_t kColsPerCta = 256U;
    constexpr uint32_t kPassSlots = 8U;
    constexpr uint32_t kWarps = 4U;
    constexpr uint32_t kOutputsPerLane = 8U;

    const uint32_t ti = blockIdx.y;
    if (ti >= *num_tiles_d) return;
    const uint32_t col_cta = blockIdx.x * kColsPerCta;
    if (col_cta >= latent_dim) return;

    __shared__ float s_warp_sum[kWarps][kColsPerCta];

    const MoeCsrWorkTile tile = tiles[ti];
    const uint32_t eid = tile.eid;
    const uint32_t cnt = tile.cnt;
    const uint32_t csr_off = tile.csr_off;
    if (cnt == 0U) return;

    const uint32_t wid = threadIdx.x >> 5U;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t inter_blocks = local_expert_inter >> 5U;
    const uint32_t packed_k = latent_dim >> 1U;
    const uint32_t out_col0 = col_cta + lane * kOutputsPerLane;
    const bool col_valid = (out_col0 < latent_dim);

    for (uint32_t slot_base = 0U; slot_base < cnt; slot_base += kPassSlots) {
        const uint32_t pass_cnt = ((cnt - slot_base) < kPassSlots) ? (cnt - slot_base) : kPassSlots;
        float acc[kPassSlots][kOutputsPerLane];
        #pragma unroll
        for (uint32_t r = 0U; r < kPassSlots; ++r) {
            #pragma unroll
            for (uint32_t j = 0U; j < kOutputsPerLane; ++j) {
                acc[r][j] = 0.0f;
            }
        }

        for (uint32_t b = wid; b < inter_blocks; b += kWarps) {
            const uint32_t n_lane = (b << 5U) + lane;
            uint32_t lane_nz = 0U;
            float lane_act[kPassSlots];
            #pragma unroll
            for (uint32_t r = 0U; r < kPassSlots; ++r) {
                if (r < pass_cnt) {
                    const size_t csr_pos = static_cast<size_t>(csr_off + slot_base + r);
                    const uint8_t fp8_b = all_inter_fp8[csr_pos * local_expert_inter + n_lane];
                    const uint32_t mag7 = static_cast<uint32_t>(fp8_b) & 0x7FU;
                    lane_nz |= mag7;
                    lane_act[r] = (mag7 != 0U)
                        ? (m5_e4m3_to_f32(fp8_b) * m5_ue8m0_to_f32(all_inter_scale[csr_pos * inter_blocks + b]))
                        : 0.0f;
                } else {
                    lane_act[r] = 0.0f;
                }
            }

            uint32_t mask = __ballot_sync(0xFFFFFFFFU, lane_nz != 0U);
            if (mask == 0U) continue;

            float sb[kOutputsPerLane];
            const uint8_t* wsc_ptr =
                experts_w2_col_scale + (static_cast<size_t>(eid) * inter_blocks + b) * latent_dim + out_col0;
            const uint2 sc8 = col_valid
                ? *reinterpret_cast<const uint2*>(wsc_ptr)
                : make_uint2(0x7F7F7F7FU, 0x7F7F7F7FU);
            #pragma unroll
            for (uint32_t i = 0U; i < 4U; ++i) {
                sb[i] = 0.5f * m5_ue8m0_to_f32(static_cast<uint8_t>((sc8.x >> (i * 8U)) & 0xFFU));
                sb[4U + i] = 0.5f * m5_ue8m0_to_f32(static_cast<uint8_t>((sc8.y >> (i * 8U)) & 0xFFU));
            }

            while (mask != 0U) {
                const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                mask &= (mask - 1U);
                const uint32_t n = (b << 5U) + bit;

                float a_val[kPassSlots];
                #pragma unroll
                for (uint32_t r = 0U; r < kPassSlots; ++r) {
                    a_val[r] = __shfl_sync(0xFFFFFFFFU, lane_act[r], static_cast<int>(bit));
                }

                const uint8_t* w_ptr =
                    experts_w2_col + (static_cast<size_t>(eid) * local_expert_inter + n) * packed_k + (out_col0 >> 1U);
                const uint32_t wb4 = col_valid
                    ? m5_ldg_l1na_u32(reinterpret_cast<const uint32_t*>(w_ptr))
                    : 0U;
                float w_f[kOutputsPerLane];
                #pragma unroll
                for (uint32_t i = 0U; i < 4U; ++i) {
                    const uint32_t bi = (wb4 >> (i * 8U)) & 0xFFU;
                    w_f[2U * i + 0U] = m5_e2m1_x2_to_f32(bi & 0xFU) * sb[2U * i + 0U];
                    w_f[2U * i + 1U] = m5_e2m1_x2_to_f32(bi >> 4U) * sb[2U * i + 1U];
                }

                #pragma unroll
                for (uint32_t r = 0U; r < kPassSlots; ++r) {
                    #pragma unroll
                    for (uint32_t j = 0U; j < kOutputsPerLane; ++j) {
                        acc[r][j] = fmaf(a_val[r], w_f[j], acc[r][j]);
                    }
                }
            }
        }

        for (uint32_t r = 0U; r < pass_cnt; ++r) {
            #pragma unroll
            for (uint32_t j = 0U; j < kOutputsPerLane; ++j) {
                s_warp_sum[wid][lane * kOutputsPerLane + j] = acc[r][j];
            }
            __syncthreads();
            const uint32_t csr_pos = csr_off + slot_base + r;
            const uint32_t slot = csr_slot[csr_pos];
            if constexpr (kAtomicCombine) {
                const float gw = topk_weights[slot];
                const size_t dst_off = static_cast<size_t>(csr_tok[csr_pos]) * latent_dim;
                for (uint32_t c = threadIdx.x; c < kColsPerCta; c += 128U) {
                    if (col_cta + c < latent_dim) {
                        const float sum =
                            (s_warp_sum[0][c] + s_warp_sum[1][c]) +
                            (s_warp_sum[2][c] + s_warp_sum[3][c]);
                        atomicAdd(&out_f32[dst_off + col_cta + c], gw * sum);
                    }
                }
            } else {
                const size_t dst_off = static_cast<size_t>(slot) * latent_dim;
                for (uint32_t c = threadIdx.x; c < kColsPerCta; c += 128U) {
                    if (col_cta + c < latent_dim) {
                        out_f32[dst_off + col_cta + c] =
                            (s_warp_sum[0][c] + s_warp_sum[1][c]) +
                            (s_warp_sum[2][c] + s_warp_sum[3][c]);
                    }
                }
            }
            if (r + 1U < pass_cnt || slot_base + kPassSlots < cnt) {
                __syncthreads();
            }
        }
    }
}

__global__ void sm121_moe_cast_f32_to_bf16_vec4_kernel(
    const float* __restrict__ src_f32,
    uint16_t* __restrict__ dst_bf16,
    size_t num_vec4,
    uint32_t k_vec4,
    size_t out_stride_m
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_vec4) return;
    const float4 v = reinterpret_cast<const float4*>(src_f32)[idx];
    uint2 out;
    out.x = static_cast<uint32_t>(f32_to_bf16_u16(v.x)) | (static_cast<uint32_t>(f32_to_bf16_u16(v.y)) << 16);
    out.y = static_cast<uint32_t>(f32_to_bf16_u16(v.z)) | (static_cast<uint32_t>(f32_to_bf16_u16(v.w)) << 16);
    if (out_stride_m == (static_cast<size_t>(k_vec4) << 2)) {
        reinterpret_cast<uint2*>(dst_bf16)[idx] = out;
    } else {
        const size_t row = idx / k_vec4;
        const size_t col4 = (idx - row * k_vec4) << 2;
        *reinterpret_cast<uint2*>(dst_bf16 + row * out_stride_m + col4) = out;
    }
}

// Deterministic slot-order FP32 top-k combine -> BF16 output (supports strided output for zero-copy packed AR)
template <typename IdT>
__global__ void sm121_moe_combine_topk_bf16_kernel(
    const IdT* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const float* __restrict__ slot_w2,
    uint32_t num_tokens,
    uint32_t num_experts,
    uint32_t latent_dim,
    uint32_t topk,
    uint16_t* __restrict__ out_bf16,
    size_t out_stride_m
) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (d >= latent_dim || t >= num_tokens) return;

    float acc = 0.0f;
    const size_t base_slot = static_cast<size_t>(t) * topk;
    for (uint32_t k = 0U; k < topk; ++k) {
        const size_t slot = base_slot + k;
        const int64_t raw_eid = static_cast<int64_t>(topk_ids[slot]);
        if (raw_eid >= 0 && raw_eid < static_cast<int64_t>(num_experts)) {
            acc = fmaf(topk_weights[slot], slot_w2[slot * latent_dim + d], acc);
        }
    }
    out_bf16[static_cast<size_t>(t) * out_stride_m + d] = f32_to_bf16_u16(acc);
}

template <typename IdT>
__global__ void __launch_bounds__(256, 4) sm121_moe_combine_topk_bf16_vec4_kernel(
    const IdT* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const float* __restrict__ slot_w2,
    uint32_t num_tokens,
    uint32_t num_experts,
    uint32_t latent_dim,
    uint32_t topk,
    uint16_t* __restrict__ out_bf16,
    size_t out_stride_m
) {
    const uint32_t d4 = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
    const uint32_t t = blockIdx.y;
    if (d4 >= latent_dim || t >= num_tokens) return;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    const size_t base_slot = static_cast<size_t>(t) * topk;
    for (uint32_t k = 0U; k < topk; ++k) {
        const size_t slot = base_slot + k;
        const int64_t raw_eid = static_cast<int64_t>(topk_ids[slot]);
        if (raw_eid >= 0 && raw_eid < static_cast<int64_t>(num_experts)) {
            const float w = topk_weights[slot];
            const float4 v = *reinterpret_cast<const float4*>(slot_w2 + slot * latent_dim + d4);
            acc0 = fmaf(w, v.x, acc0);
            acc1 = fmaf(w, v.y, acc1);
            acc2 = fmaf(w, v.z, acc2);
            acc3 = fmaf(w, v.w, acc3);
        }
    }
    uint2 packed;
    packed.x = static_cast<uint32_t>(f32_to_bf16_u16(acc0)) | (static_cast<uint32_t>(f32_to_bf16_u16(acc1)) << 16);
    packed.y = static_cast<uint32_t>(f32_to_bf16_u16(acc2)) | (static_cast<uint32_t>(f32_to_bf16_u16(acc3)) << 16);
    *reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(t) * out_stride_m + d4) = packed;
}

inline bool is_stream_capturing(cudaStream_t st) noexcept {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &status) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return status != cudaStreamCaptureStatusNone;
}


// ============================================================================
// Wave 5B: SM121 2-Stage 2D-TMA (SWIZZLE_64B) + ldmatrix.x4 + L2-Resident
//          Ordered-Ticket Deterministic FP32 Combine MoE Prefill Kernels
// ============================================================================

constexpr uint32_t kMoeTmaMaxW2Slices = 4U;
constexpr uint32_t kMoeTmaDefaultSliceCap = 16896U;
constexpr uint32_t kMoeTmaRouterDefaultSliceCap = 8448U;
constexpr uint32_t kMoeTmaRouterDefaultMaxM = 1536U;

inline void compute_moe_tma_w2_slices(
    uint32_t M,
    uint32_t slice_cap,
    uint32_t& n_slices,
    uint32_t& slice_len
) noexcept {
    if (slice_cap == 0U) slice_cap = kMoeTmaDefaultSliceCap;
    uint32_t ns = (M + slice_cap - 1U) / slice_cap;
    if (ns < 1U) ns = 1U;
    if (ns > kMoeTmaMaxW2Slices) ns = kMoeTmaMaxW2Slices;
    n_slices = ns;
    slice_len = (M + ns - 1U) / ns;
}

inline bool get_moe_2d_tmap(
    const void* ptr,
    uint64_t total_rows,
    uint32_t k_bytes,
    CUtensorMap& out
) {
    if (ptr == nullptr ||
        ((reinterpret_cast<uintptr_t>(ptr) & 15ULL) != 0ULL) ||
        k_bytes < 64U || ((k_bytes & 63U) != 0U) ||
        total_rows < 128ULL || ((total_rows & 127ULL) != 0ULL) ||
        total_rows > (1ULL << 32)) {
        return false;
    }
    struct TmapKey {
        const void* p;
        uint64_t rows;
        uint32_t kb;
        bool operator==(const TmapKey& o) const noexcept {
            return p == o.p && rows == o.rows && kb == o.kb;
        }
    };
    struct TmapHash {
        size_t operator()(const TmapKey& k) const noexcept {
            return (reinterpret_cast<uintptr_t>(k.p) >> 4) ^
                   (static_cast<size_t>(k.rows) * 2654435761ULL) ^
                   (static_cast<size_t>(k.kb) << 12);
        }
    };
    struct alignas(64) AlignedTmap {
        CUtensorMap tm;
    };
    static std::mutex mu;
    static std::unordered_map<TmapKey, AlignedTmap, TmapHash> cache;
    const TmapKey key{ptr, total_rows, k_bytes};
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = cache.find(key);
        if (it != cache.end()) {
            out = it->second.tm;
            return true;
        }
    }
    using EncodeFn = CUresult (*)(
        CUtensorMap*,
        CUtensorMapDataType,
        cuuint32_t,
        void*,
        const cuuint64_t*,
        const cuuint64_t*,
        const cuuint32_t*,
        const cuuint32_t*,
        CUtensorMapInterleave,
        CUtensorMapSwizzle,
        CUtensorMapL2promotion,
        CUtensorMapFloatOOBfill
    );
    static EncodeFn encode_fn = []() noexcept -> EncodeFn {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult st{};
        if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fp, cudaEnableDefault, &st) ==
                cudaSuccess &&
            st == cudaDriverEntryPointSuccess) {
            return reinterpret_cast<EncodeFn>(fp);
        }
        (void)cudaGetLastError();
        return nullptr;
    }();
    if (encode_fn == nullptr) {
        return false;
    }
    const cuuint64_t gdim[2] = {
        static_cast<cuuint64_t>(k_bytes),
        static_cast<cuuint64_t>(total_rows)
    };
    const cuuint64_t gstr[1] = {static_cast<cuuint64_t>(k_bytes)};
    const cuuint32_t bdim[2] = {64U, 128U};
    const cuuint32_t estr[2] = {1U, 1U};
    alignas(64) CUtensorMap tm{};
    const CUresult rc = encode_fn(
        &tm,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        2U,
        const_cast<void*>(ptr),
        gdim,
        gstr,
        bdim,
        estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_64B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    if (rc != CUDA_SUCCESS) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(mu);
        AlignedTmap wrapped{};
        wrapped.tm = tm;
        cache.emplace(key, wrapped);
    }
    out = tm;
    return true;
}

M5_DEVICE uint32_t m5_smem_u32(const void* p) noexcept {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
#else
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p));
#endif
}

M5_DEVICE float m5_fadd_rn(float x, float y) noexcept {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(x, y);
#else
    return x + y;
#endif
}

M5_DEVICE uint64_t m5_l2_policy(int pri) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t p = 0ULL;
    if (pri == 1) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    } else if (pri == 2) {
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    } else {
        asm volatile("createpolicy.fractional.L2::evict_first.L2::evict_normal.b64 %0, 0.0;" : "=l"(p));
    }
    return p;
#else
    (void)pri;
    return 0ULL;
#endif
}

M5_DEVICE void m5_cp_async16_cg_pol(uint32_t dst_smem, const void* src_gmem, bool pred, uint64_t pol) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
        :: "r"(dst_smem), "l"(src_gmem), "r"(pred ? 16 : 0), "l"(pol)
        : "memory"
    );
#else
    (void)dst_smem;
    (void)src_gmem;
    (void)pred;
    (void)pol;
#endif
}

M5_DEVICE void m5_cp_async_commit() noexcept;
template <int N>
M5_DEVICE void m5_cp_async_wait() noexcept;

M5_DEVICE void m5_mbar_init(uint64_t* m, uint32_t cnt) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(m5_smem_u32(m)), "r"(cnt) : "memory");
#else
    (void)m;
    (void)cnt;
#endif
}

M5_DEVICE void m5_mbar_expect_tx(uint64_t* m, uint32_t tx_bytes) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
        :: "r"(m5_smem_u32(m)), "r"(tx_bytes)
        : "memory"
    );
#else
    (void)m;
    (void)tx_bytes;
#endif
}

M5_DEVICE void m5_mbar_wait(uint64_t* m, uint32_t parity) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t addr = m5_smem_u32(m);
    asm volatile(
        "{\n .reg .pred P1;\n M5_MBAR_W_%=:\n"
        " mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
        " @!P1 bra M5_MBAR_W_%=;\n}\n"
        :: "r"(addr), "r"(parity)
        : "memory"
    );
#else
    (void)m;
    (void)parity;
#endif
}

M5_DEVICE void m5_tma_load_2d(
    uint32_t smem_dst,
    const CUtensorMap* tmap,
    uint32_t mbar_addr,
    int32_t c0,
    int32_t c1
) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%3, %4}], [%2];\n"
        :: "r"(smem_dst), "l"(tmap), "r"(mbar_addr), "r"(c0), "r"(c1)
        : "memory"
    );
#else
    (void)smem_dst;
    (void)tmap;
    (void)mbar_addr;
    (void)c0;
    (void)c1;
#endif
}

M5_DEVICE void m5_e2m1x8_expand(uint32_t pk, uint32_t& b0, uint32_t& b1) noexcept {
    const uint32_t lo = (pk & 0x0F0F0F0FU) << 2;
    const uint32_t hi = (pk & 0xF0F0F0F0U) >> 2;
    b0 = __byte_perm(lo, hi, 0x5140U);
    b1 = __byte_perm(lo, hi, 0x7362U);
}

M5_DEVICE void m5_transpose_e2m1_8x8_and_expand(
    uint32_t row_w,
    uint32_t g,
    uint32_t& b0,
    uint32_t& b1
) noexcept {
    const uint32_t p1 = __shfl_xor_sync(0xFFFFFFFFU, row_w, 4);
    const uint32_t s1 = ((g & 1U) == 0U)
        ? ((row_w & 0x0F0F0F0FU) | ((p1 & 0x0F0F0F0FU) << 4U))
        : (((p1 >> 4U) & 0x0F0F0F0FU) | (row_w & 0xF0F0F0F0U));
    const uint32_t p2 = __shfl_xor_sync(0xFFFFFFFFU, s1, 8);
    const uint32_t s2 = __byte_perm(s1, p2, ((g & 2U) == 0U) ? 0x6240U : 0x3715U);
    const uint32_t p3 = __shfl_xor_sync(0xFFFFFFFFU, s2, 16);
    const uint32_t pk = __byte_perm(s2, p3, ((g & 4U) == 0U) ? 0x5410U : 0x3276U);
    m5_e2m1x8_expand(pk, b0, b1);
}

M5_DEVICE uint16_t moe_clamped_relu2_bf16_u16(float x, float clamp_scale) noexcept {
    const float t = clamp_scale * moe_fast_tanh(x * (1.0f / clamp_scale));
    const float c_bf16 = bf16_u16_to_f32(f32_to_bf16_u16(t));
    const float r = (c_bf16 > 0.0f) ? c_bf16 : 0.0f;
    return f32_to_bf16_u16(r * r);
}

M5_DEVICE float4 m5_ldg_cg_f4(const float4* p, uint64_t pol) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    float4 r;
    asm volatile(
        "ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
        : "l"(p), "l"(pol)
        : "memory"
    );
    return r;
#else
    (void)pol;
    return *p;
#endif
}

M5_DEVICE void m5_stg_cg_f4(float4* p, float4 v, uint64_t pol) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
        :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol)
        : "memory"
    );
#else
    (void)pol;
    *p = v;
#endif
}

M5_DEVICE void m5_stg64_pol(void* p, uint2 v, uint64_t pol) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
        :: "l"(p), "r"(v.x), "r"(v.y), "l"(pol)
        : "memory"
    );
#else
    (void)pol;
    *reinterpret_cast<uint2*>(p) = v;
#endif
}

M5_DEVICE uint32_t m5_ld_acq_gpu_u32(const uint32_t* p) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *static_cast<const volatile uint32_t*>(p);
#endif
}

M5_DEVICE void m5_st_rel_gpu_u32(uint32_t* p, uint32_t v) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *static_cast<volatile uint32_t*>(p) = v;
#endif
}

M5_DEVICE void m5_fence_acq_rel_gpu() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
#else
    __threadfence();
#endif
}

template <typename IdT, bool kQuantizeBf16>
__global__ void sm121_moe_count_sliced_and_quant_kernel(
    const uint16_t* __restrict__ in_bf16,
    const IdT* __restrict__ topk_ids,
    uint32_t num_tokens,
    uint32_t latent_dim,
    uint32_t num_experts,
    uint32_t topk,
    uint32_t n_slices,
    uint32_t slice_len,
    bool dedup_per_token,
    uint8_t* __restrict__ out_lat_fp8,
    uint8_t* __restrict__ out_lat_scale,
    uint32_t* __restrict__ slice_exp_counts
) {
    const uint32_t t = blockIdx.x;
    if (t >= num_tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;

    if constexpr (kQuantizeBf16) {
        const uint32_t latent_blocks = latent_dim >> 5;
        const uint16_t* src_row = in_bf16 + static_cast<size_t>(t) * latent_dim;
        uint8_t* fp8_row = out_lat_fp8 + static_cast<size_t>(t) * latent_dim;
        uint8_t* sc_row = out_lat_scale + static_cast<size_t>(t) * latent_blocks;
        for (uint32_t b = wid; b < latent_blocks; b += 8U) {
            const float val = bf16_u16_to_f32(src_row[(b << 5) + lane]);
            warp_quantize_lane_mxfp8(val, fp8_row + (b << 5), sc_row + b, lane);
        }
    }

    // Deduplicate expert IDs per token only when ordered-ticket scatter merges duplicates;
    // router-order combine preserves 1:1 per-slot (tok, k) routes identically to CSR/decode.
    __shared__ uint32_t seen[kMoeMaxTopK];
    if (tid == 0U) {
        const uint32_t s = (n_slices <= 1U) ? 0U : (t / slice_len);
        uint32_t* cnt_base = slice_exp_counts + static_cast<size_t>(s) * num_experts;
        const size_t row_base = static_cast<size_t>(t) * topk;
        if (!dedup_per_token) {
            for (uint32_t k = 0U; k < topk && k < kMoeMaxTopK; ++k) {
                const int64_t raw_eid = static_cast<int64_t>(topk_ids[row_base + k]);
                if (raw_eid < 0 || raw_eid >= static_cast<int64_t>(num_experts)) continue;
                atomicAdd(&cnt_base[static_cast<uint32_t>(raw_eid)], 1U);
            }
        } else {
            uint32_t n_seen = 0U;
            for (uint32_t k = 0U; k < topk && k < kMoeMaxTopK; ++k) {
                const int64_t raw_eid = static_cast<int64_t>(topk_ids[row_base + k]);
                if (raw_eid < 0 || raw_eid >= static_cast<int64_t>(num_experts)) continue;
                const uint32_t eid = static_cast<uint32_t>(raw_eid);
                bool dup = false;
                for (uint32_t j = 0U; j < n_seen; ++j) {
                    if (seen[j] == eid) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    seen[n_seen++] = eid;
                    atomicAdd(&cnt_base[eid], 1U);
                }
            }
        }
    }
}

// Single-CTA planner:
//   - Scans slice_exp_counts[0..n_slices-1][0..E-1] -> cursor[s*E + e] & total cnt[e]
//   - Emits 4-bucket m16-LPT descending tiles128_w1 (cnt > 64) + tiles64_w1 (1 <= cnt <= 64)
//   - Emits ascending-expert tiles128_w2 per slice [wt0..wt1) for deadlock-free ordered-ticket W2
//   - Resets work_ctrs[0..n_ctrs-1] and n_zero_toks[0] = 0
__global__ void __launch_bounds__(256) sm121_moe_tma_build_plan_kernel(
    const uint32_t* __restrict__ slice_exp_counts,
    uint32_t num_experts,
    uint32_t n_slices,
    bool descending_w1,
    bool descending_w2,
    uint32_t* __restrict__ slice_cursor,
    MoeCsrWorkTile* __restrict__ tiles128_w1,
    MoeCsrWorkTile* __restrict__ tiles64_w1,
    uint32_t* __restrict__ w1_counts,     // [2]: [0]=n128_w1, [1]=n64_w1
    MoeCsrWorkTile* __restrict__ tiles128_w2,
    uint32_t* __restrict__ w2_slice_offs, // [kMoeTmaMaxW2Slices + 1]
    uint32_t* __restrict__ work_ctrs,
    uint32_t n_work_ctrs,
    uint32_t* __restrict__ n_zero_toks
) {
    __shared__ uint32_t s_tot[kMoeMaxExperts];
    __shared__ uint32_t s_off[kMoeMaxExperts];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_bw2[4];
    __shared__ uint32_t s_pw2[4];

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;

    for (uint32_t i = tid; i < n_work_ctrs; i += 256U) {
        work_ctrs[i] = 0U;
    }
    if (tid == 0U) {
        *n_zero_toks = 0U;
    }

    if (num_experts <= kMoeMaxExperts) {
        for (uint32_t e = tid; e < num_experts; e += 256U) {
            uint32_t sum = 0U;
            for (uint32_t s = 0U; s < n_slices; ++s) {
                sum += slice_exp_counts[static_cast<size_t>(s) * num_experts + e];
            }
            s_tot[e] = sum;
        }
        __syncthreads();

        const uint32_t w_lo = wid * 256U;
        const uint32_t w_hi = (w_lo + 256U < num_experts) ? (w_lo + 256U) : num_experts;
        uint32_t run = 0U;
        for (uint32_t base = w_lo; base < w_hi; base += 32U) {
            const uint32_t idx = base + lane;
            const uint32_t val = (idx < w_hi) ? s_tot[idx] : 0U;
            uint32_t scan = val;
            #pragma unroll
            for (uint32_t d = 1U; d < 32U; d <<= 1U) {
                const uint32_t n = __shfl_up_sync(0xFFFFFFFFU, scan, d);
                if (lane >= d) scan += n;
            }
            if (idx < w_hi) {
                s_off[idx] = run + scan - val;
            }
            run += __shfl_sync(0xFFFFFFFFU, scan, 31);
        }
        if (lane == 0U) {
            s_warp_tot[wid] = (w_lo < num_experts) ? run : 0U;
        }
        __syncthreads();

        if (wid == 0U) {
            const uint32_t wv = (lane < 8U) ? s_warp_tot[lane] : 0U;
            uint32_t ws = wv;
            #pragma unroll
            for (uint32_t d = 1U; d < 8U; d <<= 1U) {
                const uint32_t n = __shfl_up_sync(0xFFFFFFFFU, ws, d);
                if (lane >= d) ws += n;
            }
            if (lane < 8U) {
                s_warp_tot[lane] = ws - wv;
            }
        }
        __syncthreads();

        const uint32_t w_base = s_warp_tot[wid];
        for (uint32_t e = w_lo + lane; e < w_hi; e += 32U) {
            const uint32_t base_e = s_off[e] + w_base;
            s_off[e] = base_e;
            uint32_t cur = base_e;
            for (uint32_t s = 0U; s < n_slices; ++s) {
                slice_cursor[static_cast<size_t>(s) * num_experts + e] = cur;
                cur += slice_exp_counts[static_cast<size_t>(s) * num_experts + e];
            }
        }
        __syncthreads();

        // Warp 0 lane 0 builds W1 tiles (4-bucket LPT descending); Warp 1 lane 0 builds ascending W2 slice tiles.
        if (wid == 0U && lane == 0U) {
            uint32_t n128 = 0U;
            uint32_t n64 = 0U;
            if (descending_w1) {
                uint32_t b128[4] = {0U, 0U, 0U, 0U};
                uint32_t b64[4] = {0U, 0U, 0U, 0U};
                for (uint32_t e = 0U; e < num_experts; ++e) {
                    const uint32_t c = s_tot[e];
                    uint32_t sub = 0U;
                    while (c - sub > 64U) {
                        const uint32_t cnt = (c - sub < 128U) ? (c - sub) : 128U;
                        ++b128[(128U - cnt) >> 4U];
                        sub += cnt;
                    }
                    if (sub < c) {
                        ++b64[(64U - (c - sub)) >> 4U];
                    }
                }
                uint32_t p128[4] = {0U, 0U, 0U, 0U};
                uint32_t p64[4] = {0U, 0U, 0U, 0U};
                #pragma unroll
                for (uint32_t bk = 1U; bk < 4U; ++bk) {
                    p128[bk] = p128[bk - 1U] + b128[bk - 1U];
                    p64[bk] = p64[bk - 1U] + b64[bk - 1U];
                }
                n128 = p128[3] + b128[3];
                n64 = p64[3] + b64[3];
                for (uint32_t e = 0U; e < num_experts; ++e) {
                    const uint32_t c = s_tot[e];
                    const uint32_t off = s_off[e];
                    uint32_t sub = 0U;
                    while (c - sub > 64U) {
                        const uint32_t cnt = (c - sub < 128U) ? (c - sub) : 128U;
                        tiles128_w1[p128[(128U - cnt) >> 4U]++] = MoeCsrWorkTile{e, off + sub, cnt};
                        sub += cnt;
                    }
                    if (sub < c) {
                        const uint32_t rem = c - sub;
                        tiles64_w1[p64[(64U - rem) >> 4U]++] = MoeCsrWorkTile{e, off + sub, rem};
                    }
                }
            } else {
                for (uint32_t e = 0U; e < num_experts; ++e) {
                    const uint32_t c = s_tot[e];
                    const uint32_t off = s_off[e];
                    uint32_t sub = 0U;
                    while (c - sub > 64U) {
                        const uint32_t cnt = (c - sub < 128U) ? (c - sub) : 128U;
                        tiles128_w1[n128++] = MoeCsrWorkTile{e, off + sub, cnt};
                        sub += cnt;
                    }
                    if (sub < c) {
                        tiles64_w1[n64++] = MoeCsrWorkTile{e, off + sub, c - sub};
                    }
                }
            }
            w1_counts[0] = n128;
            w1_counts[1] = n64;
        } else if (wid == 1U && lane == 0U) {
            uint32_t nt_w2 = 0U;
            for (uint32_t s = 0U; s < n_slices; ++s) {
                w2_slice_offs[s] = nt_w2;
                if (descending_w2) {
                    s_bw2[0] = 0U; s_bw2[1] = 0U; s_bw2[2] = 0U; s_bw2[3] = 0U;
                    for (uint32_t e = 0U; e < num_experts; ++e) {
                        const uint32_t c = slice_exp_counts[static_cast<size_t>(s) * num_experts + e];
                        for (uint32_t m0 = 0U; m0 < c; m0 += 128U) {
                            const uint32_t cnt = (c - m0 < 128U) ? (c - m0) : 128U;
                            ++s_bw2[(128U - cnt) >> 5U];
                        }
                    }
                    s_pw2[0] = nt_w2;
                    s_pw2[1] = s_pw2[0] + s_bw2[0];
                    s_pw2[2] = s_pw2[1] + s_bw2[1];
                    s_pw2[3] = s_pw2[2] + s_bw2[2];
                    nt_w2 = s_pw2[3] + s_bw2[3];
                    for (uint32_t e = 0U; e < num_experts; ++e) {
                        const uint32_t c = slice_exp_counts[static_cast<size_t>(s) * num_experts + e];
                        const uint32_t base_se = slice_cursor[static_cast<size_t>(s) * num_experts + e];
                        for (uint32_t m0 = 0U; m0 < c; m0 += 128U) {
                            const uint32_t cnt = (c - m0 < 128U) ? (c - m0) : 128U;
                            tiles128_w2[s_pw2[(128U - cnt) >> 5U]++] = MoeCsrWorkTile{e, base_se + m0, cnt};
                        }
                    }
                } else {
                    for (uint32_t e = 0U; e < num_experts; ++e) {
                        const uint32_t c = slice_exp_counts[static_cast<size_t>(s) * num_experts + e];
                        const uint32_t base_se = slice_cursor[static_cast<size_t>(s) * num_experts + e];
                        for (uint32_t m0 = 0U; m0 < c; m0 += 128U) {
                            const uint32_t cnt = (c - m0 < 128U) ? (c - m0) : 128U;
                            tiles128_w2[nt_w2++] = MoeCsrWorkTile{e, base_se + m0, cnt};
                        }
                    }
                }
            }
            w2_slice_offs[n_slices] = nt_w2;
        }
    }
}

template <typename IdT>
__global__ void __launch_bounds__(128, 2) sm121_moe_scatter_sorted_kernel(
    const IdT* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    uint32_t num_tokens,
    uint32_t num_experts,
    uint32_t topk,
    uint32_t n_slices,
    uint32_t slice_len,
    uint32_t* __restrict__ slice_cursor,
    uint32_t* __restrict__ perm_tok,
    float* __restrict__ perm_w,
    uint8_t* __restrict__ perm_slot,
    uint32_t* __restrict__ tickets,
    uint32_t* __restrict__ zero_toks,
    uint32_t* __restrict__ n_zero_toks
) {
    __shared__ uint32_t s_ex[128][kMoeMaxTopK];
    __shared__ float s_wt[128][kMoeMaxTopK];
    const uint32_t tok = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= num_tokens) return;

    const uint32_t s = (n_slices <= 1U) ? 0U : (tok / slice_len);
    const uint32_t ltok = tok - s * slice_len;
    if (s == 0U) {
        tickets[ltok] = 0U;
    }

    uint32_t* ex = s_ex[threadIdx.x];
    float* wt = s_wt[threadIdx.x];
    uint32_t nvalid = 0U;
    const size_t row_base = static_cast<size_t>(tok) * topk;
    for (uint32_t k = 0U; k < topk && k < kMoeMaxTopK; ++k) {
        const int64_t raw_eid = static_cast<int64_t>(topk_ids[row_base + k]);
        if (raw_eid < 0 || raw_eid >= static_cast<int64_t>(num_experts)) continue;
        const uint32_t eid = static_cast<uint32_t>(raw_eid);
        const float w = topk_weights[row_base + k];
        // Insertion sort in strictly ascending expert-id order (merging duplicates if any).
        uint32_t pos = nvalid;
        bool merged = false;
        for (uint32_t j = 0U; j < nvalid; ++j) {
            if (ex[j] == eid) {
                wt[j] += w;
                merged = true;
                break;
            }
            if (ex[j] > eid) {
                pos = j;
                break;
            }
        }
        if (!merged) {
            for (uint32_t j = nvalid; j > pos; --j) {
                ex[j] = ex[j - 1U];
                wt[j] = wt[j - 1U];
            }
            ex[pos] = eid;
            wt[pos] = w;
            ++nvalid;
        }
    }

    if (nvalid == 0U) {
        const uint32_t zpos = atomicAdd(n_zero_toks, 1U);
        zero_toks[zpos] = tok;
        return;
    }

    uint32_t* cur_base = slice_cursor + static_cast<size_t>(s) * num_experts;
    for (uint32_t k = 0U; k < nvalid; ++k) {
        const uint32_t dst = atomicAdd(&cur_base[ex[k]], 1U);
        perm_tok[dst] = tok;
        perm_w[dst] = wt[k];
        perm_slot[dst] = static_cast<uint8_t>((k & 0x7FU) | ((k + 1U == nvalid) ? 0x80U : 0U));
    }
}

// Wave 6C-1: Zero-sort per-slot router-order scatter for 0-ULP router-order (k = 0..topk-1) fmaf TMA combine.
template <typename IdT>
__global__ void __launch_bounds__(128, 2) sm121_moe_scatter_router_order_kernel(
    const IdT* __restrict__ topk_ids,
    uint32_t num_tokens,
    uint32_t num_experts,
    uint32_t topk,
    uint32_t n_slices,
    uint32_t slice_len,
    uint32_t* __restrict__ slice_cursor,
    uint32_t* __restrict__ perm_tok,
    uint8_t* __restrict__ perm_slot
) {
    const uint32_t tok = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= num_tokens) return;

    const uint32_t s = (n_slices <= 1U) ? 0U : (tok / slice_len);
    uint32_t* cur_base = slice_cursor + static_cast<size_t>(s) * num_experts;
    const size_t row_base = static_cast<size_t>(tok) * topk;
    for (uint32_t k = 0U; k < topk && k < kMoeMaxTopK; ++k) {
        const int64_t raw_eid = static_cast<int64_t>(topk_ids[row_base + k]);
        if (raw_eid < 0 || raw_eid >= static_cast<int64_t>(num_experts)) continue;
        const uint32_t dst = atomicAdd(&cur_base[static_cast<uint32_t>(raw_eid)], 1U);
        perm_tok[dst] = tok;
        perm_slot[dst] = static_cast<uint8_t>(k);
    }
}

// 5B-1: 2-Stage 2D-TMA (SWIZZLE_64B) + ldmatrix.x4 + Single-Pass BF16-Swizzled Epilogue MoE W1:
//   - kTileM == 128, kTileN == 256: 512 threads (16 warps: 2 M-warps x 8 N-warps, 64 acc regs/thread, 69,184 B SMEM)
//   - kTileM ==  64, kTileN == 128: 256 threads ( 8 warps: 1 M-warp  x 8 N-warps, 32 acc regs/thread, 34,624 B SMEM = 2 CTAs/SM!)
template <uint32_t kTileM, uint32_t kTileN>
__global__ void __launch_bounds__((kTileM == 128U ? 512 : 256), (kTileM == 128U ? 1 : 2))
sm121_moe_tma_w1_quant_kernel(
    const uint8_t* __restrict__ all_lat_fp8,
    const uint8_t* __restrict__ all_lat_scale,
    const MoeCsrWorkTile* __restrict__ tiles,
    const uint32_t* __restrict__ num_tiles_d,
    const uint32_t* __restrict__ perm_tok,
    const uint8_t* __restrict__ experts_w1_scale,
    uint32_t latent_dim,
    uint32_t local_expert_inter,
    float clamp_scale,
    uint8_t* __restrict__ out_inter_fp8,
    uint8_t* __restrict__ out_inter_scale,
    const __grid_constant__ CUtensorMap tm_w1
) {
    static_assert((kTileM == 128U && kTileN == 256U) || (kTileM == 64U && kTileN == 128U), "Unsupported W1 TMA tile");
    constexpr uint32_t kThreads = (kTileM == 128U) ? 512U : 256U;
    constexpr uint32_t kWarps = kThreads >> 5;
    constexpr uint32_t kMWarps = kTileM >> 6;           // 2 for 128, 1 for 64
    constexpr uint32_t kNWarps = 8U;
    constexpr uint32_t kSlabs = kTileN >> 7;            // 2 for 256, 1 for 128
    constexpr uint32_t kNTilesPerWarp = kTileN / (kNWarps * 8U); // 4 for 256, 2 for 128
    constexpr uint32_t kColsPerWarp = kNTilesPerWarp * 8U;       // 32 for 256, 16 for 128
    constexpr uint32_t kStageABytes = kTileM * 128U;             // 16384 or 8192
    constexpr uint32_t kStageBBytes = kSlabs * 8192U;            // 16384 or 8192
    constexpr uint32_t kOffA = 0U;
    constexpr uint32_t kOffB = 2U * kStageABytes;
    constexpr uint32_t kOffSA = kOffB + 2U * kStageBBytes;       // 65536 or 32768 (== kTileM * kTileN * 2 B!)
    constexpr uint32_t kOffSB = kOffSA + 2U * kTileM * 4U;
    constexpr uint32_t kOffTok = kOffSB + 2U * kTileN * 4U;
    constexpr uint32_t kOffMbar = kOffTok + kTileM * 4U;

    // Zero static __shared__ so dsm starts at SMEM offset 0 (aligned for TMA SWIZZLE_64B).
    extern __shared__ __align__(128) uint8_t dsm[];

    const uint32_t ti = blockIdx.y;
    if (ti >= *num_tiles_d) return;
    const uint32_t cta_n0 = blockIdx.x * kTileN;
    if (cta_n0 >= local_expert_inter) return;

    const MoeCsrWorkTile tile = tiles[ti];
    const uint32_t eid = tile.eid;
    const uint32_t rows = tile.cnt;
    const uint32_t csr_off = tile.csr_off;
    const uint32_t latent_blocks = latent_dim >> 5;
    const uint32_t inter_blocks = local_expert_inter >> 5;
    const uint32_t n_k128 = latent_dim >> 7;

    uint8_t* smA = dsm + kOffA;
    uint8_t* smB = dsm + kOffB;
    uint16_t* sH = reinterpret_cast<uint16_t*>(dsm); // [kTileM * kTileN] BF16 aliases smA + smB!
    uint32_t* smSA = reinterpret_cast<uint32_t*>(dsm + kOffSA);
    uint32_t* smSB = reinterpret_cast<uint32_t*>(dsm + kOffSB);
    uint32_t* sm_tok = reinterpret_cast<uint32_t*>(dsm + kOffTok);
    uint64_t* tma_mbar = reinterpret_cast<uint64_t*>(dsm + kOffMbar);

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3U;
    const uint32_t mw = (kMWarps == 2U) ? (warp >> 3) : 0U;
    const uint32_t nw = warp & 7U;
    const uint32_t sl = (kSlabs == 2U) ? (nw >> 2) : 0U;
    const uint32_t col_in_slab = (kSlabs == 2U) ? ((nw & 3U) * 32U) : (nw * 16U);

    if (tid == 0U) {
        m5_mbar_init(&tma_mbar[0], 1U);
        m5_mbar_init(&tma_mbar[1], 1U);
    }
    if (tid < kTileM) {
        sm_tok[tid] = (tid < rows) ? perm_tok[csr_off + tid] : 0U;
    }
    __syncthreads();

    const uint32_t smA0 = m5_smem_u32(smA);
    const uint32_t smB0 = m5_smem_u32(smB);
    const uint64_t pol_el = m5_l2_policy(2);
    const int32_t w1_row_base = static_cast<int32_t>(eid * local_expert_inter + cta_n0);

    auto issue_stage = [&](uint32_t st, uint32_t ko) {
        constexpr uint32_t kTotalA16 = kTileM * 8U;
        constexpr uint32_t kAIters = kTotalA16 / kThreads; // 2 for both <128,256> and <64,128>!
        #pragma unroll
        for (uint32_t it = 0U; it < kAIters; ++it) {
            const uint32_t u = tid + it * kThreads;
            const uint32_t r = u >> 3;
            const uint32_t c = u & 7U;
            const uint32_t sw = 16U * (r * 8U + (c ^ (r & 7U)));
            m5_cp_async16_cg_pol(
                smA0 + st * kStageABytes + sw,
                all_lat_fp8 + static_cast<size_t>(sm_tok[r]) * latent_dim + ko * 128U + 16U * c,
                r < rows,
                pol_el
            );
        }
        m5_cp_async_commit();

        if (tid == 0U) {
            const uint32_t mb_addr = m5_smem_u32(&tma_mbar[st]);
            m5_mbar_expect_tx(&tma_mbar[st], kStageBBytes);
            const int32_t c0 = static_cast<int32_t>(ko * 64U);
            m5_tma_load_2d(smB0 + st * kStageBBytes, &tm_w1, mb_addr, c0, w1_row_base);
            if constexpr (kSlabs == 2U) {
                m5_tma_load_2d(smB0 + st * kStageBBytes + 8192U, &tm_w1, mb_addr, c0, w1_row_base + 128);
            }
        }

        const uint32_t cur_blk = ko << 2;
        if (tid < kTileM) {
            uint32_t sa4 = 0x7F7F7F7FU;
            if (tid < rows) {
                const uint8_t* sp = all_lat_scale + static_cast<size_t>(sm_tok[tid]) * latent_blocks + cur_blk;
                sa4 = ((reinterpret_cast<uintptr_t>(sp) & 3ULL) == 0ULL)
                          ? *reinterpret_cast<const uint32_t*>(sp)
                          : (static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8) |
                             (static_cast<uint32_t>(sp[2]) << 16) | (static_cast<uint32_t>(sp[3]) << 24));
            }
            smSA[st * kTileM + tid] = sa4;
        }
        if (tid < kTileN) {
            const uint32_t sc_nr = cta_n0 + tid;
            smSB[st * kTileN + tid] = (sc_nr < local_expert_inter)
                ? fetch_cute_ue8m0_x4(experts_w1_scale, eid, sc_nr, cur_blk, local_expert_inter, latent_blocks)
                : 0x7F7F7F7FU;
        }
    };

    const int mt = min(4, max(0, (static_cast<int>(rows) - static_cast<int>(mw * 64U) + 15) >> 4));
    const bool warp_active = (mt > 0);
    uint32_t acc[4][kNTilesPerWarp][4] = {};
    uint32_t tma_ph = 0U;

    if (n_k128 > 0U) {
        issue_stage(0U, 0U);
        m5_cp_async_wait<0>();
        if (tid == 0U) m5_mbar_wait(&tma_mbar[0], tma_ph & 1U);
        tma_ph ^= 1U;
        __syncthreads();

        for (uint32_t ko = 0U; ko < n_k128; ++ko) {
            const uint32_t st = ko & 1U;
            if (ko + 1U < n_k128) {
                issue_stage(st ^ 1U, ko + 1U);
            }

            if (warp_active) {
                const uint8_t* A_cur = smA + st * kStageABytes;
                const uint8_t* B_cur = smB + st * kStageBBytes + sl * 8192U;
                const uint32_t* SA_cur = smSA + st * kTileM;
                const uint32_t* SB_cur = smSB + st * kTileN + sl * 128U;

                uint32_t sfa[4];
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    sfa[mi] = (mi < mt)
                        ? SA_cur[mw * 64U + static_cast<uint32_t>(mi) * 16U + g + 8U * (lane & 1U)]
                        : 0x7F7F7F7FU;
                }
                uint32_t sfb[kNTilesPerWarp];
                #pragma unroll
                for (uint32_t j = 0U; j < kNTilesPerWarp; ++j) {
                    sfb[j] = SB_cur[col_in_slab + 8U * j + g];
                }

                auto do_unit = [&](auto unit_tag) {
                    constexpr uint16_t UNIT = decltype(unit_tag)::value;
                    const uint32_t b_koff = (static_cast<uint32_t>(UNIT) ^ ((g >> 1U) & 3U)) << 4U;
                    const uint32_t vec16 = static_cast<uint32_t>(UNIT) * 2U + (lane >> 4U);
                    const uint32_t ld_r_base = mw * 64U + (lane & 15U);
                    uint32_t b0[kNTilesPerWarp], b1[kNTilesPerWarp];
                    #pragma unroll
                    for (uint32_t j = 0U; j < kNTilesPerWarp; ++j) {
                        const uint16_t* p = reinterpret_cast<const uint16_t*>(
                            B_cur + (col_in_slab + 8U * j + g) * 64U + b_koff
                        );
                        const uint32_t pk = static_cast<uint32_t>(p[t]) | (static_cast<uint32_t>(p[t + 4U]) << 16);
                        m5_e2m1x8_expand(pk, b0[j], b1[j]);
                    }
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        if (mi >= mt) break;
                        const uint32_t r_ld = ld_r_base + static_cast<uint32_t>(mi) * 16U;
                        const uint32_t addr = m5_smem_u32(A_cur + 16U * (r_ld * 8U + (vec16 ^ (r_ld & 7U))));
                        uint32_t a0 = 0U, a1 = 0U, a2 = 0U, a3 = 0U;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                        asm volatile(
                            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                            : "r"(addr)
                            : "memory"
                        );
                        #pragma unroll
                        for (uint32_t j = 0U; j < kNTilesPerWarp; ++j) {
                            asm volatile(
                                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%12, 0}, %11, {%12, 0};\n"
                                : "+r"(acc[mi][j][0]), "+r"(acc[mi][j][1]), "+r"(acc[mi][j][2]), "+r"(acc[mi][j][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                                  "r"(b0[j]), "r"(b1[j]), "r"(sfa[mi]), "r"(sfb[j]), "h"(UNIT)
                            );
                        }
#else
                        (void)a0; (void)a1; (void)a2; (void)a3;
                        (void)addr;
                        (void)sfa;
                        (void)sfb;
                        (void)b0;
                        (void)b1;
#endif
                    }
                };

                do_unit(std::integral_constant<uint16_t, 0>{});
                do_unit(std::integral_constant<uint16_t, 1>{});
                do_unit(std::integral_constant<uint16_t, 2>{});
                do_unit(std::integral_constant<uint16_t, 3>{});
            }

            if (ko + 1U < n_k128) {
                const uint32_t nst = st ^ 1U;
                m5_cp_async_wait<0>();
                if (tid == 0U) m5_mbar_wait(&tma_mbar[nst], (tma_ph >> nst) & 1U);
                tma_ph ^= (1U << nst);
                __syncthreads();
            }
        }
    }

    // Single-pass epilogue: alias dsm[0 .. kTileM * kTileN * 2] as XOR-swizzled BF16 sH[kTileM][kTileN].
    __syncthreads();
    if (warp_active) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            if (mi >= mt) break;
            const uint32_t r0 = mw * 64U + static_cast<uint32_t>(mi) * 16U + g;
            const uint32_t r1 = r0 + 8U;
            #pragma unroll
            for (uint32_t j = 0U; j < kNTilesPerWarp; ++j) {
                const uint32_t c = nw * kColsPerWarp + 8U * j + (t << 1U);
                const uint32_t c8_0 = (c >> 3U) ^ (r0 & 3U);
                const uint32_t c8_1 = (c >> 3U) ^ (r1 & 3U);
                const uint32_t sub = c & 7U;
                if (r0 < rows) {
                    const uint16_t h0 = moe_clamped_relu2_bf16_u16(__uint_as_float(acc[mi][j][0]), clamp_scale);
                    const uint16_t h1 = moe_clamped_relu2_bf16_u16(__uint_as_float(acc[mi][j][1]), clamp_scale);
                    *reinterpret_cast<uint32_t*>(&sH[r0 * kTileN + (c8_0 << 3U) + sub]) =
                        static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                }
                if (r1 < rows) {
                    const uint16_t h2 = moe_clamped_relu2_bf16_u16(__uint_as_float(acc[mi][j][2]), clamp_scale);
                    const uint16_t h3 = moe_clamped_relu2_bf16_u16(__uint_as_float(acc[mi][j][3]), clamp_scale);
                    *reinterpret_cast<uint32_t*>(&sH[r1 * kTileN + (c8_1 << 3U) + sub]) =
                        static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
                }
            }
        }
    }
    __syncthreads();

    constexpr uint32_t kBlocks32 = kTileN >> 5;
    const uint32_t total_q = rows * kBlocks32;
    for (uint32_t q = warp; q < total_q; q += kWarps) {
        const uint32_t r = q / kBlocks32;
        const uint32_t jb = q - r * kBlocks32;
        const uint32_t col_glob = cta_n0 + (jb << 5U);
        if (col_glob < local_expert_inter) {
            const uint32_t c = (jb << 5U) + lane;
            const uint32_t c_swz = (((c >> 3U) ^ (r & 3U)) << 3U) + (c & 7U);
            const float v = bf16_u16_to_f32(sH[r * kTileN + c_swz]);
            const size_t csr_pos = static_cast<size_t>(csr_off + r);
            warp_quantize_lane_mxfp8_cs(
                v,
                out_inter_fp8 + csr_pos * local_expert_inter + col_glob,
                out_inter_scale + csr_pos * inter_blocks + (col_glob >> 5U),
                lane
            );
        }
    }
}

struct MoeTmaW2BandArgs {
    const uint8_t* inter_fp8;
    const uint8_t* inter_scale;
    const uint8_t* w2_scale;
    const uint32_t* perm_tok;
    const float* perm_w;
    const uint8_t* perm_slot;
    const MoeCsrWorkTile* tiles128;
    const uint32_t* w2_slice_offs;
    uint32_t* work_ctr;
    float* band_fp32;            // [slice_rows, 256] FP32 L2-resident combine buffer (ticket mode)
    float* slot_band_fp32;       // [slice_rows * topk, 256] FP32 unscaled per-slot buffer (Wave 6C router-order mode)
    uint32_t* tickets;           // [slice_rows] uint32 (0-init, auto-reset on is_last)
    const uint32_t* zero_toks;   // [num_tokens] masked/zero-route token indices
    const uint32_t* n_zero_toks; // [1]

    // Output mode 0 (standard 2D): sp_split == 0 -> writes out_bf16[tok * out_stride_m + col_global + c]
    // Output mode 1 (TP=2 SP 3-band split): sp_split != 0 ->
    //   own_start <= tok < own_end -> own_band[(tok - own_start) * own_stride_m + c]
    //   else                       -> peer_band[(tok - peer_start) * peer_stride_m + c]
    uint16_t* out_bf16;
    size_t out_stride_m;
    uint16_t* own_band;
    size_t own_stride_m;
    uint16_t* peer_band;
    size_t peer_stride_m;
    uint32_t own_start;
    uint32_t own_end;
    uint32_t peer_start;
    uint32_t peer_end;
    int sp_split;

    const uint8_t* w2_ptr;
    uint32_t latent_dim;
    uint32_t local_expert_inter;
    uint32_t cb256;
    uint32_t tok_base;
    uint32_t tok_end;
    uint32_t slice_idx;
    uint32_t sparse_max_rows;
    uint32_t topk;
    int is_w2_col;
};

constexpr uint32_t kMoeW2OffSA   = 65536U;
constexpr uint32_t kMoeW2OffSB   = kMoeW2OffSA + 2U * 128U * 4U;   // 66560
constexpr uint32_t kMoeW2OffTok  = kMoeW2OffSB + 2U * 256U * 4U;   // 68608
constexpr uint32_t kMoeW2OffW    = kMoeW2OffTok + 128U * 4U;       // 69120
constexpr uint32_t kMoeW2OffSlot = kMoeW2OffW + 128U * 4U;         // 69632
constexpr uint32_t kMoeW2OffMbar = kMoeW2OffSlot + 128U;           // 69760 (16B aligned)
constexpr uint32_t kMoeW2Smem    = kMoeW2OffMbar + 64U;            // 69824 <= 99 KiB
static_assert(kMoeW2Smem <= 99U * 1024U, "kMoeW2Smem exceeds 99 KiB GB10 limit");

// 5B-2: Persistent 48-CTA 128x256 2-Stage 2D-TMA + L2-Resident Ordered-Ticket Full-FP32 Combine MoE W2
__global__ void __launch_bounds__(512, 1) sm121_moe_tma_w2_band_kernel(
    MoeTmaW2BandArgs a,
    const __grid_constant__ CUtensorMap tm_w2
) {
    constexpr uint32_t kTileM = 128U;
    constexpr uint32_t kTileN = 256U;

    extern __shared__ __align__(128) uint8_t dsm[];
    uint8_t* smA = dsm;                                          // [2][16384]
    uint8_t* smB = dsm + 32768U;                                 // [2][16384]
    float* sO_f32 = reinterpret_cast<float*>(dsm);               // [64 * 256] FP32 (65536 B, 2 halves!)
    uint32_t* smSA = reinterpret_cast<uint32_t*>(dsm + kMoeW2OffSA);
    uint32_t* smSB = reinterpret_cast<uint32_t*>(dsm + kMoeW2OffSB);
    uint32_t* sm_tok = reinterpret_cast<uint32_t*>(dsm + kMoeW2OffTok);
    float* sm_w = reinterpret_cast<float*>(dsm + kMoeW2OffW);
    uint8_t* sm_slot = dsm + kMoeW2OffSlot;
    uint64_t* tma_mbar = reinterpret_cast<uint64_t*>(dsm + kMoeW2OffMbar);
    uint32_t& sm_tile_id = *reinterpret_cast<uint32_t*>(dsm + kMoeW2OffMbar + 16U);

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3U;
    const uint32_t mw = warp >> 3; // 0 or 1
    const uint32_t nw = warp & 7U; // 0..7
    const uint32_t sl = nw >> 2;   // 0 or 1
    const uint32_t col_in_slab = (nw & 3U) * 32U;

    const uint32_t col_global = a.cb256 * kTileN;
    const uint64_t pol_ef = m5_l2_policy(1);
    const uint64_t pol_el = m5_l2_policy(2);

    const bool router_slot_mode = (a.slot_band_fp32 != nullptr);

    // CTA 0 zeroes any masked/zero-route tokens within [tok_base, tok_end) once per band in legacy ticket mode.
    if (!router_slot_mode && blockIdx.x == 0U) {
        const uint32_t nz = *a.n_zero_toks;
        for (uint32_t zi = 0U; zi < nz; ++zi) {
            const uint32_t ztok = a.zero_toks[zi];
            if (ztok >= a.tok_base && ztok < a.tok_end) {
                uint16_t* dst_row = nullptr;
                if (a.sp_split != 0) {
                    if (ztok >= a.own_start && ztok < a.own_end) {
                        dst_row = a.own_band + static_cast<size_t>(ztok - a.own_start) * a.own_stride_m;
                    } else if (ztok >= a.peer_start && ztok < a.peer_end) {
                        dst_row = a.peer_band + static_cast<size_t>(ztok - a.peer_start) * a.peer_stride_m;
                    }
                } else {
                    dst_row = a.out_bf16 + static_cast<size_t>(ztok) * a.out_stride_m + col_global;
                }
                if (dst_row != nullptr && tid < 64U) {
                    m5_stg64_pol(dst_row + tid * 4U, make_uint2(0U, 0U), pol_ef);
                }
            }
        }
    }

    const uint32_t wt0 = a.w2_slice_offs[a.slice_idx];
    const uint32_t nt = a.w2_slice_offs[a.slice_idx + 1U] - wt0;
    if (nt == 0U) return;

    if (tid == 0U) {
        m5_mbar_init(&tma_mbar[0], 1U);
        m5_mbar_init(&tma_mbar[1], 1U);
    }
    __syncthreads();

    const uint32_t smA0 = m5_smem_u32(smA);
    const uint32_t smB0 = m5_smem_u32(smB);
    const uint32_t inter_blocks = a.local_expert_inter >> 5;
    const uint32_t n_k128 = a.local_expert_inter >> 7;
    uint32_t tma_ph = 0U;

    while (true) {
        if (tid == 0U) {
            sm_tile_id = atomicAdd(a.work_ctr, 1U);
        }
        __syncthreads();
        const uint32_t wt = sm_tile_id;
        if (wt >= nt) break;

        const MoeCsrWorkTile tile = a.tiles128[wt0 + wt];
        const uint32_t eid = tile.eid;
        const uint32_t csr_off = tile.csr_off;
        const uint32_t rows = tile.cnt;
        const bool is_w2_col = (a.is_w2_col != 0);
        const bool use_sparse_tile =
            is_w2_col && (a.w2_ptr != nullptr) && (rows > 0U) && (rows <= a.sparse_max_rows);
        const int mt = min(4, max(0, (static_cast<int>(rows) - static_cast<int>(mw * 64U) + 15) >> 4));
        const bool warp_active = (mt > 0);
        const int32_t w2_row_base = static_cast<int32_t>(eid * a.latent_dim + col_global);
        const uint64_t pol_h = (a.cb256 + 1U < (a.latent_dim >> 8)) ? pol_el : pol_ef;

        if (tid < rows) {
            sm_tok[tid] = __ldg(a.perm_tok + csr_off + tid);
            if (!router_slot_mode) {
                sm_w[tid] = __ldg(a.perm_w + csr_off + tid);
            }
            sm_slot[tid] = __ldg(a.perm_slot + csr_off + tid);
        }

        union {
            uint32_t u[4][4][4];
            float f[8][8];
        } acc{};

        if (use_sparse_tile) {
            __syncthreads();
            const uint32_t out_col_in_band = lane * 8U;
            const uint32_t out_col_glob = col_global + out_col_in_band;
            const uint32_t packed_k = a.latent_dim >> 1U;

            for (uint32_t b = warp; b < inter_blocks; b += 16U) {
                const uint32_t n_lane = (b << 5U) + lane;
                uint32_t lane_nz = 0U;
                float lane_act[8];
                #pragma unroll
                for (uint32_t r = 0U; r < 8U; ++r) {
                    if (r < rows) {
                        const size_t csr_pos = static_cast<size_t>(csr_off + r);
                        const uint8_t fp8_b = a.inter_fp8[csr_pos * a.local_expert_inter + n_lane];
                        const uint32_t mag7 = static_cast<uint32_t>(fp8_b) & 0x7FU;
                        lane_nz |= mag7;
                        lane_act[r] = (mag7 != 0U)
                            ? (m5_e4m3_to_f32(fp8_b) * m5_ue8m0_to_f32(a.inter_scale[csr_pos * inter_blocks + b]))
                            : 0.0f;
                    } else {
                        lane_act[r] = 0.0f;
                    }
                }

                uint32_t mask = __ballot_sync(0xFFFFFFFFU, lane_nz != 0U);
                if (mask == 0U) continue;

                const uint2 sc8 = *reinterpret_cast<const uint2*>(
                    a.w2_scale + (static_cast<size_t>(eid) * inter_blocks + b) * a.latent_dim + out_col_glob
                );
                float sb[8];
                #pragma unroll
                for (uint32_t i = 0U; i < 4U; ++i) {
                    sb[i] = 0.5f * m5_ue8m0_to_f32(static_cast<uint8_t>((sc8.x >> (i * 8U)) & 0xFFU));
                    sb[4U + i] = 0.5f * m5_ue8m0_to_f32(static_cast<uint8_t>((sc8.y >> (i * 8U)) & 0xFFU));
                }

                while (mask != 0U) {
                    const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                    mask &= (mask - 1U);
                    const uint32_t n = (b << 5U) + bit;

                    const uint32_t wb4 = m5_ldg_l1na_u32(reinterpret_cast<const uint32_t*>(
                        a.w2_ptr + (static_cast<size_t>(eid) * a.local_expert_inter + n) * packed_k + (out_col_glob >> 1U)
                    ));
                    float w_f[8];
                    #pragma unroll
                    for (uint32_t i = 0U; i < 4U; ++i) {
                        const uint32_t bi = (wb4 >> (i * 8U)) & 0xFFU;
                        w_f[2U * i + 0U] = m5_e2m1_x2_to_f32(bi & 0xFU) * sb[2U * i + 0U];
                        w_f[2U * i + 1U] = m5_e2m1_x2_to_f32(bi >> 4U) * sb[2U * i + 1U];
                    }

                    #pragma unroll
                    for (uint32_t r = 0U; r < 8U; ++r) {
                        const float ar = __shfl_sync(0xFFFFFFFFU, lane_act[r], static_cast<int>(bit));
                        #pragma unroll
                        for (uint32_t j = 0U; j < 8U; ++j) {
                            acc.f[r][j] = fmaf(ar, w_f[j], acc.f[r][j]);
                        }
                    }
                }
            }

            // Stage 16-warp deterministic tree reduction in smB (dsm + 32768, disjoint from sO_f32[0..8*256]).
            float* s_red = reinterpret_cast<float*>(dsm + 32768U);
            #pragma unroll
            for (uint32_t r = 0U; r < 8U; ++r) {
                if (r >= rows) break;
                #pragma unroll
                for (uint32_t j = 0U; j < 8U; ++j) {
                    s_red[warp * kTileN + out_col_in_band + j] = acc.f[r][j];
                }
                __syncthreads();
                if (tid < kTileN) {
                    const float s0 =
                        (s_red[0U * kTileN + tid] + s_red[1U * kTileN + tid]) +
                        (s_red[2U * kTileN + tid] + s_red[3U * kTileN + tid]);
                    const float s1 =
                        (s_red[4U * kTileN + tid] + s_red[5U * kTileN + tid]) +
                        (s_red[6U * kTileN + tid] + s_red[7U * kTileN + tid]);
                    const float s2 =
                        (s_red[8U * kTileN + tid] + s_red[9U * kTileN + tid]) +
                        (s_red[10U * kTileN + tid] + s_red[11U * kTileN + tid]);
                    const float s3 =
                        (s_red[12U * kTileN + tid] + s_red[13U * kTileN + tid]) +
                        (s_red[14U * kTileN + tid] + s_red[15U * kTileN + tid]);
                    const uint32_t c_swz = (((tid >> 3U) ^ (r & 3U)) << 3U) + (tid & 7U);
                    const float sum_f32 = (s0 + s1) + (s2 + s3);
                    sO_f32[r * kTileN + c_swz] = router_slot_mode ? sum_f32 : (sum_f32 * sm_w[r]);
                }
                if (r + 1U < rows) {
                    __syncthreads();
                }
            }
        } else {
            auto issue_stage = [&](uint32_t st, uint32_t ko) {
                #pragma unroll
                for (uint32_t it = 0U; it < 2U; ++it) {
                    const uint32_t u = tid + it * 512U;
                    const uint32_t r = u >> 3;
                    const uint32_t c = u & 7U;
                    const uint32_t sw = 16U * (r * 8U + (c ^ (r & 7U)));
                    const uint32_t r_clamped = (r < rows) ? r : 0U;
                    m5_cp_async16_cg_pol(
                        smA0 + st * 16384U + sw,
                        a.inter_fp8 + static_cast<size_t>(csr_off + r_clamped) * a.local_expert_inter + ko * 128U + 16U * c,
                        r < rows,
                        pol_h
                    );
                }
                m5_cp_async_commit();

                if (tid == 0U) {
                    const uint32_t mb_addr = m5_smem_u32(&tma_mbar[st]);
                    m5_mbar_expect_tx(&tma_mbar[st], 16384U);
                    if (is_w2_col) {
                        const int32_t c0_b = static_cast<int32_t>(a.cb256 * 128U);
                        const int32_t r0_n = static_cast<int32_t>(eid * a.local_expert_inter + ko * 128U);
                        m5_tma_load_2d(smB0 + st * 16384U, &tm_w2, mb_addr, c0_b, r0_n);
                        m5_tma_load_2d(smB0 + st * 16384U + 8192U, &tm_w2, mb_addr, c0_b + 64, r0_n);
                    } else {
                        const int32_t c0 = static_cast<int32_t>(ko * 64U);
                        m5_tma_load_2d(smB0 + st * 16384U, &tm_w2, mb_addr, c0, w2_row_base);
                        m5_tma_load_2d(smB0 + st * 16384U + 8192U, &tm_w2, mb_addr, c0, w2_row_base + 128);
                    }
                }

                const uint32_t cur_blk = ko << 2;
                if (tid < kTileM) {
                    uint32_t sa4 = is_w2_col ? 0U : 0x7F7F7F7FU;
                    if (tid < rows) {
                        const uint8_t* sp = a.inter_scale + static_cast<size_t>(csr_off + tid) * inter_blocks + cur_blk;
                        sa4 = *reinterpret_cast<const uint32_t*>(sp);
                    }
                    smSA[st * kTileM + tid] = sa4;
                }
                if (tid < kTileN) {
                    const uint32_t sc_nr = col_global + tid;
                    if (sc_nr < a.latent_dim) {
                        if (is_w2_col) {
                            const size_t sb_str = a.latent_dim;
                            const uint8_t* sb_p =
                                a.w2_scale + (static_cast<size_t>(eid) * inter_blocks + cur_blk) * sb_str + sc_nr;
                            smSB[st * kTileN + tid] =
                                static_cast<uint32_t>(sb_p[0]) |
                                (static_cast<uint32_t>(sb_p[sb_str]) << 8U) |
                                (static_cast<uint32_t>(sb_p[2ULL * sb_str]) << 16U) |
                                (static_cast<uint32_t>(sb_p[3ULL * sb_str]) << 24U);
                        } else {
                            smSB[st * kTileN + tid] =
                                fetch_cute_ue8m0_x4(a.w2_scale, eid, sc_nr, cur_blk, a.latent_dim, inter_blocks);
                        }
                    } else {
                        smSB[st * kTileN + tid] = 0x7F7F7F7FU;
                    }
                }
            };

            issue_stage(0U, 0U);
            m5_cp_async_wait<0>();
            if (tid == 0U) m5_mbar_wait(&tma_mbar[0], tma_ph & 1U);
            tma_ph ^= 1U;
            __syncthreads();

            for (uint32_t ko = 0U; ko < n_k128; ++ko) {
                const uint32_t st = ko & 1U;
                if (ko + 1U < n_k128) {
                    issue_stage(st ^ 1U, ko + 1U);
                }

                if (warp_active) {
                    const uint8_t* A_cur = smA + st * 16384U;
                    const uint8_t* B_cur = smB + st * 16384U + sl * 8192U;
                    const uint32_t* SA_cur = smSA + st * kTileM;
                    const uint32_t* SB_cur = smSB + st * kTileN + sl * 128U;

                    uint32_t sfa[4];
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        sfa[mi] = (mi < mt)
                            ? SA_cur[mw * 64U + static_cast<uint32_t>(mi) * 16U + g + 8U * (lane & 1U)]
                            : (is_w2_col ? 0U : 0x7F7F7F7FU);
                    }
                    uint32_t sfb[4];
                    #pragma unroll
                    for (uint32_t j = 0U; j < 4U; ++j) {
                        sfb[j] = SB_cur[col_in_slab + 8U * j + g];
                    }

                    auto do_unit = [&](auto unit_tag) {
                        constexpr uint16_t UNIT = decltype(unit_tag)::value;
                        constexpr uint32_t kUnitShift = static_cast<uint32_t>(UNIT) * 8U;
                        if (is_w2_col) {
                            const uint32_t any_sfa =
                                ((sfa[0] | sfa[1] | sfa[2] | sfa[3]) >> kUnitShift) & 0xFFU;
                            if (__all_sync(0xFFFFFFFFU, any_sfa == 0U)) {
                                return;
                            }
                        }

                        const uint32_t vec16 = static_cast<uint32_t>(UNIT) * 2U + (lane >> 4U);
                        const uint32_t ld_r_base = mw * 64U + (lane & 15U);
                        uint32_t b0[4], b1[4];
                        if (is_w2_col) {
                            const uint32_t n_sub_load = ((g & 4U) << 2U) + (t << 2U) + (g & 3U);
                            const uint32_t r_n = (static_cast<uint32_t>(UNIT) << 5U) + n_sub_load;
                            const uint32_t swz16 = (((nw & 3U) ^ ((n_sub_load >> 1U) & 3U)) << 4U);
                            const uint4 bv4 = *reinterpret_cast<const uint4*>(B_cur + r_n * 64U + swz16);
                            m5_transpose_e2m1_8x8_and_expand(bv4.x, g, b0[0], b1[0]);
                            m5_transpose_e2m1_8x8_and_expand(bv4.y, g, b0[1], b1[1]);
                            m5_transpose_e2m1_8x8_and_expand(bv4.z, g, b0[2], b1[2]);
                            m5_transpose_e2m1_8x8_and_expand(bv4.w, g, b0[3], b1[3]);
                        } else {
                            const uint32_t b_koff = (static_cast<uint32_t>(UNIT) ^ ((g >> 1U) & 3U)) << 4U;
                            #pragma unroll
                            for (uint32_t j = 0U; j < 4U; ++j) {
                                const uint16_t* p = reinterpret_cast<const uint16_t*>(
                                    B_cur + (col_in_slab + 8U * j + g) * 64U + b_koff
                                );
                                const uint32_t pk = static_cast<uint32_t>(p[t]) | (static_cast<uint32_t>(p[t + 4U]) << 16);
                                m5_e2m1x8_expand(pk, b0[j], b1[j]);
                            }
                        }

                        #pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            if (mi >= mt) break;
                            if (is_w2_col && __all_sync(0xFFFFFFFFU, ((sfa[mi] >> kUnitShift) & 0xFFU) == 0U)) {
                                continue;
                            }
                            const uint32_t r_ld = ld_r_base + static_cast<uint32_t>(mi) * 16U;
                            const uint32_t addr = m5_smem_u32(A_cur + 16U * (r_ld * 8U + (vec16 ^ (r_ld & 7U))));
                            uint32_t a0 = 0U, a1 = 0U, a2 = 0U, a3 = 0U;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                            asm volatile(
                                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                                : "r"(addr)
                                : "memory"
                            );
                            #pragma unroll
                            for (uint32_t j = 0U; j < 4U; ++j) {
                                asm volatile(
                                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
                                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%12, 0}, %11, {%12, 0};\n"
                                    : "+r"(acc.u[mi][j][0]), "+r"(acc.u[mi][j][1]), "+r"(acc.u[mi][j][2]), "+r"(acc.u[mi][j][3])
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                                      "r"(b0[j]), "r"(b1[j]), "r"(sfa[mi]), "r"(sfb[j]), "h"(UNIT)
                                );
                            }
#else
                            (void)a0; (void)a1; (void)a2; (void)a3;
                            (void)addr;
                            (void)sfa;
                            (void)sfb;
                            (void)b0;
                            (void)b1;
#endif
                        }
                    };

                    do_unit(std::integral_constant<uint16_t, 0>{});
                    do_unit(std::integral_constant<uint16_t, 1>{});
                    do_unit(std::integral_constant<uint16_t, 2>{});
                    do_unit(std::integral_constant<uint16_t, 3>{});
                }

                if (ko + 1U < n_k128) {
                    const uint32_t nst = st ^ 1U;
                    m5_cp_async_wait<0>();
                    if (tid == 0U) m5_mbar_wait(&tma_mbar[nst], (tma_ph >> nst) & 1U);
                    tma_ph ^= (1U << nst);
                    __syncthreads();
                }
            }
        }

        // Full-FP32 2-half epilogue + L2-resident ordered-ticket deterministic combine!
        for (uint32_t half = 0U; half < 2U; ++half) {
            const uint32_t r_base = half * 64U;
            const int h_valid = min(64, max(0, static_cast<int>(rows) - static_cast<int>(r_base)));
            if (h_valid <= 0) break;

            __syncthreads();
            if (!use_sparse_tile && mw == half && warp_active) {
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    if (mi >= mt) break;
                    const uint32_t lr0 = static_cast<uint32_t>(mi) * 16U + g;
                    const uint32_t lr1 = lr0 + 8U;
                    const uint32_t gr0 = r_base + lr0;
                    const uint32_t gr1 = r_base + lr1;
                    const float w0 = (!router_slot_mode && gr0 < rows) ? sm_w[gr0] : 1.0f;
                    const float w1 = (!router_slot_mode && gr1 < rows) ? sm_w[gr1] : 1.0f;
                    #pragma unroll
                    for (uint32_t j = 0U; j < 4U; ++j) {
                        const uint32_t c = 32U * nw + 8U * j + 2U * t;
                        const uint32_t c8_0 = (c >> 3U) ^ (lr0 & 3U);
                        const uint32_t c8_1 = (c >> 3U) ^ (lr1 & 3U);
                        const uint32_t sub = c & 7U;
                        if (gr0 < rows) {
                            const float f00 = __uint_as_float(acc.u[mi][j][0]);
                            const float f01 = __uint_as_float(acc.u[mi][j][1]);
                            *reinterpret_cast<float2*>(&sO_f32[lr0 * kTileN + (c8_0 << 3U) + sub]) =
                                router_slot_mode ? make_float2(f00, f01) : make_float2(w0 * f00, w0 * f01);
                        }
                        if (gr1 < rows) {
                            const float f10 = __uint_as_float(acc.u[mi][j][2]);
                            const float f11 = __uint_as_float(acc.u[mi][j][3]);
                            *reinterpret_cast<float2*>(&sO_f32[lr1 * kTileN + (c8_1 << 3U) + sub]) =
                                router_slot_mode ? make_float2(f10, f11) : make_float2(w1 * f10, w1 * f11);
                        }
                    }
                }
            }
            __syncthreads();

            if (router_slot_mode) {
                #pragma unroll
                for (uint32_t rs = 0U; rs < 4U; ++rs) {
                    const uint32_t lr = warp + rs * 16U;
                    if (static_cast<int>(lr) >= h_valid) break;
                    const uint32_t gr = r_base + lr;
                    const uint32_t ltok = sm_tok[gr] - a.tok_base;
                    const uint32_t orig_k = static_cast<uint32_t>(sm_slot[gr]);
                    float4* dst_f4 = reinterpret_cast<float4*>(
                        a.slot_band_fp32 + (static_cast<size_t>(ltok) * a.topk + orig_k) * kTileN
                    );
                    const uint32_t c4_0 = lane;
                    const uint32_t c4_1 = lane + 32U;
                    const float4 v0 = *reinterpret_cast<const float4*>(
                        &sO_f32[lr * kTileN + (((c4_0 >> 1U) ^ (lr & 3U)) << 3U) + ((c4_0 & 1U) << 2U)]
                    );
                    const float4 v1 = *reinterpret_cast<const float4*>(
                        &sO_f32[lr * kTileN + (((c4_1 >> 1U) ^ (lr & 3U)) << 3U) + ((c4_1 & 1U) << 2U)]
                    );
                    const uint64_t slot_pol =
                        ((a.tok_end - a.tok_base) <= kMoeTmaRouterDefaultMaxM) ? pol_el : pol_ef;
                    m5_stg_cg_f4(dst_f4 + lane, v0, slot_pol);
                    m5_stg_cg_f4(dst_f4 + lane + 32U, v1, slot_pol);
                }
                continue;
            }

            uint32_t rem_mask = 0U;
            #pragma unroll
            for (uint32_t rs = 0U; rs < 4U; ++rs) {
                if (static_cast<int>(warp + rs * 16U) < h_valid) {
                    rem_mask |= (1U << rs);
                }
            }

            uint32_t my_slot = 0U;
            uint32_t* my_tptr = nullptr;
            if (lane < 4U && ((rem_mask >> lane) & 1U) != 0U) {
                const uint32_t gr = r_base + warp + lane * 16U;
                const uint32_t tok = sm_tok[gr];
                const uint8_t sb = sm_slot[gr];
                my_slot = static_cast<uint32_t>(sb & 0x7FU);
                my_tptr = a.tickets + (tok - a.tok_base);
            }

            int empty_sweeps = 0;
            while (rem_mask != 0U) {
                bool lane_ready = false;
                if (lane < 4U && ((rem_mask >> lane) & 1U) != 0U) {
                    lane_ready = (my_slot == 0U) ? true : (m5_ld_acq_gpu_u32(my_tptr) == my_slot);
                }
                const uint32_t ready_mask = __ballot_sync(0xFFFFFFFFU, lane_ready) & 0xFU;
                if (ready_mask == 0U) {
                    ++empty_sweeps;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    if (empty_sweeps > 8) __nanosleep(64U);
                    else if (empty_sweeps > 2) __nanosleep(32U);
#endif
                    continue;
                }
                empty_sweeps = 0;
                rem_mask &= ~ready_mask;
                // Ensure all 32 lanes (not just lanes 0..3 that polled ld.acquire.gpu)
                // observe prior-slot band_fp32 stores before reading acc_f4.
                m5_fence_acq_rel_gpu();
                uint32_t rel_mask = 0U;

                #pragma unroll
                for (uint32_t rs = 0U; rs < 4U; ++rs) {
                    if ((ready_mask & (1U << rs)) == 0U) continue;
                    const uint32_t lr = warp + rs * 16U;
                    const uint32_t gr = r_base + lr;
                    const uint32_t tok = sm_tok[gr];
                    const uint8_t sb = sm_slot[gr];
                    const uint32_t slot = static_cast<uint32_t>(sb & 0x7FU);
                    const bool is_last = ((sb & 0x80U) != 0U);
                    const uint32_t ltok = tok - a.tok_base;
                    float4* acc_f4 = reinterpret_cast<float4*>(a.band_fp32 + static_cast<size_t>(ltok) * kTileN);

                    const uint32_t c4_0 = lane;
                    const uint32_t c4_1 = lane + 32U;
                    const float4 v0 = *reinterpret_cast<const float4*>(
                        &sO_f32[lr * kTileN + (((c4_0 >> 1U) ^ (lr & 3U)) << 3U) + ((c4_0 & 1U) << 2U)]
                    );
                    const float4 v1 = *reinterpret_cast<const float4*>(
                        &sO_f32[lr * kTileN + (((c4_1 >> 1U) ^ (lr & 3U)) << 3U) + ((c4_1 & 1U) << 2U)]
                    );

                    float4 a0, a1;
                    if (slot == 0U) {
                        a0 = v0;
                        a1 = v1;
                    } else {
                        const uint64_t rpol = is_last ? pol_ef : pol_el;
                        a0 = m5_ldg_cg_f4(acc_f4 + lane, rpol);
                        a1 = m5_ldg_cg_f4(acc_f4 + lane + 32U, rpol);
                        a0.x = m5_fadd_rn(a0.x, v0.x); a0.y = m5_fadd_rn(a0.y, v0.y);
                        a0.z = m5_fadd_rn(a0.z, v0.z); a0.w = m5_fadd_rn(a0.w, v0.w);
                        a1.x = m5_fadd_rn(a1.x, v1.x); a1.y = m5_fadd_rn(a1.y, v1.y);
                        a1.z = m5_fadd_rn(a1.z, v1.z); a1.w = m5_fadd_rn(a1.w, v1.w);
                    }

                    if (!is_last) {
                        rel_mask |= (1U << rs);
                        m5_stg_cg_f4(acc_f4 + lane, a0, pol_el);
                        m5_stg_cg_f4(acc_f4 + lane + 32U, a1, pol_el);
                    } else {
                        const uint2 out0 = make_uint2(
                            static_cast<uint32_t>(f32_to_bf16_u16(a0.x)) | (static_cast<uint32_t>(f32_to_bf16_u16(a0.y)) << 16),
                            static_cast<uint32_t>(f32_to_bf16_u16(a0.z)) | (static_cast<uint32_t>(f32_to_bf16_u16(a0.w)) << 16)
                        );
                        const uint2 out1 = make_uint2(
                            static_cast<uint32_t>(f32_to_bf16_u16(a1.x)) | (static_cast<uint32_t>(f32_to_bf16_u16(a1.y)) << 16),
                            static_cast<uint32_t>(f32_to_bf16_u16(a1.z)) | (static_cast<uint32_t>(f32_to_bf16_u16(a1.w)) << 16)
                        );

                        uint16_t* dst_row = nullptr;
                        if (a.sp_split != 0) {
                            if (tok >= a.own_start && tok < a.own_end) {
                                dst_row = a.own_band + static_cast<size_t>(tok - a.own_start) * a.own_stride_m;
                            } else if (tok >= a.peer_start && tok < a.peer_end) {
                                dst_row = a.peer_band + static_cast<size_t>(tok - a.peer_start) * a.peer_stride_m;
                            }
                        } else {
                            dst_row = a.out_bf16 + static_cast<size_t>(tok) * a.out_stride_m + col_global;
                        }
                        if (dst_row != nullptr) {
                            m5_stg64_pol(dst_row + 4U * lane, out0, pol_ef);
                            m5_stg64_pol(dst_row + 128U + 4U * lane, out1, pol_ef);
                        }

                        __syncwarp();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
                        if (slot > 0U && lane < 8U) {
                            asm volatile("discard.global.L2 [%0], 128;" :: "l"(acc_f4 + lane * 8U) : "memory");
                        }
#endif
                        if (lane == 0U) {
                            a.tickets[ltok] = 0U;
                        }
                    }
                }
                if (rel_mask != 0U) {
                    m5_fence_acq_rel_gpu();
                    __syncwarp();
                    if (lane < 4U && ((rel_mask >> lane) & 1U) != 0U) {
                        m5_st_rel_gpu_u32(my_tptr, my_slot + 1U);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Wave 6C-1: Exact Router-Order (k = 0..topk-1) fmaf Combine Kernel for 2D-TMA 256-Column W2 Bands.
// Matches sm121_moe_combine_topk_bf16_vec4_kernel (CSR prefill & M <= 128 decode) bit-for-bit (0-ULP).
template <typename IdT>
__global__ void __launch_bounds__(256, 4) sm121_moe_tma_combine_band_bf16_kernel(
    const IdT* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const float* __restrict__ slot_band_fp32,
    uint32_t tok_base,
    uint32_t tok_end,
    uint32_t num_experts,
    uint32_t topk,
    uint32_t col_global,
    uint16_t* __restrict__ out_bf16,
    size_t out_stride_m,
    uint16_t* __restrict__ own_band,
    size_t own_stride_m,
    uint16_t* __restrict__ peer_band,
    size_t peer_stride_m,
    uint32_t own_start,
    uint32_t own_end,
    uint32_t peer_start,
    uint32_t peer_end,
    int sp_split
) {
    const uint32_t warp = threadIdx.x >> 5U;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t ltok = blockIdx.x * 8U + warp;
    const uint32_t tok = tok_base + ltok;
    if (tok >= tok_end) return;

    uint16_t* dst_row = nullptr;
    if (sp_split != 0) {
        if (tok >= own_start && tok < own_end) {
            dst_row = own_band + static_cast<size_t>(tok - own_start) * own_stride_m;
        } else if (tok >= peer_start && tok < peer_end) {
            dst_row = peer_band + static_cast<size_t>(tok - peer_start) * peer_stride_m;
        }
    } else {
        dst_row = out_bf16 + static_cast<size_t>(tok) * out_stride_m + col_global;
    }
    if (dst_row == nullptr) return;

    const size_t base_slot = static_cast<size_t>(tok) * topk;
    int64_t lane_eid = -1;
    float lane_w = 0.0f;
    if (lane < topk) {
        lane_eid = static_cast<int64_t>(topk_ids[base_slot + lane]);
        lane_w = topk_weights[base_slot + lane];
    }
    const uint32_t valid_mask = __ballot_sync(
        0xFFFFFFFFU,
        (lane < topk) && (lane_eid >= 0) && (lane_eid < static_cast<int64_t>(num_experts))
    );

    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const uint64_t pol_ef = m5_l2_policy(1);
    const float4* tok_slots = reinterpret_cast<const float4*>(
        slot_band_fp32 + static_cast<size_t>(ltok) * topk * 256ULL
    );

    for (uint32_t k = 0U; k < topk && k < kMoeMaxTopK; ++k) {
        if (((valid_mask >> k) & 1U) != 0U) {
            const float w = __shfl_sync(0xFFFFFFFFU, lane_w, static_cast<int>(k));
            const float4* sk_f4 = tok_slots + static_cast<size_t>(k) * 64ULL;
            const float4 v0 = m5_ldg_cg_f4(sk_f4 + lane, pol_ef);
            const float4 v1 = m5_ldg_cg_f4(sk_f4 + lane + 32U, pol_ef);
            acc0.x = fmaf(w, v0.x, acc0.x);
            acc0.y = fmaf(w, v0.y, acc0.y);
            acc0.z = fmaf(w, v0.z, acc0.z);
            acc0.w = fmaf(w, v0.w, acc0.w);
            acc1.x = fmaf(w, v1.x, acc1.x);
            acc1.y = fmaf(w, v1.y, acc1.y);
            acc1.z = fmaf(w, v1.z, acc1.z);
            acc1.w = fmaf(w, v1.w, acc1.w);
        }
    }

    const uint2 out0 = make_uint2(
        static_cast<uint32_t>(f32_to_bf16_u16(acc0.x)) | (static_cast<uint32_t>(f32_to_bf16_u16(acc0.y)) << 16),
        static_cast<uint32_t>(f32_to_bf16_u16(acc0.z)) | (static_cast<uint32_t>(f32_to_bf16_u16(acc0.w)) << 16)
    );
    const uint2 out1 = make_uint2(
        static_cast<uint32_t>(f32_to_bf16_u16(acc1.x)) | (static_cast<uint32_t>(f32_to_bf16_u16(acc1.y)) << 16),
        static_cast<uint32_t>(f32_to_bf16_u16(acc1.z)) | (static_cast<uint32_t>(f32_to_bf16_u16(acc1.w)) << 16)
    );
    m5_stg64_pol(dst_row + 4U * lane, out0, pol_ef);
    m5_stg64_pol(dst_row + 128U + 4U * lane, out1, pol_ef);
}

// Persistent per-device MoE scratch workspace (never freed; pre-allocated before CUDA Graph capture)
struct DeviceMoeWorkspace {
    int device_idx = -1;
    int64_t cap_tokens = 0;
    int64_t cap_routes = 0;
    int64_t cap_experts = 0;
    int64_t cap_latent = 0;
    int64_t cap_inter = 0;

    torch::Tensor lat_fp8;
    torch::Tensor lat_scale;
    torch::Tensor exp_counts;
    torch::Tensor exp_cursor;
    torch::Tensor csr_tok;
    torch::Tensor csr_slot;
    torch::Tensor work_tiles;
    torch::Tensor num_tiles;
    torch::Tensor num_unique;
    torch::Tensor unique_eids;
    torch::Tensor group_cnt;
    torch::Tensor group_tok;
    torch::Tensor group_slot;
    torch::Tensor decode_num_tiles;
    torch::Tensor decode_tile_eid;
    torch::Tensor decode_tile_start;
    torch::Tensor decode_tile_cnt;
    torch::Tensor decode_sorted_tok;
    torch::Tensor decode_sorted_slot;
    torch::Tensor batch_num_tiles;
    torch::Tensor inter_fp8;
    torch::Tensor inter_scale;
    torch::Tensor slot_w2;
    torch::Tensor perm_w;
    torch::Tensor perm_slot;
    torch::Tensor slice_exp_counts;
    torch::Tensor slice_cursor;
    torch::Tensor tiles_w2;
    torch::Tensor w2_slice_offs;
    torch::Tensor tma_work_ctrs;
    torch::Tensor tma_tickets;
    torch::Tensor tma_band_fp32;
    torch::Tensor tma_zero_toks;
    torch::Tensor tma_n_zero_toks;
    int num_sms = 48;

    void ensure(
        int dev,
        int64_t max_tokens,
        int64_t num_experts,
        int64_t top_k,
        int64_t latent_dim,
        int64_t inter_dim
    ) {
        const int64_t req_tokens = std::max<int64_t>(max_tokens, 8448);
        const int64_t req_routes = req_tokens * top_k;
        const int64_t req_experts = std::max<int64_t>(num_experts, 512);
        const int64_t req_latent = std::max<int64_t>(latent_dim, 768);
        const int64_t req_inter = std::max<int64_t>(inter_dim, 2048);

        if (device_idx == dev &&
            req_tokens <= cap_tokens &&
            req_routes <= cap_routes &&
            req_experts <= cap_experts &&
            req_latent <= cap_latent &&
            req_inter <= cap_inter) {
            return;
        }
        cudaStream_t cur_st = c10::cuda::getCurrentCUDAStream(dev).stream();
        TORCH_CHECK(
            !is_stream_capturing(cur_st),
            "Sm121Mxfp4RoutedExperts workspace must be reserved before CUDA Graph capture"
        );

        auto u8_opts = torch::TensorOptions().device(torch::kCUDA, dev).dtype(torch::kUInt8);
        auto i32_opts = torch::TensorOptions().device(torch::kCUDA, dev).dtype(torch::kInt32);
        auto f32_opts = torch::TensorOptions().device(torch::kCUDA, dev).dtype(torch::kFloat32);

        cap_tokens = req_tokens;
        cap_routes = req_routes;
        cap_experts = req_experts;
        cap_latent = req_latent;
        cap_inter = req_inter;
        device_idx = dev;

        const int64_t max_decode_routes = static_cast<int64_t>(kMoeDecodeMaxTokens) * top_k;
        const int64_t legacy_max_tiles = cap_experts + (cap_routes + 63) / 64 + 16;
        const int64_t hybrid_max_tiles =
            static_cast<int64_t>(kMoeMaxCsrBatches) * ((cap_routes / 65) + 4) + cap_experts + 16;
        const int64_t max_tiles = std::max<int64_t>(legacy_max_tiles, hybrid_max_tiles);

        lat_fp8 = torch::empty({cap_tokens * cap_latent}, u8_opts);
        lat_scale = torch::empty({cap_tokens * (cap_latent / 32)}, u8_opts);
        exp_counts = torch::empty({cap_experts}, i32_opts);
        exp_cursor = torch::empty({cap_experts}, i32_opts);
        csr_tok = torch::empty({cap_routes}, i32_opts);
        csr_slot = torch::empty({cap_routes}, i32_opts);
        work_tiles = torch::empty({static_cast<int64_t>(max_tiles * sizeof(MoeCsrWorkTile))}, u8_opts);
        num_tiles = torch::empty({1}, i32_opts);
        batch_num_tiles = torch::empty({static_cast<int64_t>(2U * kMoeMaxCsrBatches)}, i32_opts);
        num_unique = torch::empty({1}, i32_opts);
        unique_eids = torch::empty({max_decode_routes}, i32_opts);
        group_cnt = torch::empty({max_decode_routes}, i32_opts);
        group_tok = torch::empty({max_decode_routes * static_cast<int64_t>(kMoeDecodeMaxTokens)}, i32_opts);
        group_slot = torch::empty({max_decode_routes * static_cast<int64_t>(kMoeDecodeMaxTokens)}, i32_opts);
        const int64_t max_tiled_routes = static_cast<int64_t>(kMoeTiledDecodeMaxTokens) * top_k;
        decode_num_tiles = torch::empty({1}, i32_opts);
        decode_tile_eid = torch::empty({max_tiled_routes}, i32_opts);
        decode_tile_start = torch::empty({max_tiled_routes}, i32_opts);
        decode_tile_cnt = torch::empty({max_tiled_routes}, i32_opts);
        decode_sorted_tok = torch::empty({max_tiled_routes}, i32_opts);
        decode_sorted_slot = torch::empty({max_tiled_routes}, i32_opts);
        inter_fp8 = torch::empty({cap_routes * cap_inter}, u8_opts);
        inter_scale = torch::empty({cap_routes * (cap_inter / 32)}, u8_opts);
        const uint32_t init_router_max_m =
            std::min<uint32_t>(kMoeTmaRouterDefaultSliceCap, std::max<uint32_t>(kMoeTmaRouterDefaultMaxM, moe_tma_router_max_m()));
        const int64_t router_band_elems =
            static_cast<int64_t>(init_router_max_m) * top_k * 256LL;
        slot_w2 = torch::empty(
            {std::max<int64_t>({cap_tokens * cap_latent, 256LL * top_k * cap_latent, router_band_elems})},
            f32_opts
        );
        perm_w = torch::empty({cap_routes}, f32_opts);
        perm_slot = torch::empty({cap_routes}, u8_opts);
        slice_exp_counts = torch::empty({static_cast<int64_t>(kMoeTmaMaxW2Slices) * cap_experts}, i32_opts);
        slice_cursor = torch::empty({static_cast<int64_t>(kMoeTmaMaxW2Slices) * cap_experts}, i32_opts);
        const int64_t max_w2_tiles =
            static_cast<int64_t>(kMoeTmaMaxW2Slices) * cap_experts + (cap_routes + 127) / 128 + 32;
        tiles_w2 = torch::empty({static_cast<int64_t>(max_w2_tiles * sizeof(MoeCsrWorkTile))}, u8_opts);
        w2_slice_offs = torch::empty({static_cast<int64_t>(kMoeTmaMaxW2Slices + 1U)}, i32_opts);
        tma_work_ctrs = torch::empty({static_cast<int64_t>(4U * kMoeTmaMaxW2Slices)}, i32_opts);
        const int64_t max_slice_rows = std::max<int64_t>(
            static_cast<int64_t>(kMoeTmaDefaultSliceCap),
            (cap_tokens + static_cast<int64_t>(kMoeTmaMaxW2Slices) - 1) / static_cast<int64_t>(kMoeTmaMaxW2Slices)
        );
        tma_tickets = torch::zeros({max_slice_rows}, i32_opts);
        tma_band_fp32 = torch::empty({max_slice_rows * 256LL}, f32_opts);
        tma_zero_toks = torch::empty({cap_tokens}, i32_opts);
        tma_n_zero_toks = torch::zeros({1}, i32_opts);
        int nsm_attr = 48;
        if (cudaDeviceGetAttribute(&nsm_attr, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && nsm_attr > 0) {
            num_sms = nsm_attr;
        }

        (void)cudaFuncSetAttribute(
            sm121_moe_tc_grouped_w2_kernel<16U, false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            76 * 1024
        );
        (void)cudaFuncSetAttribute(
            sm121_moe_tc_grouped_w2_kernel<16U, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            76 * 1024
        );
        (void)cudaFuncSetAttribute(
            sm121_moe_tc_tiled_w2_kernel<8U>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            76 * 1024
        );
        (void)cudaFuncSetAttribute(
            sm121_moe_tc_tiled_w2_kernel<16U>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            76 * 1024
        );
        (void)cudaFuncSetAttribute(
            sm121_moe_tma_w1_quant_kernel<128U, 256U>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            69184
        );
        (void)cudaFuncSetAttribute(
            sm121_moe_tma_w2_band_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kMoeW2Smem)
        );
        (void)cudaGetLastError();
    }
};

DeviceMoeWorkspace& get_moe_workspace(
    int dev,
    int64_t max_tokens,
    int64_t num_experts,
    int64_t top_k,
    int64_t latent_dim,
    int64_t inter_dim
) {
    static std::mutex mu;
    static DeviceMoeWorkspace workspaces[16];
    TORCH_CHECK(dev >= 0 && dev < 16, "Unsupported CUDA device index: ", dev);
    DeviceMoeWorkspace& ws = workspaces[dev];
    if (ws.device_idx != dev ||
        max_tokens > ws.cap_tokens ||
        max_tokens * top_k > ws.cap_routes ||
        num_experts > ws.cap_experts ||
        latent_dim > ws.cap_latent ||
        inter_dim > ws.cap_inter) {
        std::lock_guard<std::mutex> lock(mu);
        ws.ensure(dev, max_tokens, num_experts, top_k, latent_dim, inter_dim);
    }
    return ws;
}

size_t ensure_bf16_gemv_99k_smem(int dev, cudaStream_t st);

void moe_reserve_workspace_op(
    int64_t max_tokens,
    int64_t num_experts,
    int64_t top_k,
    int64_t hidden_dim,
    int64_t inter_dim,
    c10::Device device
) {
    const int dev = device.has_index() ? device.index() : c10::cuda::current_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    (void)ensure_bf16_gemv_99k_smem(dev, st);
    (void)get_moe_workspace(dev, max_tokens, num_experts, top_k, hidden_dim, inter_dim);
}


template <typename IdT>
bool try_launch_moe_tma_prep_and_w1(
    const torch::Tensor& hidden_states,
    const std::optional<torch::Tensor>& a1q_scale,
    const torch::Tensor& w1,
    const torch::Tensor& w1_scale,
    const torch::Tensor& w2,
    bool is_w2_col,
    const torch::Tensor& topk_weights,
    const torch::Tensor& topk_ids,
    float clamp_scale,
    DeviceMoeWorkspace& ws,
    cudaStream_t st,
    CUtensorMap& out_tm_w2,
    uint32_t& out_n_slices,
    uint32_t& out_slice_len,
    bool& out_router_order,
    uint32_t min_tma_m = 0U
) {
    const uint32_t M = static_cast<uint32_t>(hidden_states.size(0));
    const uint32_t K = static_cast<uint32_t>(hidden_states.size(1));
    const uint32_t E = static_cast<uint32_t>(w1.size(0));
    const uint32_t N = static_cast<uint32_t>(w1.size(1));
    const uint32_t topk = static_cast<uint32_t>(topk_ids.size(1));
    const uint32_t eff_min_m = (min_tma_m > 0U) ? min_tma_m : moe_tma_min_m();

    if (!moe_tma_prefill_enabled() ||
        M < eff_min_m ||
        E == 0U || E > kMoeMaxExperts ||
        topk == 0U || topk > kMoeMaxTopK ||
        K < 256U || (K % 256U) != 0U ||
        N < 256U || (N % 256U) != 0U) {
        return false;
    }

    alignas(64) CUtensorMap tm_w1{};
    alignas(64) CUtensorMap tm_w2{};
    const uint64_t w2_tma_rows = is_w2_col ? (static_cast<uint64_t>(E) * N) : (static_cast<uint64_t>(E) * K);
    const uint32_t w2_tma_kbytes = is_w2_col ? (K >> 1U) : (N >> 1U);
    if (!get_moe_2d_tmap(w1.data_ptr<uint8_t>(), static_cast<uint64_t>(E) * N, K >> 1U, tm_w1) ||
        !get_moe_2d_tmap(w2.data_ptr<uint8_t>(), w2_tma_rows, w2_tma_kbytes, tm_w2)) {
        return false;
    }

    const bool input_is_bf16 = (hidden_states.scalar_type() == torch::kBFloat16);
    const uint8_t* lat_fp8_ptr = nullptr;
    const uint8_t* lat_sc_ptr = nullptr;
    if (input_is_bf16) {
        lat_fp8_ptr = ws.lat_fp8.data_ptr<uint8_t>();
        lat_sc_ptr = ws.lat_scale.data_ptr<uint8_t>();
    } else {
        TORCH_CHECK(a1q_scale.has_value(), "FP8 MoE input requires a1q_scale");
        lat_fp8_ptr = reinterpret_cast<const uint8_t*>(hidden_states.data_ptr());
        lat_sc_ptr = reinterpret_cast<const uint8_t*>(a1q_scale->data_ptr());
    }

    bool use_router_order = moe_tma_router_order_enabled() && (M <= moe_tma_router_max_m());
    uint32_t n_slices = 1U;
    uint32_t slice_len = M;
    if (use_router_order) {
        compute_moe_tma_w2_slices(M, moe_tma_router_slice_cap(), n_slices, slice_len);
        const size_t need_band_elems = static_cast<size_t>(slice_len) * topk * 256ULL;
        if (need_band_elems > static_cast<size_t>(ws.slot_w2.numel())) {
            if (!is_stream_capturing(st)) {
                ws.slot_w2 = torch::empty(
                    {static_cast<int64_t>(need_band_elems)},
                    torch::TensorOptions().device(torch::kCUDA, ws.device_idx).dtype(torch::kFloat32)
                );
            } else {
                use_router_order = false;
            }
        }
    }
    if (!use_router_order) {
        compute_moe_tma_w2_slices(M, kMoeTmaDefaultSliceCap, n_slices, slice_len);
    }

    auto* slice_cnt_ptr = reinterpret_cast<uint32_t*>(ws.slice_exp_counts.data_ptr<int32_t>());
    auto* slice_cur_ptr = reinterpret_cast<uint32_t*>(ws.slice_cursor.data_ptr<int32_t>());
    auto* perm_tok_ptr = reinterpret_cast<uint32_t*>(ws.csr_tok.data_ptr<int32_t>());
    auto* perm_w_ptr = ws.perm_w.data_ptr<float>();
    auto* perm_slot_ptr = ws.perm_slot.data_ptr<uint8_t>();
    auto* tiles_w1_base = reinterpret_cast<MoeCsrWorkTile*>(ws.work_tiles.data_ptr<uint8_t>());
    auto* tiles_w2_ptr = reinterpret_cast<MoeCsrWorkTile*>(ws.tiles_w2.data_ptr<uint8_t>());
    auto* w1_cnt_ptr = reinterpret_cast<uint32_t*>(ws.batch_num_tiles.data_ptr<int32_t>());
    auto* w2_offs_ptr = reinterpret_cast<uint32_t*>(ws.w2_slice_offs.data_ptr<int32_t>());
    auto* work_ctrs_ptr = reinterpret_cast<uint32_t*>(ws.tma_work_ctrs.data_ptr<int32_t>());
    auto* tickets_ptr = reinterpret_cast<uint32_t*>(ws.tma_tickets.data_ptr<int32_t>());
    auto* zero_toks_ptr = reinterpret_cast<uint32_t*>(ws.tma_zero_toks.data_ptr<int32_t>());
    auto* n_zero_ptr = reinterpret_cast<uint32_t*>(ws.tma_n_zero_toks.data_ptr<int32_t>());

    const uint32_t total_routes = M * topk;
    const uint64_t active_128_cap = std::min<uint64_t>(E, total_routes / 65U);
    const uint32_t max_128_w1 = static_cast<uint32_t>(
        (static_cast<uint64_t>(total_routes) + 63ULL * active_128_cap) / 128ULL + 1ULL
    );
    const uint32_t max_64_w1 = std::min<uint32_t>(E, total_routes);
    MoeCsrWorkTile* tiles128_w1 = tiles_w1_base;
    MoeCsrWorkTile* tiles64_w1 = tiles_w1_base + max_128_w1;
    const uint32_t n_bands = K >> 8U;
    const uint32_t n_work_ctrs = n_bands * n_slices;

    (void)cudaMemsetAsync(
        slice_cnt_ptr,
        0,
        static_cast<size_t>(n_slices) * E * sizeof(uint32_t),
        st
    );
    const bool dedup_per_token = !use_router_order;
    if (input_is_bf16) {
        sm121_moe_count_sliced_and_quant_kernel<IdT, true><<<M, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(hidden_states.data_ptr()),
            topk_ids.data_ptr<IdT>(),
            M, K, E, topk, n_slices, slice_len, dedup_per_token,
            ws.lat_fp8.data_ptr<uint8_t>(),
            ws.lat_scale.data_ptr<uint8_t>(),
            slice_cnt_ptr
        );
    } else {
        sm121_moe_count_sliced_and_quant_kernel<IdT, false><<<M, 256, 0, st>>>(
            nullptr,
            topk_ids.data_ptr<IdT>(),
            M, K, E, topk, n_slices, slice_len, dedup_per_token,
            nullptr, nullptr,
            slice_cnt_ptr
        );
    }

    const bool desc_csr = moe_descending_csr_enabled();
    sm121_moe_tma_build_plan_kernel<<<1, 256, 0, st>>>(
        slice_cnt_ptr,
        E,
        n_slices,
        desc_csr,
        use_router_order && desc_csr,
        slice_cur_ptr,
        tiles128_w1,
        tiles64_w1,
        w1_cnt_ptr,
        tiles_w2_ptr,
        w2_offs_ptr,
        work_ctrs_ptr,
        n_work_ctrs,
        n_zero_ptr
    );

    if (use_router_order) {
        sm121_moe_scatter_router_order_kernel<IdT><<<(M + 127U) / 128U, 128, 0, st>>>(
            topk_ids.data_ptr<IdT>(),
            M, E, topk, n_slices, slice_len,
            slice_cur_ptr,
            perm_tok_ptr,
            perm_slot_ptr
        );
    } else {
        sm121_moe_scatter_sorted_kernel<IdT><<<(M + 127U) / 128U, 128, 0, st>>>(
            topk_ids.data_ptr<IdT>(),
            topk_weights.data_ptr<float>(),
            M, E, topk, n_slices, slice_len,
            slice_cur_ptr,
            perm_tok_ptr,
            perm_w_ptr,
            perm_slot_ptr,
            tickets_ptr,
            zero_toks_ptr,
            n_zero_ptr
        );
    }

    auto* inter_fp8_ptr = ws.inter_fp8.data_ptr<uint8_t>();
    auto* inter_sc_ptr = ws.inter_scale.data_ptr<uint8_t>();
    const auto* w1_sc_ptr = w1_scale.data_ptr<uint8_t>();

    // W1 bulk (128 x 256, 512 threads, 69184 B dynamic SMEM) + tail (64 x 128, 256 threads, 34624 B SMEM = 2 CTAs/SM).
    sm121_moe_tma_w1_quant_kernel<128U, 256U><<<dim3(N >> 8U, max_128_w1, 1U), 512, 69184, st>>>(
        lat_fp8_ptr, lat_sc_ptr, tiles128_w1, w1_cnt_ptr,
        perm_tok_ptr, w1_sc_ptr, K, N, clamp_scale,
        inter_fp8_ptr, inter_sc_ptr, tm_w1
    );
    if (max_64_w1 > 0U) {
        sm121_moe_tma_w1_quant_kernel<64U, 128U><<<dim3(N >> 7U, max_64_w1, 1U), 256, 34624, st>>>(
            lat_fp8_ptr, lat_sc_ptr, tiles64_w1, w1_cnt_ptr + 1U,
            perm_tok_ptr, w1_sc_ptr, K, N, clamp_scale,
            inter_fp8_ptr, inter_sc_ptr, tm_w1
        );
    }

    out_tm_w2 = tm_w2;
    out_n_slices = n_slices;
    out_slice_len = slice_len;
    out_router_order = use_router_order;
    return true;
}

inline void launch_moe_tma_w2_single_band(
    const uint8_t* w2_ptr,
    const torch::Tensor& w2_scale,
    bool is_w2_col,
    bool use_router_order,
    const void* topk_ids_raw,
    bool ids_is_i64,
    const float* topk_weights_ptr,
    uint32_t E,
    uint32_t topk,
    uint32_t M,
    uint32_t K,
    uint32_t N,
    uint32_t cb256,
    uint32_t n_slices,
    uint32_t slice_len,
    const CUtensorMap& tm_w2,
    uint16_t* out_bf16,
    size_t out_stride_m,
    uint16_t* own_band,
    size_t own_stride_m,
    uint16_t* peer_band,
    size_t peer_stride_m,
    uint32_t own_start,
    uint32_t own_end,
    uint32_t peer_start,
    uint32_t peer_end,
    int sp_split,
    DeviceMoeWorkspace& ws,
    cudaStream_t st
) {
    MoeTmaW2BandArgs a{};
    a.inter_fp8 = ws.inter_fp8.data_ptr<uint8_t>();
    a.inter_scale = ws.inter_scale.data_ptr<uint8_t>();
    a.w2_scale = w2_scale.data_ptr<uint8_t>();
    a.w2_ptr = w2_ptr;
    a.sparse_max_rows = is_w2_col ? moe_sparse_prefill_max_rows() : 0U;
    a.topk = topk;
    a.is_w2_col = is_w2_col ? 1 : 0;
    a.perm_tok = reinterpret_cast<const uint32_t*>(ws.csr_tok.data_ptr<int32_t>());
    a.perm_w = ws.perm_w.data_ptr<float>();
    a.perm_slot = ws.perm_slot.data_ptr<uint8_t>();
    a.tiles128 = reinterpret_cast<const MoeCsrWorkTile*>(ws.tiles_w2.data_ptr<uint8_t>());
    a.w2_slice_offs = reinterpret_cast<const uint32_t*>(ws.w2_slice_offs.data_ptr<int32_t>());
    a.band_fp32 = ws.tma_band_fp32.data_ptr<float>();
    a.slot_band_fp32 = use_router_order ? ws.slot_w2.data_ptr<float>() : nullptr;
    a.tickets = reinterpret_cast<uint32_t*>(ws.tma_tickets.data_ptr<int32_t>());
    a.zero_toks = reinterpret_cast<const uint32_t*>(ws.tma_zero_toks.data_ptr<int32_t>());
    a.n_zero_toks = reinterpret_cast<const uint32_t*>(ws.tma_n_zero_toks.data_ptr<int32_t>());
    a.out_bf16 = out_bf16;
    a.out_stride_m = out_stride_m;
    a.own_band = own_band;
    a.own_stride_m = own_stride_m;
    a.peer_band = peer_band;
    a.peer_stride_m = peer_stride_m;
    a.own_start = own_start;
    a.own_end = own_end;
    a.peer_start = peer_start;
    a.peer_end = peer_end;
    a.sp_split = sp_split;
    a.latent_dim = K;
    a.local_expert_inter = N;
    a.cb256 = cb256;

    auto* work_ctrs_base = reinterpret_cast<uint32_t*>(ws.tma_work_ctrs.data_ptr<int32_t>());
    const uint32_t grid_ctas = static_cast<uint32_t>(std::max(1, ws.num_sms));
    const uint32_t col_global = cb256 * 256U;

    for (uint32_t s = 0U; s < n_slices; ++s) {
        const uint32_t tok_base = s * slice_len;
        if (tok_base >= M) break;
        const uint32_t tok_end = std::min<uint32_t>(M, tok_base + slice_len);
        a.work_ctr = work_ctrs_base + cb256 * n_slices + s;
        a.tok_base = tok_base;
        a.tok_end = tok_end;
        a.slice_idx = s;
        sm121_moe_tma_w2_band_kernel<<<grid_ctas, 512, kMoeW2Smem, st>>>(a, tm_w2);
        if (use_router_order) {
            const uint32_t slice_rows = tok_end - tok_base;
            const uint32_t combine_ctas = (slice_rows + 7U) >> 3U;
            if (ids_is_i64) {
                sm121_moe_tma_combine_band_bf16_kernel<int64_t><<<combine_ctas, 256, 0, st>>>(
                    static_cast<const int64_t*>(topk_ids_raw),
                    topk_weights_ptr,
                    a.slot_band_fp32,
                    tok_base, tok_end, E, topk, col_global,
                    out_bf16, out_stride_m,
                    own_band, own_stride_m,
                    peer_band, peer_stride_m,
                    own_start, own_end, peer_start, peer_end, sp_split
                );
            } else {
                sm121_moe_tma_combine_band_bf16_kernel<int32_t><<<combine_ctas, 256, 0, st>>>(
                    static_cast<const int32_t*>(topk_ids_raw),
                    topk_weights_ptr,
                    a.slot_band_fp32,
                    tok_base, tok_end, E, topk, col_global,
                    out_bf16, out_stride_m,
                    own_band, own_stride_m,
                    peer_band, peer_stride_m,
                    own_start, own_end, peer_start, peer_end, sp_split
                );
            }
        }
    }
}

template <typename IdT>
void launch_moe_mxfp4_typed(
    torch::Tensor& output,
    const torch::Tensor& hidden_states,
    const std::optional<torch::Tensor>& a1q_scale,
    const torch::Tensor& w1,
    const torch::Tensor& w1_scale,
    const torch::Tensor& w2,
    const torch::Tensor& w2_scale,
    const torch::Tensor& topk_weights,
    const torch::Tensor& topk_ids,
    float clamp_scale,
    DeviceMoeWorkspace& ws,
    cudaStream_t st
) {
    const uint32_t M = static_cast<uint32_t>(hidden_states.size(0));
    const uint32_t K = static_cast<uint32_t>(hidden_states.size(1));
    const uint32_t E = static_cast<uint32_t>(w1.size(0));
    const uint32_t N = static_cast<uint32_t>(w1.size(1));
    const uint32_t topk = static_cast<uint32_t>(topk_ids.size(1));
    if (M == 0U) return;

    const bool input_is_bf16 = (hidden_states.scalar_type() == torch::kBFloat16);
    const uint8_t* lat_fp8_ptr = nullptr;
    const uint8_t* lat_sc_ptr = nullptr;

    if (input_is_bf16) {
        lat_fp8_ptr = ws.lat_fp8.data_ptr<uint8_t>();
        lat_sc_ptr = ws.lat_scale.data_ptr<uint8_t>();
    } else {
        TORCH_CHECK(a1q_scale.has_value(), "FP8 MoE input requires a1q_scale");
        lat_fp8_ptr = reinterpret_cast<const uint8_t*>(hidden_states.data_ptr());
        lat_sc_ptr = reinterpret_cast<const uint8_t*>(a1q_scale->data_ptr());
    }

    const bool is_w2_col = (w2_scale.dim() == 3);
    if (is_w2_col) {
        TORCH_CHECK(
            w2.dim() == 3 && w2.is_contiguous() && w2_scale.is_contiguous() &&
                static_cast<uint32_t>(w2.size(0)) == E &&
                static_cast<uint32_t>(w2.size(1)) == N &&
                static_cast<uint32_t>(w2.size(2)) == (K >> 1U) &&
                static_cast<uint32_t>(w2_scale.size(0)) == E &&
                static_cast<uint32_t>(w2_scale.size(1)) == (N >> 5U) &&
                static_cast<uint32_t>(w2_scale.size(2)) == K,
            "w2_col shape mismatch: expected w2=[E, N, K/2] and w2_scale=[E, N/32, K]"
        );
    }

    const auto* w1_ptr = w1.data_ptr<uint8_t>();
    const auto* w1_sc_ptr = w1_scale.data_ptr<uint8_t>();
    const auto* w2_ptr = w2.data_ptr<uint8_t>();
    const auto* w2_sc_ptr = w2_scale.data_ptr<uint8_t>();
    const auto* ids_ptr = topk_ids.data_ptr<IdT>();
    const auto* weights_ptr = topk_weights.data_ptr<float>();
    auto* out_bf16_ptr = reinterpret_cast<uint16_t*>(output.data_ptr());
    const size_t out_stride_m = static_cast<size_t>(output.stride(0));

    auto* inter_fp8_ptr = ws.inter_fp8.data_ptr<uint8_t>();
    auto* inter_sc_ptr = ws.inter_scale.data_ptr<uint8_t>();
    auto* slot_w2_ptr = ws.slot_w2.data_ptr<float>();

    if (moe_sparse_m8_enabled() && M <= moe_tiled_max_m()) {
        auto* num_tiles_d = reinterpret_cast<uint32_t*>(ws.decode_num_tiles.data_ptr<int32_t>());
        auto* tile_eid_d = reinterpret_cast<uint32_t*>(ws.decode_tile_eid.data_ptr<int32_t>());
        auto* tile_start_d = reinterpret_cast<uint32_t*>(ws.decode_tile_start.data_ptr<int32_t>());
        auto* tile_cnt_d = reinterpret_cast<uint32_t*>(ws.decode_tile_cnt.data_ptr<int32_t>());
        auto* sorted_tok_d = reinterpret_cast<uint32_t*>(ws.decode_sorted_tok.data_ptr<int32_t>());
        auto* sorted_slot_d = reinterpret_cast<uint32_t*>(ws.decode_sorted_slot.data_ptr<int32_t>());

        const size_t row_w1 = static_cast<size_t>(K) + (K >> 5);
        const size_t row_w2 = static_cast<size_t>(N) + (N >> 5);
        const bool use_tile8 = (M <= moe_tile8_max_m()) && ((8ULL * row_w2) <= 76ULL * 1024ULL);

        const uint32_t total_b32 = M * (K >> 5);
        const uint32_t quant_ctas = input_is_bf16 ? std::min<uint32_t>(47U, (total_b32 + 15U) >> 4) : 0U;
        if (use_tile8) {
            if (input_is_bf16) {
                sm121_moe_group_tiles_quant_kernel<IdT, true, 8U><<<1U + quant_ctas, 512, 0, st>>>(
                    reinterpret_cast<const uint16_t*>(hidden_states.data_ptr()),
                    ids_ptr, M, K, E, topk,
                    ws.lat_fp8.data_ptr<uint8_t>(), ws.lat_scale.data_ptr<uint8_t>(),
                    num_tiles_d, tile_eid_d, tile_start_d, tile_cnt_d, sorted_tok_d, sorted_slot_d
                );
            } else {
                sm121_moe_group_tiles_quant_kernel<IdT, false, 8U><<<1U, 512, 0, st>>>(
                    nullptr,
                    ids_ptr, M, K, E, topk,
                    nullptr, nullptr,
                    num_tiles_d, tile_eid_d, tile_start_d, tile_cnt_d, sorted_tok_d, sorted_slot_d
                );
            }

            const uint32_t total_routes = M * topk;
            const uint32_t max_tiles = std::min<uint32_t>(total_routes, E + (total_routes >> 3));
            const dim3 grid_w1((N + 63U) / 64U, max_tiles, 1U);
            const dim3 grid_w2((K + 31U) / 32U, max_tiles, 1U);
            const size_t smem_w1 = std::max<size_t>(8ULL * row_w1, 8ULL * 65ULL * sizeof(float));
            const size_t smem_w2 = 8ULL * row_w2;
            sm121_moe_tc_tiled_w1_kernel<8U><<<grid_w1, 128, smem_w1, st>>>(
                lat_fp8_ptr, lat_sc_ptr, num_tiles_d, tile_eid_d, tile_start_d, tile_cnt_d,
                sorted_tok_d, sorted_slot_d, w1_ptr, w1_sc_ptr, K, N, clamp_scale, inter_fp8_ptr, inter_sc_ptr
            );
            if (is_w2_col) {
                if (M == 1U) {
                    const dim3 grid_sp((K + 63U) / 64U, max_tiles, 1U);
                    sm121_moe_relu2_sparse_w2_col_kernel<64U, 1U, false><<<grid_sp, 128, 0, st>>>(
                        inter_fp8_ptr, inter_sc_ptr, num_tiles_d, tile_eid_d, tile_start_d, tile_cnt_d,
                        sorted_slot_d, w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
                    );
                } else if (M <= 4U) {
                    const dim3 grid_sp((K + 63U) / 64U, max_tiles, 1U);
                    sm121_moe_relu2_sparse_w2_col_kernel<64U, 4U, false><<<grid_sp, 128, 0, st>>>(
                        inter_fp8_ptr, inter_sc_ptr, num_tiles_d, tile_eid_d, tile_start_d, tile_cnt_d,
                        sorted_slot_d, w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
                    );
                } else if (M <= 8U) {
                    const dim3 grid_sp((K + 63U) / 64U, max_tiles, 1U);
                    sm121_moe_relu2_sparse_w2_col_kernel<64U, 8U, false><<<grid_sp, 128, 0, st>>>(
                        inter_fp8_ptr, inter_sc_ptr, num_tiles_d, tile_eid_d, tile_start_d, tile_cnt_d,
                        sorted_slot_d, w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
                    );
                } else {
                    const dim3 grid_sp((K + 255U) / 256U, max_tiles, 1U);
                    sm121_moe_relu2_sparse_w2_col_kernel<256U, 8U, false><<<grid_sp, 128, 0, st>>>(
                        inter_fp8_ptr, inter_sc_ptr, num_tiles_d, tile_eid_d, tile_start_d, tile_cnt_d,
                        sorted_slot_d, w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
                    );
                }
            } else {
                sm121_moe_tc_tiled_w2_kernel<8U><<<grid_w2, 128, smem_w2, st>>>(
                    inter_fp8_ptr, inter_sc_ptr, num_tiles_d, tile_eid_d, tile_start_d, tile_cnt_d,
                    sorted_slot_d, w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
                );
            }
        } else {
            if (input_is_bf16) {
                sm121_moe_group_tiles_quant_kernel<IdT, true, 16U><<<1U + quant_ctas, 512, 0, st>>>(
                    reinterpret_cast<const uint16_t*>(hidden_states.data_ptr()),
                    ids_ptr, M, K, E, topk,
                    ws.lat_fp8.data_ptr<uint8_t>(), ws.lat_scale.data_ptr<uint8_t>(),
                    num_tiles_d, tile_eid_d, tile_start_d, tile_cnt_d, sorted_tok_d, sorted_slot_d
                );
            } else {
                sm121_moe_group_tiles_quant_kernel<IdT, false, 16U><<<1U, 512, 0, st>>>(
                    nullptr,
                    ids_ptr, M, K, E, topk,
                    nullptr, nullptr,
                    num_tiles_d, tile_eid_d, tile_start_d, tile_cnt_d, sorted_tok_d, sorted_slot_d
                );
            }

            const uint32_t total_routes = M * topk;
            const uint32_t max_tiles = std::min<uint32_t>(total_routes, E + (total_routes >> 4));
            const dim3 grid_w1((N + 63U) / 64U, max_tiles, 1U);
            const dim3 grid_w2((K + 31U) / 32U, max_tiles, 1U);
            const size_t smem_w1 = std::max<size_t>(16ULL * row_w1, 16ULL * 65ULL * sizeof(float));
            const size_t smem_w2 = 16ULL * row_w2;
            sm121_moe_tc_tiled_w1_kernel<16U><<<grid_w1, 128, smem_w1, st>>>(
                lat_fp8_ptr, lat_sc_ptr, num_tiles_d, tile_eid_d, tile_start_d, tile_cnt_d,
                sorted_tok_d, sorted_slot_d, w1_ptr, w1_sc_ptr, K, N, clamp_scale, inter_fp8_ptr, inter_sc_ptr
            );
            if (is_w2_col) {
                const dim3 grid_sp((K + 255U) / 256U, max_tiles, 1U);
                sm121_moe_relu2_sparse_w2_col_kernel<256U, 8U, false><<<grid_sp, 128, 0, st>>>(
                    inter_fp8_ptr, inter_sc_ptr, num_tiles_d, tile_eid_d, tile_start_d, tile_cnt_d,
                    sorted_slot_d, w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
                );
            } else {
                sm121_moe_tc_tiled_w2_kernel<16U><<<grid_w2, 128, smem_w2, st>>>(
                    inter_fp8_ptr, inter_sc_ptr, num_tiles_d, tile_eid_d, tile_start_d, tile_cnt_d,
                    sorted_slot_d, w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
                );
            }
        }
    } else if (M <= kMoeDecodeMaxTokens) {
        auto* num_uniq_ptr = reinterpret_cast<uint32_t*>(ws.num_unique.data_ptr<int32_t>());
        auto* uniq_eids_ptr = reinterpret_cast<uint32_t*>(ws.unique_eids.data_ptr<int32_t>());
        auto* grp_cnt_ptr = reinterpret_cast<uint32_t*>(ws.group_cnt.data_ptr<int32_t>());
        auto* grp_tok_ptr = reinterpret_cast<uint32_t*>(ws.group_tok.data_ptr<int32_t>());
        auto* grp_slot_ptr = reinterpret_cast<uint32_t*>(ws.group_slot.data_ptr<int32_t>());

        if (input_is_bf16) {
            sm121_moe_group_from_topk_kernel<IdT, true><<<1, 256, 0, st>>>(
                reinterpret_cast<const uint16_t*>(hidden_states.data_ptr()),
                ids_ptr, M, K, E, topk,
                ws.lat_fp8.data_ptr<uint8_t>(), ws.lat_scale.data_ptr<uint8_t>(),
                num_uniq_ptr, uniq_eids_ptr, grp_cnt_ptr, grp_tok_ptr, grp_slot_ptr
            );
        } else {
            sm121_moe_group_from_topk_kernel<IdT, false><<<1, 256, 0, st>>>(
                nullptr,
                ids_ptr, M, K, E, topk,
                nullptr, nullptr,
                num_uniq_ptr, uniq_eids_ptr, grp_cnt_ptr, grp_tok_ptr, grp_slot_ptr
            );
        }

        const uint32_t max_uniq = std::min(E, M * topk);
        const dim3 grid_w1((N + 63U) / 64U, max_uniq, 1U);
        const size_t row_w1 = K + (K >> 5);
        if (M <= 4U) {
            sm121_moe_tc_grouped_w1_kernel<4U><<<grid_w1, 256, 4ULL * row_w1, st>>>(
                lat_fp8_ptr, lat_sc_ptr, num_uniq_ptr, uniq_eids_ptr,
                grp_cnt_ptr, grp_tok_ptr, grp_slot_ptr,
                w1_ptr, w1_sc_ptr, K, N, clamp_scale, inter_fp8_ptr, inter_sc_ptr
            );
        } else if (M <= 8U) {
            sm121_moe_tc_grouped_w1_kernel<8U><<<grid_w1, 256, 8ULL * row_w1, st>>>(
                lat_fp8_ptr, lat_sc_ptr, num_uniq_ptr, uniq_eids_ptr,
                grp_cnt_ptr, grp_tok_ptr, grp_slot_ptr,
                w1_ptr, w1_sc_ptr, K, N, clamp_scale, inter_fp8_ptr, inter_sc_ptr
            );
        } else if (M <= 16U) {
            sm121_moe_tc_grouped_w1_kernel<16U, false><<<grid_w1, 256, 16ULL * row_w1, st>>>(
                lat_fp8_ptr, lat_sc_ptr, num_uniq_ptr, uniq_eids_ptr,
                grp_cnt_ptr, grp_tok_ptr, grp_slot_ptr,
                w1_ptr, w1_sc_ptr, K, N, clamp_scale, inter_fp8_ptr, inter_sc_ptr
            );
        } else {
            sm121_moe_tc_grouped_w1_kernel<16U, true><<<grid_w1, 256, 16ULL * row_w1, st>>>(
                lat_fp8_ptr, lat_sc_ptr, num_uniq_ptr, uniq_eids_ptr,
                grp_cnt_ptr, grp_tok_ptr, grp_slot_ptr,
                w1_ptr, w1_sc_ptr, K, N, clamp_scale, inter_fp8_ptr, inter_sc_ptr
            );
        }

        if (is_w2_col) {
            const dim3 grid_sp((K + 255U) / 256U, max_uniq, 1U);
            sm121_moe_relu2_sparse_w2_col_kernel<256U, 8U, true><<<grid_sp, 128, 0, st>>>(
                inter_fp8_ptr, inter_sc_ptr, num_uniq_ptr, uniq_eids_ptr,
                nullptr, grp_cnt_ptr, grp_slot_ptr,
                w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
            );
        } else {
            const dim3 grid_w2((K + 31U) / 32U, max_uniq, 1U);
            const size_t smem_w2 = 16ULL * (N + (N >> 5));
            if (M <= 16U) {
                sm121_moe_tc_grouped_w2_kernel<16U, false><<<grid_w2, 128, smem_w2, st>>>(
                    inter_fp8_ptr, inter_sc_ptr, num_uniq_ptr, uniq_eids_ptr,
                    grp_cnt_ptr, grp_slot_ptr,
                    w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
                );
            } else {
                sm121_moe_tc_grouped_w2_kernel<16U, true><<<grid_w2, 128, smem_w2, st>>>(
                    inter_fp8_ptr, inter_sc_ptr, num_uniq_ptr, uniq_eids_ptr,
                    grp_cnt_ptr, grp_slot_ptr,
                    w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
                );
            }
        }
    } else {
        if ((out_stride_m & 3ULL) == 0ULL &&
            (reinterpret_cast<uintptr_t>(out_bf16_ptr) & 7ULL) == 0ULL &&
            !is_stream_capturing(st)) {
            alignas(64) CUtensorMap tm_w2{};
            uint32_t n_slices = 1U;
            uint32_t slice_len = M;
            bool use_router_order = false;
            if (try_launch_moe_tma_prep_and_w1<IdT>(
                    hidden_states, a1q_scale, w1, w1_scale, w2, is_w2_col,
                    topk_weights, topk_ids, clamp_scale, ws, st,
                    tm_w2, n_slices, slice_len, use_router_order)) {
                const uint32_t n_bands = K >> 8U;
                const bool ids_is_i64 = std::is_same<IdT, int64_t>::value;
                for (uint32_t b = 0U; b < n_bands; ++b) {
                    launch_moe_tma_w2_single_band(
                        w2_ptr, w2_scale, is_w2_col,
                        use_router_order, ids_ptr, ids_is_i64, weights_ptr, E, topk,
                        M, K, N, b, n_slices, slice_len, tm_w2,
                        out_bf16_ptr, out_stride_m,
                        nullptr, 0U, nullptr, 0U, 0U, 0U, 0U, 0U, 0,
                        ws, st
                    );
                }
                return;
            }
        }
        auto* exp_counts_ptr = reinterpret_cast<uint32_t*>(ws.exp_counts.data_ptr<int32_t>());
        auto* exp_cursor_ptr = reinterpret_cast<uint32_t*>(ws.exp_cursor.data_ptr<int32_t>());
        auto* csr_tok_ptr = reinterpret_cast<uint32_t*>(ws.csr_tok.data_ptr<int32_t>());
        auto* csr_slot_ptr = reinterpret_cast<uint32_t*>(ws.csr_slot.data_ptr<int32_t>());
        auto* tiles_ptr = reinterpret_cast<MoeCsrWorkTile*>(ws.work_tiles.data_ptr<uint8_t>());
        auto* num_tiles_ptr = reinterpret_cast<uint32_t*>(ws.num_tiles.data_ptr<int32_t>());

        (void)cudaMemsetAsync(exp_counts_ptr, 0, static_cast<size_t>(E) * sizeof(uint32_t), st);
        if (input_is_bf16) {
            sm121_moe_count_and_quant_kernel<IdT, true><<<M, 256, 0, st>>>(
                reinterpret_cast<const uint16_t*>(hidden_states.data_ptr()),
                ids_ptr, M, K, E, topk,
                ws.lat_fp8.data_ptr<uint8_t>(), ws.lat_scale.data_ptr<uint8_t>(),
                exp_counts_ptr
            );
        } else {
            sm121_moe_count_and_quant_kernel<IdT, false><<<M, 256, 0, st>>>(
                nullptr,
                ids_ptr, M, K, E, topk,
                nullptr, nullptr,
                exp_counts_ptr
            );
        }

        const uint32_t total_routes = M * topk;
        if (M >= 1536U) {
            if (moe_hybrid_csr_enabled() && E > 0U) {
                const uint32_t req_batches = moe_csr_batches();
                const uint32_t max_b_for_e = std::max<uint32_t>(1U, (E + 31U) / 32U);
                const uint32_t num_batches = std::min<uint32_t>(req_batches, max_b_for_e);
                const uint32_t e_per_batch = (E + num_batches - 1U) / num_batches;
                const uint64_t active_128_experts_cap =
                    std::min<uint64_t>(e_per_batch, total_routes / 65U);
                const uint32_t max_128_per_batch = static_cast<uint32_t>(
                    (static_cast<uint64_t>(total_routes) + 63ULL * active_128_experts_cap) / 128ULL + 1ULL
                );
                MoeCsrWorkTile* tiles128_base = tiles_ptr;
                MoeCsrWorkTile* tiles64_base = tiles_ptr + static_cast<size_t>(num_batches) * max_128_per_batch;
                auto* batch_cnt_ptr = reinterpret_cast<uint32_t*>(ws.batch_num_tiles.data_ptr<int32_t>());

                sm121_moe_build_hybrid_batched_csr_tiles_kernel<<<1, 256, 0, st>>>(
                    exp_counts_ptr, E, num_batches, e_per_batch, max_128_per_batch,
                    moe_descending_csr_enabled(),
                    exp_cursor_ptr, tiles128_base, tiles64_base, batch_cnt_ptr
                );
                sm121_moe_scatter_csr_kernel<IdT><<<(total_routes + 255U) / 256U, 256, 0, st>>>(
                    ids_ptr, total_routes, E, topk, exp_cursor_ptr, csr_tok_ptr, csr_slot_ptr
                );

                const size_t out_elems = static_cast<size_t>(M) * K;
                (void)cudaMemsetAsync(slot_w2_ptr, 0, out_elems * sizeof(float), st);
                const uint32_t grid_n_w1 = (N + 127U) / 128U;
                const uint32_t grid_n_w2 = (K + 127U) / 128U;

                for (uint32_t b = 0U; b < num_batches; ++b) {
                    const uint32_t e_lo = std::min<uint32_t>(E, b * e_per_batch);
                    const uint32_t e_hi = std::min<uint32_t>(E, (b + 1U) * e_per_batch);
                    if (e_lo >= e_hi) continue;
                    const uint32_t max_64_b = std::min<uint32_t>(e_hi - e_lo, total_routes);
                    const MoeCsrWorkTile* t128_b = tiles128_base + static_cast<size_t>(b) * max_128_per_batch;
                    const MoeCsrWorkTile* t64_b = tiles64_base + e_lo;
                    const uint32_t* cnt128_d = batch_cnt_ptr + b;
                    const uint32_t* cnt64_d = batch_cnt_ptr + kMoeMaxCsrBatches + b;

                    sm121_moe_tc_csr_w1_quant_kernel<128U, 2U, 4U, 4U><<<dim3(grid_n_w1, max_128_per_batch, 1U), 256, 0, st>>>(
                        lat_fp8_ptr, lat_sc_ptr, t128_b, cnt128_d, csr_tok_ptr,
                        w1_ptr, w1_sc_ptr, K, N, clamp_scale, inter_fp8_ptr, inter_sc_ptr
                    );
                    if (max_64_b > 0U) {
                        sm121_moe_tc_csr_w1_quant_kernel<64U, 1U, 8U, 2U><<<dim3(grid_n_w1, max_64_b, 1U), 256, 0, st>>>(
                            lat_fp8_ptr, lat_sc_ptr, t64_b, cnt64_d, csr_tok_ptr,
                            w1_ptr, w1_sc_ptr, K, N, clamp_scale, inter_fp8_ptr, inter_sc_ptr
                        );
                    }
                    if (is_w2_col) {
                        const uint32_t grid_sp_w2 = (K + 255U) / 256U;
                        sm121_moe_relu2_sparse_csr_w2_col_kernel<true><<<dim3(grid_sp_w2, max_128_per_batch, 1U), 128, 0, st>>>(
                            inter_fp8_ptr, inter_sc_ptr, t128_b, cnt128_d,
                            csr_tok_ptr, csr_slot_ptr, weights_ptr,
                            w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
                        );
                        if (max_64_b > 0U) {
                            sm121_moe_relu2_sparse_csr_w2_col_kernel<true><<<dim3(grid_sp_w2, max_64_b, 1U), 128, 0, st>>>(
                                inter_fp8_ptr, inter_sc_ptr, t64_b, cnt64_d,
                                csr_tok_ptr, csr_slot_ptr, weights_ptr,
                                w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
                            );
                        }
                    } else {
                        sm121_moe_tc_csr_w2_kernel<128U, 2U, 4U, true, 4U><<<dim3(grid_n_w2, max_128_per_batch, 1U), 256, 0, st>>>(
                            inter_fp8_ptr, inter_sc_ptr, t128_b, cnt128_d,
                            csr_tok_ptr, csr_slot_ptr, weights_ptr,
                            w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
                        );
                        if (max_64_b > 0U) {
                            sm121_moe_tc_csr_w2_kernel<64U, 1U, 8U, true, 2U><<<dim3(grid_n_w2, max_64_b, 1U), 256, 0, st>>>(
                                inter_fp8_ptr, inter_sc_ptr, t64_b, cnt64_d,
                                csr_tok_ptr, csr_slot_ptr, weights_ptr,
                                w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
                            );
                        }
                    }
                }
                const size_t num_vec4 = out_elems >> 2;
                sm121_moe_cast_f32_to_bf16_vec4_kernel<<<static_cast<uint32_t>((num_vec4 + 255ULL) / 256ULL), 256, 0, st>>>(
                    slot_w2_ptr, out_bf16_ptr, num_vec4, K >> 2, out_stride_m
                );
                return;
            }
            const uint32_t max_tiles = std::min(E, total_routes) + (total_routes / 128U) + 1U;
            sm121_moe_build_csr_tiles_kernel<128U><<<1, 32, 0, st>>>(
                exp_counts_ptr, E, exp_cursor_ptr, tiles_ptr, num_tiles_ptr
            );
            sm121_moe_scatter_csr_kernel<IdT><<<(total_routes + 255U) / 256U, 256, 0, st>>>(
                ids_ptr, total_routes, E, topk, exp_cursor_ptr, csr_tok_ptr, csr_slot_ptr
            );
            sm121_moe_tc_csr_w1_quant_kernel<128U, 2U, 4U, 4U><<<dim3((N + 127U) / 128U, max_tiles, 1U), 256, 0, st>>>(
                lat_fp8_ptr, lat_sc_ptr, tiles_ptr, num_tiles_ptr, csr_tok_ptr,
                w1_ptr, w1_sc_ptr, K, N, clamp_scale, inter_fp8_ptr, inter_sc_ptr
            );
            const size_t out_elems = static_cast<size_t>(M) * K;
            (void)cudaMemsetAsync(slot_w2_ptr, 0, out_elems * sizeof(float), st);
            if (is_w2_col) {
                sm121_moe_relu2_sparse_csr_w2_col_kernel<true><<<dim3((K + 255U) / 256U, max_tiles, 1U), 128, 0, st>>>(
                    inter_fp8_ptr, inter_sc_ptr, tiles_ptr, num_tiles_ptr,
                    csr_tok_ptr, csr_slot_ptr, weights_ptr,
                    w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
                );
            } else {
                sm121_moe_tc_csr_w2_kernel<128U, 2U, 4U, true, 4U><<<dim3((K + 127U) / 128U, max_tiles, 1U), 256, 0, st>>>(
                    inter_fp8_ptr, inter_sc_ptr, tiles_ptr, num_tiles_ptr,
                    csr_tok_ptr, csr_slot_ptr, weights_ptr,
                    w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
                );
            }
            const size_t num_vec4 = out_elems >> 2;
            sm121_moe_cast_f32_to_bf16_vec4_kernel<<<static_cast<uint32_t>((num_vec4 + 255ULL) / 256ULL), 256, 0, st>>>(
                slot_w2_ptr, out_bf16_ptr, num_vec4, K >> 2, out_stride_m
            );
            return;
        }
        const uint32_t max_tiles = std::min(E, total_routes) + (total_routes / 64U) + 1U;
        sm121_moe_build_csr_tiles_kernel<64U><<<1, 32, 0, st>>>(
            exp_counts_ptr, E, exp_cursor_ptr, tiles_ptr, num_tiles_ptr
        );
        sm121_moe_scatter_csr_kernel<IdT><<<(total_routes + 255U) / 256U, 256, 0, st>>>(
            ids_ptr, total_routes, E, topk, exp_cursor_ptr, csr_tok_ptr, csr_slot_ptr
        );
        sm121_moe_tc_csr_w1_quant_kernel<64U, 1U, 8U, 2U><<<dim3((N + 127U) / 128U, max_tiles, 1U), 256, 0, st>>>(
            lat_fp8_ptr, lat_sc_ptr, tiles_ptr, num_tiles_ptr, csr_tok_ptr,
            w1_ptr, w1_sc_ptr, K, N, clamp_scale, inter_fp8_ptr, inter_sc_ptr
        );

        const size_t need_slot_elems = static_cast<size_t>(total_routes) * K;
        if (need_slot_elems > static_cast<size_t>(ws.slot_w2.numel())) {
            // Fallback when [M * topk, K] exceeds preallocated slot_w2 scratch (M > 844 with TMA explicitly disabled).
            const size_t out_elems = static_cast<size_t>(M) * K;
            (void)cudaMemsetAsync(slot_w2_ptr, 0, out_elems * sizeof(float), st);
            if (is_w2_col) {
                sm121_moe_relu2_sparse_csr_w2_col_kernel<true><<<dim3((K + 255U) / 256U, max_tiles, 1U), 128, 0, st>>>(
                    inter_fp8_ptr, inter_sc_ptr, tiles_ptr, num_tiles_ptr,
                    csr_tok_ptr, csr_slot_ptr, weights_ptr,
                    w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
                );
            } else {
                sm121_moe_tc_csr_w2_kernel<64U, 1U, 8U, true, 2U><<<dim3((K + 127U) / 128U, max_tiles, 1U), 256, 0, st>>>(
                    inter_fp8_ptr, inter_sc_ptr, tiles_ptr, num_tiles_ptr,
                    csr_tok_ptr, csr_slot_ptr, weights_ptr,
                    w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
                );
            }
            const size_t num_vec4 = out_elems >> 2;
            sm121_moe_cast_f32_to_bf16_vec4_kernel<<<static_cast<uint32_t>((num_vec4 + 255ULL) / 256ULL), 256, 0, st>>>(
                slot_w2_ptr, out_bf16_ptr, num_vec4, K >> 2, out_stride_m
            );
            return;
        }

        if (is_w2_col) {
            sm121_moe_relu2_sparse_csr_w2_col_kernel<false><<<dim3((K + 255U) / 256U, max_tiles, 1U), 128, 0, st>>>(
                inter_fp8_ptr, inter_sc_ptr, tiles_ptr, num_tiles_ptr,
                csr_tok_ptr, csr_slot_ptr, nullptr,
                w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
            );
        } else {
            sm121_moe_tc_csr_w2_kernel<64U, 1U, 8U, false, 2U><<<dim3((K + 127U) / 128U, max_tiles, 1U), 256, 0, st>>>(
                inter_fp8_ptr, inter_sc_ptr, tiles_ptr, num_tiles_ptr,
                csr_tok_ptr, csr_slot_ptr, nullptr,
                w2_ptr, w2_sc_ptr, K, N, slot_w2_ptr
            );
        }
    }

    if ((K & 3U) == 0U && ((out_stride_m & 3ULL) == 0ULL) &&
        (reinterpret_cast<uintptr_t>(out_bf16_ptr) & 7ULL) == 0ULL) {
        const uint32_t k_vec4 = K >> 2;
        const uint32_t threads_c = (k_vec4 <= 192U) ? 192U : 256U;
        sm121_moe_combine_topk_bf16_vec4_kernel<IdT><<<dim3((k_vec4 + threads_c - 1U) / threads_c, M, 1U), threads_c, 0, st>>>(
            ids_ptr, weights_ptr, slot_w2_ptr, M, E, K, topk, out_bf16_ptr, out_stride_m
        );
    } else {
        sm121_moe_combine_topk_bf16_kernel<IdT><<<dim3((K + 255U) / 256U, M, 1U), 256, 0, st>>>(
            ids_ptr, weights_ptr, slot_w2_ptr, M, E, K, topk, out_bf16_ptr, out_stride_m
        );
    }
}

void moe_mxfp4_forward_op(
    torch::Tensor output,
    torch::Tensor hidden_states,
    std::optional<torch::Tensor> a1q_scale,
    torch::Tensor w1,
    torch::Tensor w1_scale,
    torch::Tensor w2,
    torch::Tensor w2_scale,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    double clamp_scale
) {
    TORCH_CHECK(output.is_cuda() && hidden_states.is_cuda(), "MoE tensors must be on CUDA");
    TORCH_CHECK(output.scalar_type() == torch::kBFloat16, "output must be bfloat16");
    TORCH_CHECK(
        hidden_states.scalar_type() == torch::kBFloat16 ||
            hidden_states.scalar_type() == torch::kFloat8_e4m3fn,
        "hidden_states must be bfloat16 or float8_e4m3fn"
    );
    TORCH_CHECK(
        output.dim() == 2 && output.stride(1) == 1 && output.stride(0) >= output.size(1) &&
            output.size(0) == hidden_states.size(0) && output.size(1) == hidden_states.size(1),
        "output must be 2D [M, K] bfloat16 with stride(1) == 1 and stride(0) >= K"
    );
    TORCH_CHECK(hidden_states.is_contiguous(), "hidden_states must be contiguous");
    TORCH_CHECK(topk_weights.is_contiguous() && topk_weights.scalar_type() == torch::kFloat32, "topk_weights must be contiguous float32");
    TORCH_CHECK(topk_ids.is_contiguous(), "topk_ids must be contiguous");

    const int64_t M = hidden_states.size(0);
    if (M == 0) return;

    const int dev = hidden_states.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();

    const int64_t K = hidden_states.size(1);
    const int64_t E = w1.size(0);
    const int64_t N = w1.size(1);
    const int64_t topk = topk_ids.size(1);
    TORCH_CHECK((K % 128) == 0 && (N % 128) == 0, "Sm121Mxfp4RoutedExperts requires K, N multiples of 128");
    TORCH_CHECK(E <= static_cast<int64_t>(kMoeMaxExperts) && topk <= static_cast<int64_t>(kMoeMaxTopK), "E or topk exceeds static kernel bounds");

    DeviceMoeWorkspace& ws = get_moe_workspace(dev, M, E, topk, K, N);

    if (topk_ids.scalar_type() == torch::kInt32) {
        launch_moe_mxfp4_typed<int32_t>(
            output, hidden_states, a1q_scale, w1, w1_scale, w2, w2_scale,
            topk_weights, topk_ids, static_cast<float>(clamp_scale), ws, st
        );
    } else if (topk_ids.scalar_type() == torch::kInt64) {
        launch_moe_mxfp4_typed<int64_t>(
            output, hidden_states, a1q_scale, w1, w1_scale, w2, w2_scale,
            topk_weights, topk_ids, static_cast<float>(clamp_scale), ws, st
        );
    } else {
        TORCH_CHECK(false, "topk_ids must be int32 or int64");
    }
}

void moe_pack_w2_col_op(
    torch::Tensor dst_w2_col,
    torch::Tensor dst_w2_col_scale,
    torch::Tensor src_w2_row,
    torch::Tensor src_w2_scale
) {
    TORCH_CHECK(
        dst_w2_col.is_cuda() && dst_w2_col_scale.is_cuda() &&
            src_w2_row.is_cuda() && src_w2_scale.is_cuda(),
        "moe_pack_w2_col tensors must be on CUDA"
    );
    TORCH_CHECK(
        dst_w2_col.scalar_type() == torch::kUInt8 &&
            dst_w2_col_scale.scalar_type() == torch::kUInt8 &&
            src_w2_row.scalar_type() == torch::kUInt8 &&
            src_w2_scale.scalar_type() == torch::kUInt8,
        "moe_pack_w2_col expects uint8 tensors"
    );
    TORCH_CHECK(
        dst_w2_col.dim() == 3 && dst_w2_col.is_contiguous() &&
            dst_w2_col_scale.dim() == 3 && dst_w2_col_scale.is_contiguous() &&
            src_w2_row.dim() == 3 && src_w2_row.is_contiguous(),
        "dst_w2_col, dst_w2_col_scale, and src_w2_row must be contiguous 3D uint8 tensors"
    );

    const int64_t E = dst_w2_col.size(0);
    const int64_t N_dst = dst_w2_col.size(1);
    const int64_t K_dst = dst_w2_col.size(2) * 2;
    const int64_t K_src = src_w2_row.size(1);
    const int64_t N_src = src_w2_row.size(2) * 2;
    TORCH_CHECK(
        E > 0 && E <= 65535 && src_w2_row.size(0) == E &&
            K_src <= K_dst && N_src <= N_dst &&
            (K_src % 32) == 0 && (N_src % 32) == 0 &&
            (K_dst % 128) == 0 && (N_dst % 128) == 0 &&
            dst_w2_col_scale.size(0) == E &&
            dst_w2_col_scale.size(1) == (N_dst / 32) &&
            dst_w2_col_scale.size(2) == K_dst,
        "moe_pack_w2_col shape mismatch"
    );

    const int dev = dst_w2_col.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();

    uint8_t* dst_w_ptr = dst_w2_col.data_ptr<uint8_t>();
    const uint8_t* src_w_ptr = src_w2_row.data_ptr<uint8_t>();
    const bool alias_weights = (dst_w_ptr == src_w_ptr);
    if (alias_weights) {
        TORCH_CHECK(
            K_src == K_dst && N_src == N_dst,
            "In-place moe_pack_w2_col requires unpadded K_src == K_dst and N_src == N_dst"
        );
        const int64_t chunk_e = std::min<int64_t>(E, 16);
        const size_t expert_bytes = static_cast<size_t>(K_src) * static_cast<size_t>(N_src / 2);
        torch::Tensor chunk_buf = torch::empty(
            {chunk_e, K_src, N_src / 2},
            src_w2_row.options()
        );
        uint8_t* chunk_ptr = chunk_buf.data_ptr<uint8_t>();
        const uint32_t gx = static_cast<uint32_t>((N_dst + 31) / 32);
        const uint32_t gy = static_cast<uint32_t>((K_dst + 31) / 32);
        for (int64_t e0 = 0; e0 < E; e0 += chunk_e) {
            const int64_t cur_e = std::min<int64_t>(chunk_e, E - e0);
            const size_t byte_off = static_cast<size_t>(e0) * expert_bytes;
            const cudaError_t mc = cudaMemcpyAsync(
                chunk_ptr,
                src_w_ptr + byte_off,
                static_cast<size_t>(cur_e) * expert_bytes,
                cudaMemcpyDeviceToDevice,
                st
            );
            TORCH_CHECK(mc == cudaSuccess, "moe_pack_w2_col chunk D2D copy failed");
            sm121_moe_pack_w2_col_weights_kernel<<<dim3(gx, gy, static_cast<uint32_t>(cur_e)), 256, 0, st>>>(
                chunk_ptr,
                dst_w_ptr + byte_off,
                static_cast<uint32_t>(K_src),
                static_cast<uint32_t>(N_src),
                static_cast<uint32_t>(K_dst),
                static_cast<uint32_t>(N_dst)
            );
        }
    } else {
        if (K_src < K_dst || N_src < N_dst) {
            dst_w2_col.zero_();
        }
        const uint32_t gx = static_cast<uint32_t>((N_dst + 31) / 32);
        const uint32_t gy = static_cast<uint32_t>((K_dst + 31) / 32);
        sm121_moe_pack_w2_col_weights_kernel<<<dim3(gx, gy, static_cast<uint32_t>(E)), 256, 0, st>>>(
            src_w_ptr,
            dst_w_ptr,
            static_cast<uint32_t>(K_src),
            static_cast<uint32_t>(N_src),
            static_cast<uint32_t>(K_dst),
            static_cast<uint32_t>(N_dst)
        );
    }

    if (src_w2_scale.data_ptr() == dst_w2_col_scale.data_ptr()) {
        src_w2_scale = src_w2_scale.clone();
    }
    if (src_w2_scale.dim() == 3) {
        TORCH_CHECK(
            src_w2_scale.size(0) == E &&
                src_w2_scale.size(1) == K_src &&
                src_w2_scale.size(2) == (N_src / 32),
            "Linear src_w2_scale shape mismatch"
        );
        torch::Tensor lin_sc = src_w2_scale.is_contiguous() ? src_w2_scale : src_w2_scale.contiguous();
        const uint32_t B_dst = static_cast<uint32_t>(N_dst / 32);
        const uint32_t B_src = static_cast<uint32_t>(N_src / 32);
        const uint32_t gx = (B_dst + 31U) / 32U;
        const uint32_t gy = (static_cast<uint32_t>(K_dst) + 31U) / 32U;
        sm121_moe_pack_w2_col_scales_linear_kernel<<<dim3(gx, gy, static_cast<uint32_t>(E)), 256, 0, st>>>(
            lin_sc.data_ptr<uint8_t>(),
            dst_w2_col_scale.data_ptr<uint8_t>(),
            static_cast<uint32_t>(K_src),
            B_src,
            static_cast<uint32_t>(K_dst),
            B_dst
        );
    } else if (src_w2_scale.dim() == 6) {
        TORCH_CHECK(
            src_w2_scale.size(0) == 32 &&
                src_w2_scale.size(1) == 4 &&
                src_w2_scale.size(2) == (K_dst / 128) &&
                src_w2_scale.size(3) == 4 &&
                src_w2_scale.size(4) == (N_dst / 128) &&
                src_w2_scale.size(5) == E &&
                src_w2_scale.permute({5, 2, 4, 0, 1, 3}).is_contiguous(),
            "CuTe 6D src_w2_scale layout mismatch"
        );
        const uint32_t B_dst = static_cast<uint32_t>(N_dst / 32);
        const uint32_t gx = (static_cast<uint32_t>(K_dst) + 255U) / 256U;
        sm121_moe_pack_w2_col_scales_cute_kernel<<<dim3(gx, B_dst, static_cast<uint32_t>(E)), 256, 0, st>>>(
            src_w2_scale.data_ptr<uint8_t>(),
            dst_w2_col_scale.data_ptr<uint8_t>(),
            static_cast<uint32_t>(K_dst),
            B_dst
        );
    } else {
        TORCH_CHECK(false, "src_w2_scale must be 3D linear or 6D CuTe MMA layout");
    }
}

// ============================================================================
// PART 2: SM121 Gated DeltaProduct (GDP, K=128, V=64, J=3) Decode & Prefill
// ============================================================================

M5_DEVICE float compute_gdp_log_gamma(
    float decay_logit,
    float a_log,
    float dt_bias,
    float lower_bound,
    bool has_lower_bound
) noexcept {
    const float x = decay_logit + dt_bias;
    const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
    float log_g = -expf(a_log) * sp;
    if (has_lower_bound && log_g < lower_bound) {
        log_g = lower_bound;
    }
    return log_g;
}

M5_DEVICE float compute_gdp_gamma(
    float decay_logit,
    float a_log,
    float dt_bias,
    float lower_bound,
    bool has_lower_bound
) noexcept {
    return expf(compute_gdp_log_gamma(decay_logit, a_log, dt_bias, lower_bound, has_lower_bound));
}

M5_DEVICE float load_scalar_f32(const void* base, int64_t elem_offset, bool is_bf16) noexcept {
    if (is_bf16) {
        return bf16_u16_to_f32(reinterpret_cast<const uint16_t*>(base)[elem_offset]);
    }
    return reinterpret_cast<const float*>(base)[elem_offset];
}

// Single-launch, zero-workspace, 100% CUDA-Graph-safe Cake GDP Decode / MTP / Ragged CopyDrafter Verify Kernel!
// Grid: dim3(num_heads, 8, batch), Block: 32 threads (1 warp per 8 V-rows of (b, h)).
// Supports both uniform [B, W, ...] windows (qsl == nullptr) and ragged [1, T, ...] windows (qsl = int32 [B + 1]).
template <typename ReadSlotT, typename SnapSlotT>
__global__ void sm121_cake_gdp_mtp_kernel(
    const uint16_t* __restrict__ q,          // [B, W, H, 128] or [1, T, H, 128]
    int64_t q_sb, int64_t q_sw, int64_t q_sh,
    const uint16_t* __restrict__ k,          // [B, W, J, H, 128] or [1, T, J, H, 128]
    int64_t k_sb, int64_t k_sw, int64_t k_sj, int64_t k_sh,
    const uint16_t* __restrict__ v,          // [B, W, J, H, 64] or [1, T, J, H, 64]
    int64_t v_sb, int64_t v_sw, int64_t v_sj, int64_t v_sh,
    float* __restrict__ ssm_state,           // [P, H, 64, 128]
    int64_t st_sp, int64_t st_sh,
    const ReadSlotT* __restrict__ read_slots,// [B]
    int64_t rs_sb,
    const void* __restrict__ a_log,          // [H]
    bool a_log_bf16,
    const void* __restrict__ decay,          // [B, W, H] or [1, T, H]
    int64_t dec_sb, int64_t dec_sw, int64_t dec_sh, bool dec_bf16,
    const void* __restrict__ dt_bias,        // [H]
    bool dt_bias_bf16,
    const void* __restrict__ beta_updates,   // [B, W, J, H] or [1, T, J, H]
    int64_t bet_sb, int64_t bet_sw, int64_t bet_sj, int64_t bet_sh, bool bet_bf16,
    const SnapSlotT* __restrict__ snap_slots,// [B, max_W] or nullptr
    int64_t sn_sb, int64_t sn_sw,
    const int32_t* __restrict__ qsl,         // [B + 1] or nullptr
    const int32_t* __restrict__ ytree_ctrl,  // [4] (active, split_parent_w, primary_end_w, past_len) or nullptr
    uint16_t* __restrict__ output,           // [B, W, H, 64] or [1, T, H, 64]
    int64_t out_sb, int64_t out_sw, int64_t out_sh,
    uint32_t width,
    uint32_t num_householder,
    float lower_bound,
    bool has_lower_bound
) {
    constexpr uint32_t kQkDim = 128U;
    constexpr float kInvSqrtDk = 0.08838834764831845f; // 1.0f / sqrt(128.0f)

    __shared__ float s_q[kQkDim];
    __shared__ float s_k[4][kQkDim];
    __shared__ float s_gamma;
    __shared__ float s_beta[4];

    const uint32_t h = blockIdx.x;
    const uint32_t v_tile = blockIdx.y;
    const uint32_t b = blockIdx.z;
    const uint32_t lane = threadIdx.x;
    const uint32_t vd = (v_tile << 3) + (lane >> 2); // 0..63
    const uint32_t sub = lane & 3U;                  // 0..3

    uint32_t t0 = 0U;
    uint32_t seq_width = width;
    if (qsl != nullptr) {
        const int32_t s0 = qsl[b];
        const int32_t s1 = qsl[b + 1U];
        t0 = (s0 > 0) ? static_cast<uint32_t>(s0) : 0U;
        seq_width = (s1 > s0) ? static_cast<uint32_t>(s1 - s0) : 0U;
    }
    if (seq_width == 0U) return;

    const int64_t rslot = static_cast<int64_t>(read_slots[b * rs_sb]);
    if (rslot < 0) {
        if (sub == 0U) {
            for (uint32_t w = 0U; w < seq_width; ++w) {
                const int64_t out_base = (qsl != nullptr) ? (static_cast<int64_t>(t0 + w) * out_sw) : (b * out_sb + w * out_sw);
                output[out_base + h * out_sh + vd] = 0U;
            }
        }
        return;
    }

    const float a_val = load_scalar_f32(a_log, h, a_log_bf16);
    const float dt_val = load_scalar_f32(dt_bias, h, dt_bias_bf16);

    const float* s_init = ssm_state + rslot * st_sp + static_cast<int64_t>(h) * st_sh;
    float s_reg[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        s_reg[i] = s_init[vd * kQkDim + (static_cast<uint32_t>(i) * 4U + sub)];
    }

    const bool ytree_on =
        (b == 0U) && (snap_slots != nullptr) && (ytree_ctrl != nullptr) && (ytree_ctrl[0] != 0);
    const uint32_t ytree_split_w = ytree_on ? static_cast<uint32_t>(ytree_ctrl[1]) : 0U;
    const uint32_t ytree_alt_w0 =
        ytree_on ? (static_cast<uint32_t>(ytree_ctrl[2]) + 1U) : 0xFFFFFFFFU;

    for (uint32_t w = 0U; w < seq_width; ++w) {
        if (ytree_on && w == ytree_alt_w0 && ytree_split_w < w) {
            const int64_t br_slot = static_cast<int64_t>(snap_slots[b * sn_sb + ytree_split_w * sn_sw]);
            if (br_slot >= 0) {
                const float* s_br = ssm_state + br_slot * st_sp + static_cast<int64_t>(h) * st_sh;
                #pragma unroll
                for (int i = 0; i < 32; ++i) {
                    s_reg[i] = s_br[vd * kQkDim + (static_cast<uint32_t>(i) * 4U + sub)];
                }
            }
        }
        const int64_t q_base = (qsl != nullptr) ? (static_cast<int64_t>(t0 + w) * q_sw) : (b * q_sb + w * q_sw);
        const int64_t k_base = (qsl != nullptr) ? (static_cast<int64_t>(t0 + w) * k_sw) : (b * k_sb + w * k_sw);
        const int64_t v_base = (qsl != nullptr) ? (static_cast<int64_t>(t0 + w) * v_sw) : (b * v_sb + w * v_sw);
        const int64_t dec_base = (qsl != nullptr) ? (static_cast<int64_t>(t0 + w) * dec_sw) : (b * dec_sb + w * dec_sw);
        const int64_t bet_base = (qsl != nullptr) ? (static_cast<int64_t>(t0 + w) * bet_sw) : (b * bet_sb + w * bet_sw);
        const int64_t out_base = (qsl != nullptr) ? (static_cast<int64_t>(t0 + w) * out_sw) : (b * out_sb + w * out_sw);

        // 1. Warp-parallel load & L2-norm of Q [128]
        {
            const uint16_t* qp = q + q_base + h * q_sh + (lane << 2);
            const uint2 raw = *reinterpret_cast<const uint2*>(qp);
            float q0 = bf16_u16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFU));
            float q1 = bf16_u16_to_f32(static_cast<uint16_t>(raw.x >> 16));
            float q2 = bf16_u16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFU));
            float q3 = bf16_u16_to_f32(static_cast<uint16_t>(raw.y >> 16));
            float q_sq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
            q_sq += __shfl_xor_sync(0xFFFFFFFFU, q_sq, 16);
            q_sq += __shfl_xor_sync(0xFFFFFFFFU, q_sq, 8);
            q_sq += __shfl_xor_sync(0xFFFFFFFFU, q_sq, 4);
            q_sq += __shfl_xor_sync(0xFFFFFFFFU, q_sq, 2);
            q_sq += __shfl_xor_sync(0xFFFFFFFFU, q_sq, 1);
            const float q_sc = rsqrtf(q_sq + 1e-6f) * kInvSqrtDk;
            s_q[(lane << 2) + 0U] = q0 * q_sc;
            s_q[(lane << 2) + 1U] = q1 * q_sc;
            s_q[(lane << 2) + 2U] = q2 * q_sc;
            s_q[(lane << 2) + 3U] = q3 * q_sc;
        }

        // 2. Warp-parallel load & L2-norm of K_0..K_{J-1} [128]
        for (uint32_t j = 0U; j < num_householder; ++j) {
            const uint16_t* kp = k + k_base + j * k_sj + h * k_sh + (lane << 2);
            const uint2 raw = *reinterpret_cast<const uint2*>(kp);
            float k0 = bf16_u16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFU));
            float k1 = bf16_u16_to_f32(static_cast<uint16_t>(raw.x >> 16));
            float k2 = bf16_u16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFU));
            float k3 = bf16_u16_to_f32(static_cast<uint16_t>(raw.y >> 16));
            float k_sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
            k_sq += __shfl_xor_sync(0xFFFFFFFFU, k_sq, 16);
            k_sq += __shfl_xor_sync(0xFFFFFFFFU, k_sq, 8);
            k_sq += __shfl_xor_sync(0xFFFFFFFFU, k_sq, 4);
            k_sq += __shfl_xor_sync(0xFFFFFFFFU, k_sq, 2);
            k_sq += __shfl_xor_sync(0xFFFFFFFFU, k_sq, 1);
            const float k_sc = rsqrtf(k_sq + 1e-6f);
            s_k[j][(lane << 2) + 0U] = k0 * k_sc;
            s_k[j][(lane << 2) + 1U] = k1 * k_sc;
            s_k[j][(lane << 2) + 2U] = k2 * k_sc;
            s_k[j][(lane << 2) + 3U] = k3 * k_sc;
        }

        if (lane == 0U) {
            const float dec_val = load_scalar_f32(decay, dec_base + h * dec_sh, dec_bf16);
            s_gamma = compute_gdp_gamma(dec_val, a_val, dt_val, lower_bound, has_lower_bound);
        }
        if (lane < num_householder) {
            const float b_logit = load_scalar_f32(
                beta_updates, bet_base + lane * bet_sj + h * bet_sh, bet_bf16
            );
            s_beta[lane] = 1.0f / (1.0f + expf(-b_logit));
        }
        __syncwarp();

        // 3. Apply decay & J Householder updates in registers
        const float gamma = s_gamma;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            s_reg[i] *= gamma;
        }

        for (uint32_t j = 0U; j < num_householder; ++j) {
            const float beta = s_beta[j];
            const float vj = bf16_u16_to_f32(v[v_base + j * v_sj + h * v_sh + vd]);
            float p_sk = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                p_sk = fmaf(s_reg[i], s_k[j][static_cast<uint32_t>(i) * 4U + sub], p_sk);
            }
            p_sk += __shfl_down_sync(0xFFFFFFFFU, p_sk, 2);
            p_sk += __shfl_down_sync(0xFFFFFFFFU, p_sk, 1);
            const float sk = __shfl_sync(0xFFFFFFFFU, p_sk, lane & 28U);
            const float neg_delta = -beta * (sk - vj);
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                s_reg[i] = fmaf(neg_delta, s_k[j][static_cast<uint32_t>(i) * 4U + sub], s_reg[i]);
            }
        }

        // 4. Readout S @ q_hat -> BF16 output
        float p_out = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            p_out = fmaf(s_reg[i], s_q[static_cast<uint32_t>(i) * 4U + sub], p_out);
        }
        p_out += __shfl_down_sync(0xFFFFFFFFU, p_out, 2);
        p_out += __shfl_down_sync(0xFFFFFFFFU, p_out, 1);
        if (sub == 0U) {
            output[out_base + h * out_sh + vd] = f32_to_bf16_u16(p_out);
        }

        if (snap_slots != nullptr) {
            const int64_t dst_slot = static_cast<int64_t>(snap_slots[b * sn_sb + w * sn_sw]);
            if (dst_slot >= 0) {
                float* s_dst = ssm_state + dst_slot * st_sp + static_cast<int64_t>(h) * st_sh;
                #pragma unroll
                for (int i = 0; i < 32; ++i) {
                    s_dst[vd * kQkDim + (static_cast<uint32_t>(i) * 4U + sub)] = s_reg[i];
                }
            }
        }
        __syncwarp();
    }

    if (snap_slots == nullptr) {
        float* s_dst = ssm_state + rslot * st_sp + static_cast<int64_t>(h) * st_sh;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            s_dst[vd * kQkDim + (static_cast<uint32_t>(i) * 4U + sub)] = s_reg[i];
        }
    }
}

void cake_gdp_mtp_op(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor ssm_state,
    torch::Tensor read_slots,
    torch::Tensor a_log,
    torch::Tensor decay,
    torch::Tensor dt_bias,
    torch::Tensor beta_updates,
    std::optional<torch::Tensor> snapshot_slots,
    std::optional<torch::Tensor> query_start_loc,
    torch::Tensor output,
    double lower_bound,
    bool has_lower_bound,
    std::optional<torch::Tensor> ytree_ctrl
) {
    TORCH_CHECK(q.is_cuda() && ssm_state.is_cuda(), "GDP tensors must be on CUDA");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && k.scalar_type() == torch::kBFloat16 && v.scalar_type() == torch::kBFloat16, "q, k, v must be bfloat16");
    TORCH_CHECK(ssm_state.scalar_type() == torch::kFloat32, "ssm_state must be float32");
    TORCH_CHECK(output.scalar_type() == torch::kBFloat16, "output must be bfloat16");
    TORCH_CHECK(q.stride(-1) == 1 && k.stride(-1) == 1 && v.stride(-1) == 1 && output.stride(-1) == 1 && ssm_state.stride(-1) == 1, "innermost dim must have stride 1");

    const int64_t B = read_slots.size(0);
    const int64_t W = q.size(1);
    const int64_t H = q.size(2);
    const int64_t K = q.size(3);
    const int64_t J = v.size(2);
    const int64_t V = v.size(4);
    if (B == 0 || W == 0) return;
    TORCH_CHECK(K == 128 && V == 64 && J <= 4, "cake_gdp_mtp supports K=128, V=64, J<=4");

    const int32_t* qsl_ptr = nullptr;
    if (query_start_loc.has_value()) {
        TORCH_CHECK(
            query_start_loc->is_contiguous() && query_start_loc->scalar_type() == torch::kInt32,
            "cake_gdp_mtp query_start_loc must be contiguous int32"
        );
        qsl_ptr = query_start_loc->data_ptr<int32_t>();
    }
    const int32_t* ytree_ptr = nullptr;
    if (ytree_ctrl.has_value()) {
        TORCH_CHECK(
            ytree_ctrl->is_cuda() && ytree_ctrl->is_contiguous() &&
                ytree_ctrl->scalar_type() == torch::kInt32 && ytree_ctrl->numel() >= 4,
            "cake_gdp_mtp ytree_ctrl must be contiguous CUDA int32[>=4]"
        );
        ytree_ptr = ytree_ctrl->data_ptr<int32_t>();
    }

    const int dev = q.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();

    const dim3 grid(static_cast<uint32_t>(H), 8U, static_cast<uint32_t>(B));
    const bool has_snap = snapshot_slots.has_value();
    const int64_t sn_sb = has_snap ? snapshot_slots->stride(0) : 0;
    const int64_t sn_sw = has_snap ? snapshot_slots->stride(1) : 0;

    auto dispatch = [&](auto rs_tag, auto sn_tag) {
        using RS = decltype(rs_tag);
        using SN = decltype(sn_tag);
        const RS* rs_ptr = read_slots.data_ptr<RS>();
        const SN* sn_ptr = has_snap ? snapshot_slots->data_ptr<SN>() : nullptr;
        sm121_cake_gdp_mtp_kernel<RS, SN><<<grid, 32, 0, st>>>(
            reinterpret_cast<const uint16_t*>(q.data_ptr()),
            q.stride(0), q.stride(1), q.stride(2),
            reinterpret_cast<const uint16_t*>(k.data_ptr()),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            reinterpret_cast<const uint16_t*>(v.data_ptr()),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            ssm_state.data_ptr<float>(),
            ssm_state.stride(0), ssm_state.stride(1),
            rs_ptr, read_slots.stride(0),
            a_log.data_ptr(), a_log.scalar_type() == torch::kBFloat16,
            decay.data_ptr(), decay.stride(0), decay.stride(1), decay.stride(2), decay.scalar_type() == torch::kBFloat16,
            dt_bias.data_ptr(), dt_bias.scalar_type() == torch::kBFloat16,
            beta_updates.data_ptr(), beta_updates.stride(0), beta_updates.stride(1), beta_updates.stride(2), beta_updates.stride(3), beta_updates.scalar_type() == torch::kBFloat16,
            sn_ptr, sn_sb, sn_sw,
            qsl_ptr,
            ytree_ptr,
            reinterpret_cast<uint16_t*>(output.data_ptr()),
            output.stride(0), output.stride(1), output.stride(2),
            static_cast<uint32_t>(W),
            static_cast<uint32_t>(J),
            static_cast<float>(lower_bound),
            has_lower_bound
        );
    };

    const bool rs_i64 = (read_slots.scalar_type() == torch::kInt64);
    const bool sn_i64 = has_snap && (snapshot_slots->scalar_type() == torch::kInt64);
    if (!rs_i64 && !sn_i64) {
        dispatch(int32_t{}, int32_t{});
    } else if (rs_i64 && !sn_i64) {
        dispatch(int64_t{}, int32_t{});
    } else if (!rs_i64 && sn_i64) {
        dispatch(int32_t{}, int64_t{});
    } else {
        dispatch(int64_t{}, int64_t{});
    }
}

// 48-CTA (12 heads x 4 V-tiles x num_seqs) x 256T (8 warps/CTA = 8 warps/SM)
// 16-Token SMEM-Batched Register-Resident GDP Prefill Kernel (3.14 ms @ 4K, 1.34x faster than FLA WY chunk_gated_delta_rule)!
template <typename IdxT, typename CuT, typename CkptIdxT>
__global__ void __launch_bounds__(256, 1) sm121_gdp_prefill_in_pool_kernel(
    const uint16_t* __restrict__ q,          // [T, H, 128]
    int64_t q_st, int64_t q_sh,
    const uint16_t* __restrict__ k,          // [T, H, 3, 128]
    int64_t k_st, int64_t k_sh, int64_t k_sj,
    const uint16_t* __restrict__ v,          // [T, H, 3, 64]
    int64_t v_st, int64_t v_sh, int64_t v_sj,
    const void* __restrict__ decay,          // [T, H]
    int64_t dec_st, int64_t dec_sh, bool dec_bf16,
    const void* __restrict__ beta_logits,    // [T, H, 3]
    int64_t bet_st, int64_t bet_sh, int64_t bet_sj, bool bet_bf16,
    const void* __restrict__ a_log,          // [H]
    bool a_log_bf16,
    const void* __restrict__ dt_bias,        // [H]
    bool dt_bias_bf16,
    float* __restrict__ ssm_state,           // [P, H, 64, 128]
    int64_t st_sp, int64_t st_sh,
    const IdxT* __restrict__ state_indices,  // [S]
    int64_t si_s,
    const bool* __restrict__ has_init_state, // [S] (nullable)
    const CuT* __restrict__ cu_seqlens,      // [S + 1]
    uint16_t* __restrict__ out,              // [T, H, 64]
    int64_t out_st, int64_t out_sh,
    float lower_bound,
    bool has_lower_bound,
    const int32_t* __restrict__ ckpt_offsets, // [C] (nullable)
    const CkptIdxT* __restrict__ ckpt_slots,  // [C] (nullable)
    int64_t ckpt_ss,
    const int32_t* __restrict__ ckpt_indptr,  // [S + 1] (nullable)
    int64_t num_ckpts
) {
    constexpr uint32_t kQkDim = 128U;
    constexpr uint32_t kChunk = 16U;
    constexpr float kInvSqrtDk = 0.08838834764831845f;

    __shared__ __align__(16) float s_q[kChunk][kQkDim];
    __shared__ __align__(16) float s_k[kChunk][3][kQkDim];
    __shared__ float s_v[kChunk][3][16];
    __shared__ float s_gamma[kChunk];
    __shared__ float s_beta[kChunk][3];

    const uint32_t h = blockIdx.x;
    const uint32_t v_tile = blockIdx.y; // 0..3 -> 16 V-rows per CTA
    const uint32_t seq = blockIdx.z;
    const uint32_t tid = threadIdx.x;   // 0..255
    const uint32_t wid = tid >> 5;      // 0..7
    const uint32_t lane = tid & 31U;    // 0..31

    const int64_t bos = static_cast<int64_t>(cu_seqlens[seq]);
    const int64_t eos = static_cast<int64_t>(cu_seqlens[seq + 1U]);
    if (eos <= bos) return;

    int64_t ckpt_cur = 0;
    int64_t ckpt_end = 0;
    if (ckpt_offsets != nullptr && ckpt_slots != nullptr) {
        if (ckpt_indptr != nullptr) {
            ckpt_cur = static_cast<int64_t>(ckpt_indptr[seq]);
            ckpt_end = static_cast<int64_t>(ckpt_indptr[seq + 1U]);
        } else if (static_cast<int64_t>(seq) < num_ckpts) {
            ckpt_cur = static_cast<int64_t>(seq);
            ckpt_end = ckpt_cur + 1;
        }
    }

    const int64_t state_slot = static_cast<int64_t>(state_indices[seq * si_s]);
    const bool load_init = (state_slot >= 0) && (has_init_state == nullptr || has_init_state[seq]);

    const uint32_t vd_base = v_tile * 16U;
    const uint32_t vr = tid >> 4;          // 0..15 (half-warp of 16 threads per V-row)
    const uint32_t sub = tid & 15U;        // 0..15 (8 contiguous K cols: sub*8 .. sub*8+7)
    const uint32_t vd = vd_base + vr;      // 0..63
    const uint32_t k_off = sub * 8U;

    const float a_val = load_scalar_f32(a_log, h, a_log_bf16);
    const float dt_val = load_scalar_f32(dt_bias, h, dt_bias_bf16);

    float s_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (load_init) {
        const float* s_src = ssm_state + state_slot * st_sp + static_cast<int64_t>(h) * st_sh + vd * kQkDim + k_off;
        const float4 lo = *reinterpret_cast<const float4*>(s_src);
        const float4 hi = *reinterpret_cast<const float4*>(s_src + 4);
        s_reg[0] = lo.x; s_reg[1] = lo.y; s_reg[2] = lo.z; s_reg[3] = lo.w;
        s_reg[4] = hi.x; s_reg[5] = hi.y; s_reg[6] = hi.z; s_reg[7] = hi.w;
    }

    for (int64_t chunk_bos = bos; chunk_bos < eos; chunk_bos += kChunk) {
        const uint32_t chunk_len = static_cast<uint32_t>(
            (eos - chunk_bos < static_cast<int64_t>(kChunk)) ? (eos - chunk_bos) : static_cast<int64_t>(kChunk)
        );

        // 1. Cooperative 8-warp load & L2-norm of 16 Q [128] & 48 K [128] vectors
        for (uint32_t t = wid; t < chunk_len; t += 8U) {
            const int64_t gt = chunk_bos + t;
            const uint2 raw = *reinterpret_cast<const uint2*>(q + gt * q_st + h * q_sh + (lane << 2));
            float q0 = bf16_u16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFU));
            float q1 = bf16_u16_to_f32(static_cast<uint16_t>(raw.x >> 16));
            float q2 = bf16_u16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFU));
            float q3 = bf16_u16_to_f32(static_cast<uint16_t>(raw.y >> 16));
            float q_sq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
            q_sq += __shfl_xor_sync(0xFFFFFFFFU, q_sq, 16);
            q_sq += __shfl_xor_sync(0xFFFFFFFFU, q_sq, 8);
            q_sq += __shfl_xor_sync(0xFFFFFFFFU, q_sq, 4);
            q_sq += __shfl_xor_sync(0xFFFFFFFFU, q_sq, 2);
            q_sq += __shfl_xor_sync(0xFFFFFFFFU, q_sq, 1);
            const float q_sc = rsqrtf(q_sq + 1e-6f) * kInvSqrtDk;
            *reinterpret_cast<float4*>(&s_q[t][lane << 2]) =
                make_float4(q0 * q_sc, q1 * q_sc, q2 * q_sc, q3 * q_sc);
        }

        for (uint32_t idx = wid; idx < chunk_len * 3U; idx += 8U) {
            const uint32_t t = idx / 3U;
            const uint32_t j = idx - t * 3U;
            const int64_t gt = chunk_bos + t;
            const uint2 raw = *reinterpret_cast<const uint2*>(k + gt * k_st + h * k_sh + j * k_sj + (lane << 2));
            float k0 = bf16_u16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFU));
            float k1 = bf16_u16_to_f32(static_cast<uint16_t>(raw.x >> 16));
            float k2 = bf16_u16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFU));
            float k3 = bf16_u16_to_f32(static_cast<uint16_t>(raw.y >> 16));
            float k_sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
            k_sq += __shfl_xor_sync(0xFFFFFFFFU, k_sq, 16);
            k_sq += __shfl_xor_sync(0xFFFFFFFFU, k_sq, 8);
            k_sq += __shfl_xor_sync(0xFFFFFFFFU, k_sq, 4);
            k_sq += __shfl_xor_sync(0xFFFFFFFFU, k_sq, 2);
            k_sq += __shfl_xor_sync(0xFFFFFFFFU, k_sq, 1);
            const float k_sc = rsqrtf(k_sq + 1e-6f);
            *reinterpret_cast<float4*>(&s_k[t][j][lane << 2]) =
                make_float4(k0 * k_sc, k1 * k_sc, k2 * k_sc, k3 * k_sc);
        }

        for (uint32_t idx = tid; idx < chunk_len * 48U; idx += 256U) {
            const uint32_t t = idx / 48U;
            const uint32_t rem = idx - t * 48U;
            const uint32_t j = rem >> 4;
            const uint32_t r16 = rem & 15U;
            s_v[t][j][r16] = bf16_u16_to_f32(v[(chunk_bos + t) * v_st + h * v_sh + j * v_sj + vd_base + r16]);
        }

        if (tid < chunk_len) {
            const float dec_val = load_scalar_f32(decay, (chunk_bos + tid) * dec_st + h * dec_sh, dec_bf16);
            s_gamma[tid] = compute_gdp_gamma(dec_val, a_val, dt_val, lower_bound, has_lower_bound);
        }
        if (tid < chunk_len * 3U) {
            const uint32_t t = tid / 3U;
            const uint32_t j = tid - t * 3U;
            const float b_logit = load_scalar_f32(beta_logits, (chunk_bos + t) * bet_st + h * bet_sh + j * bet_sj, bet_bf16);
            s_beta[t][j] = 1.0f / (1.0f + expf(-b_logit));
        }
        __syncthreads();

        // 2. Zero-barrier 16-token register-resident Householder recurrence
        for (uint32_t t = 0U; t < chunk_len; ++t) {
            const float gamma = s_gamma[t];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                s_reg[c] *= gamma;
            }

            #pragma unroll
            for (uint32_t j = 0U; j < 3U; ++j) {
                const float4 kl = *reinterpret_cast<const float4*>(&s_k[t][j][k_off]);
                const float4 kh = *reinterpret_cast<const float4*>(&s_k[t][j][k_off + 4U]);
                float p_sk = s_reg[0] * kl.x + s_reg[1] * kl.y + s_reg[2] * kl.z + s_reg[3] * kl.w
                           + s_reg[4] * kh.x + s_reg[5] * kh.y + s_reg[6] * kh.z + s_reg[7] * kh.w;
                p_sk += __shfl_xor_sync(0xFFFFFFFFU, p_sk, 8);
                p_sk += __shfl_xor_sync(0xFFFFFFFFU, p_sk, 4);
                p_sk += __shfl_xor_sync(0xFFFFFFFFU, p_sk, 2);
                p_sk += __shfl_xor_sync(0xFFFFFFFFU, p_sk, 1);
                const float neg_delta = -s_beta[t][j] * (p_sk - s_v[t][j][vr]);
                s_reg[0] = fmaf(neg_delta, kl.x, s_reg[0]);
                s_reg[1] = fmaf(neg_delta, kl.y, s_reg[1]);
                s_reg[2] = fmaf(neg_delta, kl.z, s_reg[2]);
                s_reg[3] = fmaf(neg_delta, kl.w, s_reg[3]);
                s_reg[4] = fmaf(neg_delta, kh.x, s_reg[4]);
                s_reg[5] = fmaf(neg_delta, kh.y, s_reg[5]);
                s_reg[6] = fmaf(neg_delta, kh.z, s_reg[6]);
                s_reg[7] = fmaf(neg_delta, kh.w, s_reg[7]);
            }

            const float4 ql = *reinterpret_cast<const float4*>(&s_q[t][k_off]);
            const float4 qh = *reinterpret_cast<const float4*>(&s_q[t][k_off + 4U]);
            float p_out = s_reg[0] * ql.x + s_reg[1] * ql.y + s_reg[2] * ql.z + s_reg[3] * ql.w
                        + s_reg[4] * qh.x + s_reg[5] * qh.y + s_reg[6] * qh.z + s_reg[7] * qh.w;
            p_out += __shfl_xor_sync(0xFFFFFFFFU, p_out, 8);
            p_out += __shfl_xor_sync(0xFFFFFFFFU, p_out, 4);
            p_out += __shfl_xor_sync(0xFFFFFFFFU, p_out, 2);
            p_out += __shfl_xor_sync(0xFFFFFFFFU, p_out, 1);
            if (sub == 0U) {
                out[(chunk_bos + t) * out_st + h * out_sh + vd] = f32_to_bf16_u16(p_out);
            }
            if (ckpt_cur < ckpt_end) {
                const int64_t rel_pos = (chunk_bos - bos) + static_cast<int64_t>(t) + 1;
                while (ckpt_cur < ckpt_end && ckpt_offsets[ckpt_cur] <= 0) {
                    ++ckpt_cur;
                }
                if (ckpt_cur < ckpt_end && rel_pos == static_cast<int64_t>(ckpt_offsets[ckpt_cur])) {
                    const int64_t c_slot = static_cast<int64_t>(ckpt_slots[ckpt_cur * ckpt_ss]);
                    if (c_slot >= 0) {
                        float* c_dst = ssm_state + c_slot * st_sp + static_cast<int64_t>(h) * st_sh + vd * kQkDim + k_off;
                        *reinterpret_cast<float4*>(c_dst) = make_float4(s_reg[0], s_reg[1], s_reg[2], s_reg[3]);
                        *reinterpret_cast<float4*>(c_dst + 4) = make_float4(s_reg[4], s_reg[5], s_reg[6], s_reg[7]);
                    }
                    ++ckpt_cur;
                }
            }
        }
        __syncthreads();
    }

    if (state_slot >= 0) {
        float* s_dst = ssm_state + state_slot * st_sp + static_cast<int64_t>(h) * st_sh + vd * kQkDim + k_off;
        *reinterpret_cast<float4*>(s_dst) = make_float4(s_reg[0], s_reg[1], s_reg[2], s_reg[3]);
        *reinterpret_cast<float4*>(s_dst + 4) = make_float4(s_reg[4], s_reg[5], s_reg[6], s_reg[7]);
    }
}

// ============================================================================
// PART 2B: L2-Resident WY-Factorized SM121 Tensor Core GDP Prefill (Wave 3A-1)
//   Replaces 48 serial Householder shuffle chains per 16-token chunk with:
//     1. sm121_gdp_wy_prep_kernel<<<(nc, H, S), 256>>>  (2 CTAs/SM, 48x48 Schur tri-inv)
//     2. sm121_gdp_wy_scan_v16_kernel<<<(4, H, S), 256>>> (cp.async double-buffered m16n8k16)
//   Preserves exact 16-token (and arbitrary offset) FP32 ssm_state prefix snapshots.
// ============================================================================

constexpr int kGdpWyChunkB = 16;
constexpr int kGdpWyChunkM = 48;       // 3 * kGdpWyChunkB
constexpr int kGdpWyScFloats = 100;    // 25 float4s (400 B, 16B-aligned): expG[16], exp(Gend-G)[16], beta*expG[48], exp(Gend), pad[3], raw G[16]
constexpr int kGdpWyMaxHeadChunks = 384;   // TP=2 (H<=12): 12 heads x 32 chunks = 512 tok/superchunk -> 10.63 MiB L2
constexpr int kGdpWyAllocHeadChunks = 576; // TP=1 (H=24):  24 heads x 24 chunks = 384 tok/superchunk -> 15.95 MiB (<67% of 24 MiB L2)
constexpr int kGdpWyMaxSeqs = 16;
constexpr int kGdpWyMaxHeads = 32;

M5_DEVICE uint32_t gdp_half2_to_u32(__half2 h) noexcept {
    uint32_t u = 0U;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

M5_DEVICE float gdp_warp_reduce_sum(float v) noexcept {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 1);
    return v;
}

M5_DEVICE void gdp_mma_f16_m16n8k16(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1
) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
    );
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

M5_DEVICE void gdp_cp_async_ca_16(void* dst_smem, const void* src_gmem) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src_gmem));
#else
    *reinterpret_cast<uint4*>(dst_smem) = *reinterpret_cast<const uint4*>(src_gmem);
#endif
}

M5_DEVICE void gdp_cp_commit() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
M5_DEVICE void gdp_cp_wait() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// 48x48 unit lower-triangular inversion using register-resident 16x16 diagonal blocks
// and FP16 m16n8k16 off-diagonal Schur updates (0 register spills).
M5_DEVICE void sm121_gdp_fast_tri_inv_48(
    __half (*s_L16)[56],
    __half (*s_T16)[56],
    __half (*s_M16)[56],
    int warp,
    int lane,
    int group,
    int tig
) noexcept {
    if (warp < 3 && lane < 16) {
        const int off = warp * 16;
        float m[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            m[k] = (k == lane) ? 1.0f : 0.0f;
        }
        #pragma unroll
        for (int r = 1; r < 16; ++r) {
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < r; ++j) {
                sum = fmaf(__half2float(s_L16[off + r][off + j]), m[j], sum);
            }
            if (lane < r) {
                m[r] = -sum;
            }
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const __half hv = __float2half_rn(m[r]);
            s_M16[off + r][off + lane] = hv;
            s_T16[off + lane][off + r] = hv;
        }
    } else if (warp == 3) {
        for (int i = lane; i < 256; i += 32) {
            const int r = i >> 4;
            const int col = i & 15;
            s_M16[r][16 + col] = __float2half_rn(0.0f);
            s_M16[r][32 + col] = __float2half_rn(0.0f);
            s_M16[16 + r][32 + col] = __float2half_rn(0.0f);
        }
    }
    __syncthreads();

    if (warp < 6) {
        const int blk = warp >> 1;
        const int nj = warp & 1;
        const int a_r = (blk == 0) ? 16 : 32;
        const int a_c = (blk == 1) ? 16 : 0;
        const uint32_t* ar0 = reinterpret_cast<const uint32_t*>(&s_L16[a_r + group][a_c]);
        const uint32_t* ar1 = reinterpret_cast<const uint32_t*>(&s_L16[a_r + group + 8][a_c]);
        const uint32_t* bc = reinterpret_cast<const uint32_t*>(&s_T16[a_c + nj * 8 + group][a_c]);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t af[4] = {ar0[tig], ar1[tig], ar0[4 + tig], ar1[4 + tig]};
        gdp_mma_f16_m16n8k16(acc, af, bc[tig], bc[4 + tig]);
        const int col = a_c + nj * 8 + tig * 2;
        if (blk == 2) {
            *reinterpret_cast<__half2*>(&s_M16[a_r + group][col]) = __floats2half2_rn(acc[0], acc[1]);
            *reinterpret_cast<__half2*>(&s_M16[a_r + group + 8][col]) = __floats2half2_rn(acc[2], acc[3]);
        } else {
            s_T16[col + 0][a_r + group] = __float2half_rn(acc[0]);
            s_T16[col + 1][a_r + group] = __float2half_rn(acc[1]);
            s_T16[col + 0][a_r + group + 8] = __float2half_rn(acc[2]);
            s_T16[col + 1][a_r + group + 8] = __float2half_rn(acc[3]);
        }
    }
    __syncthreads();

    if (warp < 4) {
        const int blk = warp >> 1;
        const int nj = warp & 1;
        const int r_off = blk ? 32 : 16;
        const int c_off = blk ? 16 : 0;
        const uint32_t* dr0 = reinterpret_cast<const uint32_t*>(&s_M16[r_off + group][r_off]);
        const uint32_t* dr1 = reinterpret_cast<const uint32_t*>(&s_M16[r_off + group + 8][r_off]);
        const uint32_t* tc = reinterpret_cast<const uint32_t*>(&s_T16[c_off + nj * 8 + group][r_off]);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t af[4] = {dr0[tig], dr1[tig], dr0[4 + tig], dr1[4 + tig]};
        gdp_mma_f16_m16n8k16(acc, af, tc[tig], tc[4 + tig]);
        const int col = c_off + nj * 8 + tig * 2;
        *reinterpret_cast<__half2*>(&s_M16[r_off + group][col]) = __floats2half2_rn(-acc[0], -acc[1]);
        *reinterpret_cast<__half2*>(&s_M16[r_off + group + 8][col]) = __floats2half2_rn(-acc[2], -acc[3]);
        if (blk == 0) {
            s_T16[32 + col + 0][group] = __float2half_rn(-acc[0]);
            s_T16[32 + col + 1][group] = __float2half_rn(-acc[1]);
            s_T16[32 + col + 0][group + 8] = __float2half_rn(-acc[2]);
            s_T16[32 + col + 1][group + 8] = __float2half_rn(-acc[3]);
        }
    }
    __syncthreads();

    if (warp < 2) {
        const int nj = warp;
        const int col = nj * 8 + tig * 2;
        const float2 t0 = __half22float2(*reinterpret_cast<const __half2*>(&s_M16[32 + group][col]));
        const float2 t1 = __half22float2(*reinterpret_cast<const __half2*>(&s_M16[32 + group + 8][col]));
        float acc[4] = {t0.x, t0.y, t1.x, t1.y};
        const uint32_t* lr0 = reinterpret_cast<const uint32_t*>(&s_L16[32 + group][16]);
        const uint32_t* lr1 = reinterpret_cast<const uint32_t*>(&s_L16[32 + group + 8][16]);
        const uint32_t* mc = reinterpret_cast<const uint32_t*>(&s_T16[32 + nj * 8 + group][0]);
        const uint32_t af[4] = {lr0[tig], lr1[tig], lr0[4 + tig], lr1[4 + tig]};
        gdp_mma_f16_m16n8k16(acc, af, mc[tig], mc[4 + tig]);
        s_T16[col + 0][32 + group] = __float2half_rn(acc[0]);
        s_T16[col + 1][32 + group] = __float2half_rn(acc[1]);
        s_T16[col + 0][32 + group + 8] = __float2half_rn(acc[2]);
        s_T16[col + 1][32 + group + 8] = __float2half_rn(acc[3]);
    }
    __syncthreads();

    if (warp < 2) {
        const int nj = warp;
        const int col = nj * 8 + tig * 2;
        const uint32_t* dr0 = reinterpret_cast<const uint32_t*>(&s_M16[32 + group][32]);
        const uint32_t* dr1 = reinterpret_cast<const uint32_t*>(&s_M16[32 + group + 8][32]);
        const uint32_t* sc = reinterpret_cast<const uint32_t*>(&s_T16[nj * 8 + group][32]);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t af[4] = {dr0[tig], dr1[tig], dr0[4 + tig], dr1[4 + tig]};
        gdp_mma_f16_m16n8k16(acc, af, sc[tig], sc[4 + tig]);
        *reinterpret_cast<__half2*>(&s_M16[32 + group][col]) = __floats2half2_rn(-acc[0], -acc[1]);
        *reinterpret_cast<__half2*>(&s_M16[32 + group + 8][col]) = __floats2half2_rn(-acc[2], -acc[3]);
    }
    __syncthreads();
}

struct alignas(16) Sm121GdpWyPrepSmem {
    __half s_k[kGdpWyChunkM][136];
    __half s_v[kGdpWyChunkM][72];
    __half s_M16[kGdpWyChunkM][56];
    __half s_q[kGdpWyChunkB][136];
    __half s_L16[kGdpWyChunkM][56];
    __half s_T16[kGdpWyChunkM][56];
    __half s_P[kGdpWyChunkB][56];
    float s_G[kGdpWyChunkB];
    float s_beta[kGdpWyChunkM];
};
static_assert(sizeof(Sm121GdpWyPrepSmem) <= 49152, "Sm121GdpWyPrepSmem must fit 2 CTAs/SM");

M5_DEVICE void gdp_wy_prep_finalize_from_smem(
    Sm121GdpWyPrepSmem& sm,
    __half* __restrict__ K_out,
    __half* __restrict__ V_out,
    __half* __restrict__ M16_out,
    __half* __restrict__ Q_out,
    __half* __restrict__ P_out,
    float* __restrict__ SC_out,
    size_t hc,
    int B,
    int M,
    int tid,
    int warp,
    int lane,
    int group,
    int tig
) noexcept {
    constexpr int kThreads = 256;
    constexpr int kWarps = 8;
    constexpr int kQk = 128;
    constexpr int kVd = 64;
    if (B < kGdpWyChunkB) {
        for (int i = M + warp; i < kGdpWyChunkM; i += kWarps) {
            if (lane < 16) reinterpret_cast<uint4*>(sm.s_k[i])[lane] = make_uint4(0U, 0U, 0U, 0U);
            if (lane < 8) reinterpret_cast<uint4*>(sm.s_v[i])[lane] = make_uint4(0U, 0U, 0U, 0U);
        }
        for (int i = B + warp; i < kGdpWyChunkB; i += kWarps) {
            if (lane < 16) reinterpret_cast<uint4*>(sm.s_q[i])[lane] = make_uint4(0U, 0U, 0U, 0U);
        }
    }
    __syncthreads();

    __half* Kd = K_out + hc * (kGdpWyChunkM * kQk);
    for (int i = tid; i < 768; i += kThreads) {
        const int r = i >> 4;
        const int u = i & 15;
        *reinterpret_cast<uint4*>(Kd + r * kQk + u * 8) = *reinterpret_cast<const uint4*>(&sm.s_k[r][u * 8]);
    }
    __half* Vd = V_out + hc * (kGdpWyChunkM * kVd);
    for (int i = tid; i < 384; i += kThreads) {
        const int r = i >> 3;
        const int u = i & 7;
        *reinterpret_cast<uint4*>(Vd + r * kVd + u * 8) = *reinterpret_cast<const uint4*>(&sm.s_v[r][u * 8]);
    }
    __half* Qd = Q_out + hc * (kGdpWyChunkB * kQk);
    {
        const int r = tid >> 4;
        const int u = tid & 15;
        *reinterpret_cast<uint4*>(Qd + r * kQk + u * 8) = *reinterpret_cast<const uint4*>(&sm.s_q[r][u * 8]);
    }

    const float G_end = sm.s_G[B - 1];
    float* sc_dst = SC_out + hc * kGdpWyScFloats;
    if (tid < 16) {
        sc_dst[tid] = (tid < B) ? expf(sm.s_G[tid]) : 0.0f;
        sc_dst[16 + tid] = (tid < B) ? expf(G_end - sm.s_G[tid]) : 0.0f;
        sc_dst[84 + tid] = (tid < B) ? sm.s_G[tid] : 0.0f;
    }
    if (tid < 48) {
        sc_dst[32 + tid] = (tid < M) ? (sm.s_beta[tid] * expf(sm.s_G[tid / 3])) : 0.0f;
    }
    if (tid == 0) {
        sc_dst[80] = expf(G_end);
        sc_dst[81] = 0.0f;
        sc_dst[82] = 0.0f;
        sc_dst[83] = 0.0f;
    }

    for (int tile = warp; tile < 24; tile += kWarps) {
        if (tile < 18) {
            const int mi = tile / 6;
            const int nj = tile % 6;
            const int r0 = mi * 16 + group;
            const int r1 = r0 + 8;
            const int c_col = nj * 8 + tig * 2;
            if (mi * 16 + 15 <= nj * 8) {
                *reinterpret_cast<__half2*>(&sm.s_L16[r0][c_col]) = __floats2half2_rn(0.0f, 0.0f);
                *reinterpret_cast<__half2*>(&sm.s_L16[r1][c_col]) = __floats2half2_rn(0.0f, 0.0f);
            } else {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(sm.s_k[r0]);
                const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(sm.s_k[r1]);
                const uint32_t* kc = reinterpret_cast<const uint32_t*>(sm.s_k[nj * 8 + group]);
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const uint32_t af[4] = {kr0[ks * 8 + tig], kr1[ks * 8 + tig], kr0[ks * 8 + 4 + tig], kr1[ks * 8 + 4 + tig]};
                    gdp_mma_f16_m16n8k16(acc, af, kc[ks * 8 + tig], kc[ks * 8 + 4 + tig]);
                }
                auto eL = [&](int r, int col, float val) -> float {
                    if (r > col && r < M && col < M) {
                        return sm.s_beta[r] * expf(sm.s_G[r / 3] - sm.s_G[col / 3]) * val;
                    }
                    return (r == col) ? 1.0f : 0.0f;
                };
                *reinterpret_cast<__half2*>(&sm.s_L16[r0][c_col]) = __floats2half2_rn(eL(r0, c_col, acc[0]), eL(r0, c_col + 1, acc[1]));
                *reinterpret_cast<__half2*>(&sm.s_L16[r1][c_col]) = __floats2half2_rn(eL(r1, c_col, acc[2]), eL(r1, c_col + 1, acc[3]));
            }
        } else {
            const int nj = tile - 18;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(sm.s_q[group]);
            const uint32_t* qr1 = reinterpret_cast<const uint32_t*>(sm.s_q[group + 8]);
            const uint32_t* kc = reinterpret_cast<const uint32_t*>(sm.s_k[nj * 8 + group]);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af[4] = {qr0[ks * 8 + tig], qr1[ks * 8 + tig], qr0[ks * 8 + 4 + tig], qr1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(acc, af, kc[ks * 8 + tig], kc[ks * 8 + 4 + tig]);
            }
            auto eP = [&](int b, int j, float val) -> float {
                return (b < B && j <= b * 3 + 2 && j < M) ? (val * expf(sm.s_G[b] - sm.s_G[j / 3])) : 0.0f;
            };
            const int c_col = nj * 8 + tig * 2;
            *reinterpret_cast<__half2*>(&sm.s_P[group][c_col]) = __floats2half2_rn(eP(group, c_col, acc[0]), eP(group, c_col + 1, acc[1]));
            *reinterpret_cast<__half2*>(&sm.s_P[group + 8][c_col]) = __floats2half2_rn(eP(group + 8, c_col, acc[2]), eP(group + 8, c_col + 1, acc[3]));
        }
    }
    __syncthreads();

    if (tid < 96) {
        const int br = tid / 6;
        const int bu = tid - br * 6;
        *reinterpret_cast<uint4*>(P_out + hc * (kGdpWyChunkB * kGdpWyChunkM) + br * kGdpWyChunkM + bu * 8) =
            *reinterpret_cast<const uint4*>(&sm.s_P[br][bu * 8]);
    }
    sm121_gdp_fast_tri_inv_48(sm.s_L16, sm.s_T16, sm.s_M16, warp, lane, group, tig);

    __half* Md = M16_out + hc * (kGdpWyChunkM * kGdpWyChunkM);
    for (int i = tid; i < 288; i += kThreads) {
        const int r = i / 6;
        const int u = i - r * 6;
        *reinterpret_cast<uint4*>(Md + r * kGdpWyChunkM + u * 8) = *reinterpret_cast<const uint4*>(&sm.s_M16[r][u * 8]);
    }
}

template <typename CuT>
__global__ void __launch_bounds__(256, 2) sm121_gdp_wy_prep_kernel(
    const uint16_t* __restrict__ q,          // [T, H, 128] post-conv1d+SiLU
    int64_t q_st, int64_t q_sh,
    const uint16_t* __restrict__ k,          // [T, H, 3, 128] post-conv1d+SiLU
    int64_t k_st, int64_t k_sh, int64_t k_sj,
    const uint16_t* __restrict__ v,          // [T, H, 3, 64] post-conv1d+SiLU
    int64_t v_st, int64_t v_sh, int64_t v_sj,
    const void* __restrict__ decay,          // [T, H]
    int64_t dec_st, int64_t dec_sh, bool dec_bf16,
    const void* __restrict__ beta_logits,    // [T, H, 3]
    int64_t bet_st, int64_t bet_sh, int64_t bet_sj, bool bet_bf16,
    const void* __restrict__ a_log,          // [H]
    bool a_log_bf16,
    const void* __restrict__ dt_bias,        // [H]
    bool dt_bias_bf16,
    const CuT* __restrict__ cu_seqlens,      // [S + 1]
    __half* __restrict__ K_out,
    __half* __restrict__ V_out,
    __half* __restrict__ M16_out,
    __half* __restrict__ Q_out,
    __half* __restrict__ P_out,
    float* __restrict__ SC_out,
    int32_t c0,
    int32_t nc,
    int32_t H,
    float lower_bound,
    bool has_lower_bound
) {
    constexpr int kThreads = 256;
    constexpr int kWarps = 8;
    constexpr int kVd = 64;
    constexpr float kInvSqrtDk = 0.08838834764831845f;

    const int chunk = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int seq = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;

    const int64_t bos = static_cast<int64_t>(cu_seqlens[seq]);
    const int64_t eos = static_cast<int64_t>(cu_seqlens[seq + 1]);
    const int64_t seq_len = eos - bos;
    const int64_t t_rel = static_cast<int64_t>(c0 + chunk) * kGdpWyChunkB;
    if (t_rel >= seq_len) return;

    const int64_t t0 = bos + t_rel;
    const int B = static_cast<int>(
        (seq_len - t_rel < static_cast<int64_t>(kGdpWyChunkB))
            ? (seq_len - t_rel)
            : static_cast<int64_t>(kGdpWyChunkB)
    );
    const int M = B * 3;
    const size_t hc = (static_cast<size_t>(seq * H + h)) * static_cast<size_t>(nc) + static_cast<size_t>(chunk);

    __shared__ Sm121GdpWyPrepSmem sm;

    const float a_val = load_scalar_f32(a_log, h, a_log_bf16);
    const float dt_val = load_scalar_f32(dt_bias, h, dt_bias_bf16);

    if (tid < B) {
        const int64_t gt = t0 + tid;
        const float dec_val = load_scalar_f32(decay, gt * dec_st + static_cast<int64_t>(h) * dec_sh, dec_bf16);
        sm.s_G[tid] = compute_gdp_log_gamma(dec_val, a_val, dt_val, lower_bound, has_lower_bound);
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float bl = load_scalar_f32(
                beta_logits,
                gt * bet_st + static_cast<int64_t>(h) * bet_sh + static_cast<int64_t>(r) * bet_sj,
                bet_bf16
            );
            sm.s_beta[tid * 3 + r] = 1.0f / (1.0f + expf(-bl));
        }
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int b = 0; b < B; ++b) {
            acc += sm.s_G[b];
            sm.s_G[b] = acc;
        }
    }

    const bool q_vec_ok = (((reinterpret_cast<uintptr_t>(q) & 7ULL) == 0ULL) && ((q_st & 3LL) == 0LL) && ((q_sh & 3LL) == 0LL));
    for (int b = warp; b < B; b += kWarps) {
        const uint16_t* qp = q + (t0 + b) * q_st + static_cast<int64_t>(h) * q_sh + (lane << 2);
        float q0, q1, q2, q3;
        if (q_vec_ok) {
            const uint2 raw = *reinterpret_cast<const uint2*>(qp);
            q0 = bf16_u16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFU));
            q1 = bf16_u16_to_f32(static_cast<uint16_t>(raw.x >> 16));
            q2 = bf16_u16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFU));
            q3 = bf16_u16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        } else {
            q0 = bf16_u16_to_f32(qp[0]);
            q1 = bf16_u16_to_f32(qp[1]);
            q2 = bf16_u16_to_f32(qp[2]);
            q3 = bf16_u16_to_f32(qp[3]);
        }
        const float q_sq = gdp_warp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        const float q_sc = rsqrtf(q_sq + 1e-6f) * kInvSqrtDk;
        const __half2 h0 = __floats2half2_rn(q0 * q_sc, q1 * q_sc);
        const __half2 h1 = __floats2half2_rn(q2 * q_sc, q3 * q_sc);
        *reinterpret_cast<uint2*>(&sm.s_q[b][lane << 2]) = make_uint2(gdp_half2_to_u32(h0), gdp_half2_to_u32(h1));
    }

    const bool k_vec_ok = (((reinterpret_cast<uintptr_t>(k) & 7ULL) == 0ULL) && ((k_st & 3LL) == 0LL) && ((k_sh & 3LL) == 0LL) && ((k_sj & 3LL) == 0LL));
    for (int m_idx = warp; m_idx < M; m_idx += kWarps) {
        const int b = m_idx / 3;
        const int r = m_idx - b * 3;
        const uint16_t* kp = k + (t0 + b) * k_st + static_cast<int64_t>(h) * k_sh + static_cast<int64_t>(r) * k_sj + (lane << 2);
        float k0, k1, k2, k3;
        if (k_vec_ok) {
            const uint2 raw = *reinterpret_cast<const uint2*>(kp);
            k0 = bf16_u16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFU));
            k1 = bf16_u16_to_f32(static_cast<uint16_t>(raw.x >> 16));
            k2 = bf16_u16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFU));
            k3 = bf16_u16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        } else {
            k0 = bf16_u16_to_f32(kp[0]);
            k1 = bf16_u16_to_f32(kp[1]);
            k2 = bf16_u16_to_f32(kp[2]);
            k3 = bf16_u16_to_f32(kp[3]);
        }
        const float k_sq = gdp_warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
        const float k_sc = rsqrtf(k_sq + 1e-6f);
        const __half2 h0 = __floats2half2_rn(k0 * k_sc, k1 * k_sc);
        const __half2 h1 = __floats2half2_rn(k2 * k_sc, k3 * k_sc);
        *reinterpret_cast<uint2*>(&sm.s_k[m_idx][lane << 2]) = make_uint2(gdp_half2_to_u32(h0), gdp_half2_to_u32(h1));
    }

    for (int idx = tid; idx < M * kVd; idx += kThreads) {
        const int m_idx = idx >> 6;
        const int col = idx & 63;
        const int b = m_idx / 3;
        const int r = m_idx - b * 3;
        const float vf = bf16_u16_to_f32(
            v[(t0 + b) * v_st + static_cast<int64_t>(h) * v_sh + static_cast<int64_t>(r) * v_sj + col]
        );
        sm.s_v[m_idx][col] = __float2half_rn(vf * sm.s_beta[m_idx]);
    }

    gdp_wy_prep_finalize_from_smem(
        sm, K_out, V_out, M16_out, Q_out, P_out, SC_out,
        hc, B, M, tid, warp, lane, group, tig
    );
}

// Wave 4B-3: 7-Warp Concurrent Sliding-Window CausalConv1d(K=4) + SiLU + WY Prep Kernel.
// Eliminates causal_conv1d_fn(.transpose(0,1)).transpose(0,1) (67.6 ms @ 16K) and 8.44 GiB of intermediate
// post-conv global memory traffic while preserving the exact intermediate BF16 rounding point (0-ULP, KL=0).
template <typename IdxT, typename CuT>
__global__ void __launch_bounds__(256, 2) sm121_gdp_wy_prep_conv_kernel(
    const uint16_t* __restrict__ raw_qkv,    // [T, H*704] pre-conv1d BF16 (arbitrary row stride qkv_st, col stride 1)
    int64_t qkv_st,
    const uint16_t* __restrict__ conv_w,     // [H*704, 4] BF16
    int64_t cw_s0, int64_t cw_s1,
    const uint16_t* __restrict__ conv_state, // [P, H*704, >=3] BF16 (untouched initial state read on chunk 0)
    int64_t cs_s0, int64_t cs_s1, int64_t cs_s2,
    const IdxT* __restrict__ state_indices,  // [S]
    int64_t si_stride,
    const bool* __restrict__ has_init,       // [S] or nullptr
    int64_t null_state_idx,
    const void* __restrict__ decay,          // [T, H]
    int64_t dec_st, int64_t dec_sh, bool dec_bf16,
    const void* __restrict__ beta_logits,    // [T, H, 3]
    int64_t bet_st, int64_t bet_sh, int64_t bet_sj, bool bet_bf16,
    const void* __restrict__ a_log,          // [H]
    bool a_log_bf16,
    const void* __restrict__ dt_bias,        // [H]
    bool dt_bias_bf16,
    const CuT* __restrict__ cu_seqlens,      // [S + 1]
    __half* __restrict__ K_out,
    __half* __restrict__ V_out,
    __half* __restrict__ M16_out,
    __half* __restrict__ Q_out,
    __half* __restrict__ P_out,
    float* __restrict__ SC_out,
    int32_t c0,
    int32_t nc,
    int32_t H,
    float lower_bound,
    bool has_lower_bound
) {
    constexpr float kInvSqrtDk = 0.08838834764831845f;

    const int chunk = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int seq = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;

    const int64_t bos = static_cast<int64_t>(cu_seqlens[seq]);
    const int64_t eos = static_cast<int64_t>(cu_seqlens[seq + 1]);
    const int64_t seq_len = eos - bos;
    const int64_t t_rel = static_cast<int64_t>(c0 + chunk) * kGdpWyChunkB;
    if (t_rel >= seq_len) return;

    const int64_t t0 = bos + t_rel;
    const int B = static_cast<int>(
        (seq_len - t_rel < static_cast<int64_t>(kGdpWyChunkB))
            ? (seq_len - t_rel)
            : static_cast<int64_t>(kGdpWyChunkB)
    );
    const int M = B * 3;
    const size_t hc = (static_cast<size_t>(seq * H + h)) * static_cast<size_t>(nc) + static_cast<size_t>(chunk);

    __shared__ Sm121GdpWyPrepSmem sm;

    const float a_val = load_scalar_f32(a_log, h, a_log_bf16);
    const float dt_val = load_scalar_f32(dt_bias, h, dt_bias_bf16);

    if (tid < B) {
        const int64_t gt = t0 + tid;
        const float dec_val = load_scalar_f32(decay, gt * dec_st + static_cast<int64_t>(h) * dec_sh, dec_bf16);
        sm.s_G[tid] = compute_gdp_log_gamma(dec_val, a_val, dt_val, lower_bound, has_lower_bound);
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float bl = load_scalar_f32(
                beta_logits,
                gt * bet_st + static_cast<int64_t>(h) * bet_sh + static_cast<int64_t>(r) * bet_sj,
                bet_bf16
            );
            sm.s_beta[tid * 3 + r] = 1.0f / (1.0f + expf(-bl));
        }
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int b = 0; b < B; ++b) {
            acc += sm.s_G[b];
            sm.s_G[b] = acc;
        }
    }

    // Scoped 7-warp concurrent sliding-window CausalConv1d(K=4) + SiLU + L2-norm / beta-scale prologue:
    //   Warp 0:    q       (128 cols = 32 lanes x 4 cols)
    //   Warps 1-3: k[0..2] (128 cols = 32 lanes x 4 cols each)
    //   Warps 4-6: v[0..2] ( 64 cols = 32 lanes x 2 cols each)
    {
        const int64_t slot = static_cast<int64_t>(state_indices[static_cast<int64_t>(seq) * si_stride]);
        const bool use_init = (has_init != nullptr) && has_init[seq] && (slot >= 0) && (slot != null_state_idx);
        const bool vec8_ok = (((reinterpret_cast<uintptr_t>(raw_qkv) & 7ULL) == 0ULL) && ((qkv_st & 3LL) == 0LL));
        const bool vec4_ok = (((reinterpret_cast<uintptr_t>(raw_qkv) & 3ULL) == 0ULL) && ((qkv_st & 1LL) == 0LL));

        if (warp < 4) {
            const int64_t ch_base = (warp == 0)
                ? (static_cast<int64_t>(h) * 128LL)
                : (static_cast<int64_t>(H) * 128LL + static_cast<int64_t>(h * 3 + (warp - 1)) * 128LL);
            const int64_t c0_ch = ch_base + static_cast<int64_t>(lane << 2);

            float w0[4], w1[4], w2[4], w3[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint16_t* wp = conv_w + (c0_ch + i) * cw_s0;
                w0[i] = bf16_u16_to_f32(wp[0 * cw_s1]);
                w1[i] = bf16_u16_to_f32(wp[1 * cw_s1]);
                w2[i] = bf16_u16_to_f32(wp[2 * cw_s1]);
                w3[i] = bf16_u16_to_f32(wp[3 * cw_s1]);
            }

            auto load_hist4 = [&](int64_t rel, float (&dst)[4]) {
                if (rel >= 0) {
                    const uint16_t* rp = raw_qkv + (bos + rel) * qkv_st + c0_ch;
                    if (vec8_ok) {
                        const uint2 u = *reinterpret_cast<const uint2*>(rp);
                        dst[0] = bf16_u16_to_f32(static_cast<uint16_t>(u.x & 0xFFFFU));
                        dst[1] = bf16_u16_to_f32(static_cast<uint16_t>(u.x >> 16));
                        dst[2] = bf16_u16_to_f32(static_cast<uint16_t>(u.y & 0xFFFFU));
                        dst[3] = bf16_u16_to_f32(static_cast<uint16_t>(u.y >> 16));
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) dst[i] = bf16_u16_to_f32(rp[i]);
                    }
                } else if (use_init) {
                    const int64_t h_idx = 3 + rel;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dst[i] = bf16_u16_to_f32(conv_state[slot * cs_s0 + (c0_ch + i) * cs_s1 + h_idx * cs_s2]);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) dst[i] = 0.0f;
                }
            };

            float s0[4], s1[4], s2[4];
            load_hist4(t_rel - 3, s0);
            load_hist4(t_rel - 2, s1);
            load_hist4(t_rel - 1, s2);

            for (int b = 0; b < B; ++b) {
                float xv[4];
                const uint16_t* rp = raw_qkv + (t0 + b) * qkv_st + c0_ch;
                if (vec8_ok) {
                    const uint2 u = *reinterpret_cast<const uint2*>(rp);
                    xv[0] = bf16_u16_to_f32(static_cast<uint16_t>(u.x & 0xFFFFU));
                    xv[1] = bf16_u16_to_f32(static_cast<uint16_t>(u.x >> 16));
                    xv[2] = bf16_u16_to_f32(static_cast<uint16_t>(u.y & 0xFFFFU));
                    xv[3] = bf16_u16_to_f32(static_cast<uint16_t>(u.y >> 16));
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) xv[i] = bf16_u16_to_f32(rp[i]);
                }

                float y[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float acc = 0.0f;
                    acc += s0[i] * w0[i];
                    acc += s1[i] * w1[i];
                    acc += s2[i] * w2[i];
                    acc += xv[i] * w3[i];
                    const float silu = acc / (1.0f + expf(-acc));
                    y[i] = bf16_u16_to_f32(f32_to_bf16_u16(silu));
                    s0[i] = s1[i];
                    s1[i] = s2[i];
                    s2[i] = xv[i];
                }

                const float sq = gdp_warp_reduce_sum(y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3]);
                if (warp == 0) {
                    const float sc = rsqrtf(sq + 1e-6f) * kInvSqrtDk;
                    const __half2 h0 = __floats2half2_rn(y[0] * sc, y[1] * sc);
                    const __half2 h1 = __floats2half2_rn(y[2] * sc, y[3] * sc);
                    *reinterpret_cast<uint2*>(&sm.s_q[b][lane << 2]) = make_uint2(gdp_half2_to_u32(h0), gdp_half2_to_u32(h1));
                } else {
                    const float sc = rsqrtf(sq + 1e-6f);
                    const __half2 h0 = __floats2half2_rn(y[0] * sc, y[1] * sc);
                    const __half2 h1 = __floats2half2_rn(y[2] * sc, y[3] * sc);
                    *reinterpret_cast<uint2*>(&sm.s_k[b * 3 + (warp - 1)][lane << 2]) =
                        make_uint2(gdp_half2_to_u32(h0), gdp_half2_to_u32(h1));
                }
            }
        } else if (warp < 7) {
            const int vr = warp - 4;
            const int64_t ch_base = static_cast<int64_t>(H) * 512LL + static_cast<int64_t>(h * 3 + vr) * 64LL;
            const int64_t c0_ch = ch_base + static_cast<int64_t>(lane << 1);

            float vw0[2], vw1[2], vw2[2], vw3[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint16_t* wp = conv_w + (c0_ch + i) * cw_s0;
                vw0[i] = bf16_u16_to_f32(wp[0 * cw_s1]);
                vw1[i] = bf16_u16_to_f32(wp[1 * cw_s1]);
                vw2[i] = bf16_u16_to_f32(wp[2 * cw_s1]);
                vw3[i] = bf16_u16_to_f32(wp[3 * cw_s1]);
            }

            auto load_hist2 = [&](int64_t rel, float (&dst)[2]) {
                if (rel >= 0) {
                    const uint16_t* rp = raw_qkv + (bos + rel) * qkv_st + c0_ch;
                    if (vec4_ok) {
                        const uint32_t u = *reinterpret_cast<const uint32_t*>(rp);
                        dst[0] = bf16_u16_to_f32(static_cast<uint16_t>(u & 0xFFFFU));
                        dst[1] = bf16_u16_to_f32(static_cast<uint16_t>(u >> 16));
                    } else {
                        dst[0] = bf16_u16_to_f32(rp[0]);
                        dst[1] = bf16_u16_to_f32(rp[1]);
                    }
                } else if (use_init) {
                    const int64_t h_idx = 3 + rel;
                    dst[0] = bf16_u16_to_f32(conv_state[slot * cs_s0 + (c0_ch + 0) * cs_s1 + h_idx * cs_s2]);
                    dst[1] = bf16_u16_to_f32(conv_state[slot * cs_s0 + (c0_ch + 1) * cs_s1 + h_idx * cs_s2]);
                } else {
                    dst[0] = 0.0f;
                    dst[1] = 0.0f;
                }
            };

            float vs0[2], vs1[2], vs2[2];
            load_hist2(t_rel - 3, vs0);
            load_hist2(t_rel - 2, vs1);
            load_hist2(t_rel - 1, vs2);

            for (int b = 0; b < B; ++b) {
                float xv[2];
                const uint16_t* rp = raw_qkv + (t0 + b) * qkv_st + c0_ch;
                if (vec4_ok) {
                    const uint32_t u = *reinterpret_cast<const uint32_t*>(rp);
                    xv[0] = bf16_u16_to_f32(static_cast<uint16_t>(u & 0xFFFFU));
                    xv[1] = bf16_u16_to_f32(static_cast<uint16_t>(u >> 16));
                } else {
                    xv[0] = bf16_u16_to_f32(rp[0]);
                    xv[1] = bf16_u16_to_f32(rp[1]);
                }

                float vy[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float acc = 0.0f;
                    acc += vs0[i] * vw0[i];
                    acc += vs1[i] * vw1[i];
                    acc += vs2[i] * vw2[i];
                    acc += xv[i] * vw3[i];
                    const float silu = acc / (1.0f + expf(-acc));
                    vy[i] = bf16_u16_to_f32(f32_to_bf16_u16(silu));
                    vs0[i] = vs1[i];
                    vs1[i] = vs2[i];
                    vs2[i] = xv[i];
                }
                const int m_idx = b * 3 + vr;
                const float beta_v = sm.s_beta[m_idx];
                *reinterpret_cast<__half2*>(&sm.s_v[m_idx][lane << 1]) =
                    __floats2half2_rn(vy[0] * beta_v, vy[1] * beta_v);
            }
        }
    }

    gdp_wy_prep_finalize_from_smem(
        sm, K_out, V_out, M16_out, Q_out, P_out, SC_out,
        hc, B, M, tid, warp, lane, group, tig
    );
}

template <typename CuT, typename CkptIdxT>
__global__ void sm121_gdp_store_conv_checkpoints_kernel(
    const uint16_t* __restrict__ raw_qkv,
    int64_t qkv_st,
    uint16_t* __restrict__ conv_state,
    int64_t cs_s0, int64_t cs_s1, int64_t cs_s2,
    const CuT* __restrict__ cu_seqlens,
    int32_t num_seqs,
    const int32_t* __restrict__ ckpt_offsets,
    const CkptIdxT* __restrict__ ckpt_slots,
    int64_t ck_ss,
    const int32_t* __restrict__ ckpt_query_indices,
    const int32_t* __restrict__ ckpt_indptr,
    int64_t null_state_idx,
    int32_t width
) {
    const int64_t ckpt_idx = static_cast<int64_t>(blockIdx.x);
    const int32_t ch = static_cast<int32_t>(blockIdx.y * blockDim.x + threadIdx.x);
    if (ch >= width) return;

    const int64_t slot = static_cast<int64_t>(ckpt_slots[ckpt_idx * ck_ss]);
    const int64_t off = static_cast<int64_t>(ckpt_offsets[ckpt_idx]);
    if (slot < 0 || slot == null_state_idx || off < 3) return;

    int64_t q_idx = ckpt_idx;
    if (ckpt_query_indices != nullptr) {
        q_idx = static_cast<int64_t>(ckpt_query_indices[ckpt_idx]);
    } else if (ckpt_indptr != nullptr) {
        int32_t lo = 0;
        int32_t hi = num_seqs;
        while (lo < hi) {
            const int32_t mid = (lo + hi + 1) >> 1;
            if (static_cast<int64_t>(ckpt_indptr[mid]) <= ckpt_idx) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        q_idx = static_cast<int64_t>(lo);
    }
    if (q_idx < 0 || q_idx >= static_cast<int64_t>(num_seqs)) return;

    const int64_t ckpt_end = static_cast<int64_t>(cu_seqlens[q_idx]) + off;
    uint16_t* dst = conv_state + slot * cs_s0 + static_cast<int64_t>(ch) * cs_s1;
    dst[0 * cs_s2] = raw_qkv[(ckpt_end - 3) * qkv_st + ch];
    dst[1 * cs_s2] = raw_qkv[(ckpt_end - 2) * qkv_st + ch];
    dst[2 * cs_s2] = raw_qkv[(ckpt_end - 1) * qkv_st + ch];
}

template <typename IdxT, typename CuT>
__global__ void sm121_gdp_update_final_conv_state_kernel(
    const uint16_t* __restrict__ raw_qkv,
    int64_t qkv_st,
    uint16_t* __restrict__ conv_state,
    int64_t cs_s0, int64_t cs_s1, int64_t cs_s2,
    const IdxT* __restrict__ state_indices,
    int64_t si_stride,
    const bool* __restrict__ has_init,
    const CuT* __restrict__ cu_seqlens,
    int64_t null_state_idx,
    int32_t width
) {
    const int64_t seq = static_cast<int64_t>(blockIdx.x);
    const int32_t ch = static_cast<int32_t>(blockIdx.y * blockDim.x + threadIdx.x);
    if (ch >= width) return;

    const int64_t slot = static_cast<int64_t>(state_indices[seq * si_stride]);
    if (slot < 0 || slot == null_state_idx) return;

    const int64_t bos = static_cast<int64_t>(cu_seqlens[seq]);
    const int64_t eos = static_cast<int64_t>(cu_seqlens[seq + 1]);
    const int64_t seq_len = eos - bos;
    if (seq_len <= 0) return;

    uint16_t* dst = conv_state + slot * cs_s0 + static_cast<int64_t>(ch) * cs_s1;
    if (seq_len >= 3) {
        dst[0 * cs_s2] = raw_qkv[(eos - 3) * qkv_st + ch];
        dst[1 * cs_s2] = raw_qkv[(eos - 2) * qkv_st + ch];
        dst[2 * cs_s2] = raw_qkv[(eos - 1) * qkv_st + ch];
    } else {
        const bool use_init = (has_init != nullptr) && has_init[seq];
        const uint16_t old1 = use_init ? dst[1 * cs_s2] : static_cast<uint16_t>(0U);
        const uint16_t old2 = use_init ? dst[2 * cs_s2] : static_cast<uint16_t>(0U);
        if (seq_len == 2) {
            dst[0 * cs_s2] = old2;
            dst[1 * cs_s2] = raw_qkv[(eos - 2) * qkv_st + ch];
            dst[2 * cs_s2] = raw_qkv[(eos - 1) * qkv_st + ch];
        } else {
            dst[0 * cs_s2] = old1;
            dst[1 * cs_s2] = old2;
            dst[2 * cs_s2] = raw_qkv[(eos - 1) * qkv_st + ch];
        }
    }
}

struct alignas(16) Sm121GdpWyScanV16Buf {
    __half s_k[kGdpWyChunkM][136];
    __half s_M16[kGdpWyChunkM][56];
    __half s_q[kGdpWyChunkB][136];
    __half s_P[kGdpWyChunkB][56];
    __half s_v[kGdpWyChunkM][16];
    float s_sc[kGdpWyScFloats];
};
static_assert((sizeof(Sm121GdpWyScanV16Buf) % 16) == 0, "Sm121GdpWyScanV16Buf must stay 16B aligned");

struct alignas(16) Sm121GdpWyScanV16Smem {
    Sm121GdpWyScanV16Buf buf[2];
    __half s_T[16][56];
    float s_O[kGdpWyChunkB][17];
    union {
        __half s_S[16][136];
        __half s_VnewT[16][56];
    } u;
};
static_assert(sizeof(Sm121GdpWyScanV16Smem) <= 65536, "Sm121GdpWyScanV16Smem must fit dynamic SMEM");

template <typename IdxT, typename CuT, typename CkptIdxT>
__global__ void __launch_bounds__(256, 1) sm121_gdp_wy_scan_v16_kernel(
    const __half* __restrict__ K_in,
    const __half* __restrict__ V_in,
    const __half* __restrict__ M16_in,
    const __half* __restrict__ Q_in,
    const __half* __restrict__ P_in,
    const float* __restrict__ SC_in,
    float* __restrict__ ssm_state,           // [P, H, 64, 128]
    int64_t st_sp, int64_t st_sh, int64_t st_sv,
    float* __restrict__ tmp_ssm,             // [kGdpWyMaxSeqs, kGdpWyMaxHeads, 64, 128]
    const IdxT* __restrict__ state_indices,  // [S]
    int64_t si_s,
    const bool* __restrict__ has_init_state, // [S] (nullable)
    const CuT* __restrict__ cu_seqlens,      // [S + 1]
    uint16_t* __restrict__ out,              // [T, H, 64]
    int64_t out_st, int64_t out_sh,
    const int32_t* __restrict__ ckpt_offsets,
    const CkptIdxT* __restrict__ ckpt_slots,
    int64_t ckpt_ss,
    const int32_t* __restrict__ ckpt_indptr,
    int64_t num_ckpts,
    int32_t c0,
    int32_t nc,
    int32_t H
) {
    constexpr int kQk = 128;
    constexpr int kVd = 64;

    extern __shared__ uint8_t smem_raw[];
    Sm121GdpWyScanV16Smem& sm = *reinterpret_cast<Sm121GdpWyScanV16Smem*>(smem_raw);

    const int v_blk = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int seq = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int v0 = v_blk * 16;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int k_w0 = warp * 16;

    const int64_t bos = static_cast<int64_t>(cu_seqlens[seq]);
    const int64_t eos = static_cast<int64_t>(cu_seqlens[seq + 1]);
    const int64_t seq_len = eos - bos;
    const int64_t t_rel_base = static_cast<int64_t>(c0) * kGdpWyChunkB;
    if (t_rel_base >= seq_len) return;

    const int64_t rem_chunks = (seq_len - t_rel_base + kGdpWyChunkB - 1) / kGdpWyChunkB;
    const int seq_nc = static_cast<int>((rem_chunks < static_cast<int64_t>(nc)) ? rem_chunks : static_cast<int64_t>(nc));

    const int64_t state_slot = static_cast<int64_t>(state_indices[seq * si_s]);
    float* s_head_ptr = (state_slot >= 0)
        ? (ssm_state + state_slot * st_sp + static_cast<int64_t>(head) * st_sh)
        : (tmp_ssm + (static_cast<int64_t>(seq) * kGdpWyMaxHeads + head) * (kVd * kQk));
    const int64_t s_row_stride = (state_slot >= 0) ? st_sv : static_cast<int64_t>(kQk);
    const bool load_state = (c0 > 0) || ((state_slot >= 0) && (has_init_state == nullptr || has_init_state[seq]));

    float S_reg[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    if (load_state) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int kc = k_w0 + nt * 8 + tig * 2;
            const int vr = v0 + group;
            S_reg[nt][0] = s_head_ptr[static_cast<int64_t>(vr) * s_row_stride + kc + 0];
            S_reg[nt][1] = s_head_ptr[static_cast<int64_t>(vr) * s_row_stride + kc + 1];
            S_reg[nt][2] = s_head_ptr[static_cast<int64_t>(vr + 8) * s_row_stride + kc + 0];
            S_reg[nt][3] = s_head_ptr[static_cast<int64_t>(vr + 8) * s_row_stride + kc + 1];
        }
    }

    int64_t ckpt_cur = 0;
    int64_t ckpt_end = 0;
    if (ckpt_offsets != nullptr && ckpt_slots != nullptr) {
        if (ckpt_indptr != nullptr) {
            ckpt_cur = static_cast<int64_t>(ckpt_indptr[seq]);
            ckpt_end = static_cast<int64_t>(ckpt_indptr[seq + 1]);
        } else if (static_cast<int64_t>(seq) < num_ckpts) {
            ckpt_cur = static_cast<int64_t>(seq);
            ckpt_end = ckpt_cur + 1;
        }
    }
    while (ckpt_cur < ckpt_end && static_cast<int64_t>(ckpt_offsets[ckpt_cur]) <= t_rel_base) {
        ++ckpt_cur;
    }

    const size_t hc_base = (static_cast<size_t>(seq * H + head)) * static_cast<size_t>(nc);
    auto issue_chunk = [&](int c, int slot) {
        Sm121GdpWyScanV16Buf& bf = sm.buf[slot];
        const size_t hc = hc_base + static_cast<size_t>(c);
        const __half* Kp = K_in + hc * (kGdpWyChunkM * kQk);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int idx = tid + k * 256;
            gdp_cp_async_ca_16(&bf.s_k[idx >> 4][(idx & 15) * 8], Kp + idx * 8);
        }
        gdp_cp_async_ca_16(&bf.s_q[tid >> 4][(tid & 15) * 8], Q_in + hc * (kGdpWyChunkB * kQk) + tid * 8);
        if (tid < 96) {
            const int r = tid / 6;
            const int u = tid - r * 6;
            gdp_cp_async_ca_16(&bf.s_P[r][u * 8], P_in + hc * (kGdpWyChunkB * kGdpWyChunkM) + tid * 8);
            const int vr = tid >> 1;
            const int vu = tid & 1;
            gdp_cp_async_ca_16(&bf.s_v[vr][vu * 8], V_in + hc * (kGdpWyChunkM * kVd) + vr * kVd + v0 + vu * 8);
        }
        const __half* Mp = M16_in + hc * (kGdpWyChunkM * kGdpWyChunkM);
        gdp_cp_async_ca_16(&bf.s_M16[tid / 6][(tid % 6) * 8], Mp + tid * 8);
        if (tid < 32) {
            const int idx = 256 + tid;
            gdp_cp_async_ca_16(&bf.s_M16[idx / 6][(idx % 6) * 8], Mp + idx * 8);
        }
        if (tid < 25) {
            gdp_cp_async_ca_16(&bf.s_sc[tid * 4], SC_in + hc * kGdpWyScFloats + tid * 4);
        }
        gdp_cp_commit();
    };

    issue_chunk(0, 0);
    const bool out_pair_aligned =
        (((reinterpret_cast<uintptr_t>(out) & 3ULL) == 0ULL) && ((out_st & 1LL) == 0LL) && ((out_sh & 1LL) == 0LL));

    for (int c = 0; c < seq_nc; ++c) {
        const int cur = c & 1;
        const int64_t rel_start = t_rel_base + static_cast<int64_t>(c) * kGdpWyChunkB;
        const int B = static_cast<int>(
            (seq_len - rel_start < static_cast<int64_t>(kGdpWyChunkB))
                ? (seq_len - rel_start)
                : static_cast<int64_t>(kGdpWyChunkB)
        );
        const int64_t rel_end = rel_start + B;
        const int64_t t0 = bos + rel_start;

        if (c + 1 < seq_nc) {
            issue_chunk(c + 1, cur ^ 1);
        }
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int kc = k_w0 + nt * 8 + tig * 2;
            *reinterpret_cast<__half2*>(&sm.u.s_S[group][kc]) = __floats2half2_rn(S_reg[nt][0], S_reg[nt][1]);
            *reinterpret_cast<__half2*>(&sm.u.s_S[group + 8][kc]) = __floats2half2_rn(S_reg[nt][2], S_reg[nt][3]);
        }
        if (c + 1 < seq_nc) {
            gdp_cp_wait<1>();
        } else {
            gdp_cp_wait<0>();
        }
        __syncthreads();

        const Sm121GdpWyScanV16Buf& bf = sm.buf[cur];

        if (warp < 3) {
            const int mi = warp;
            const int r0 = mi * 16 + group;
            const int r1 = r0 + 8;
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(bf.s_k[r0]);
            const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(bf.s_k[r1]);
            const uint32_t* sc0 = reinterpret_cast<const uint32_t*>(sm.u.s_S[group]);
            const uint32_t* sc1 = reinterpret_cast<const uint32_t*>(sm.u.s_S[8 + group]);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af[4] = {kr0[ks * 8 + tig], kr1[ks * 8 + tig], kr0[ks * 8 + 4 + tig], kr1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(acc0, af, sc0[ks * 8 + tig], sc0[ks * 8 + 4 + tig]);
                gdp_mma_f16_m16n8k16(acc1, af, sc1[ks * 8 + tig], sc1[ks * 8 + 4 + tig]);
            }
            const float sc_w0 = bf.s_sc[32 + r0];
            const float sc_w1 = bf.s_sc[32 + r1];
            auto store_t = [&](int vc0, const float (&a)[4]) {
                const float2 v0f = __half22float2(*reinterpret_cast<const __half2*>(&bf.s_v[r0][vc0]));
                const float2 v1f = __half22float2(*reinterpret_cast<const __half2*>(&bf.s_v[r1][vc0]));
                sm.s_T[vc0 + 0][r0] = __float2half_rn(v0f.x - sc_w0 * a[0]);
                sm.s_T[vc0 + 1][r0] = __float2half_rn(v0f.y - sc_w0 * a[1]);
                sm.s_T[vc0 + 0][r1] = __float2half_rn(v1f.x - sc_w1 * a[2]);
                sm.s_T[vc0 + 1][r1] = __float2half_rn(v1f.y - sc_w1 * a[3]);
            };
            store_t(tig * 2, acc0);
            store_t(8 + tig * 2, acc1);
        } else if (warp == 3) {
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(bf.s_q[group]);
            const uint32_t* qr1 = reinterpret_cast<const uint32_t*>(bf.s_q[group + 8]);
            const uint32_t* sc0 = reinterpret_cast<const uint32_t*>(sm.u.s_S[group]);
            const uint32_t* sc1 = reinterpret_cast<const uint32_t*>(sm.u.s_S[8 + group]);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af[4] = {qr0[ks * 8 + tig], qr1[ks * 8 + tig], qr0[ks * 8 + 4 + tig], qr1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(acc0, af, sc0[ks * 8 + tig], sc0[ks * 8 + 4 + tig]);
                gdp_mma_f16_m16n8k16(acc1, af, sc1[ks * 8 + tig], sc1[ks * 8 + 4 + tig]);
            }
            const float g0 = bf.s_sc[group];
            const float g1 = bf.s_sc[group + 8];
            const int vc0 = tig * 2;
            const int vc1 = vc0 + 8;
            sm.s_O[group][vc0 + 0] = g0 * acc0[0];
            sm.s_O[group][vc0 + 1] = g0 * acc0[1];
            sm.s_O[group + 8][vc0 + 0] = g1 * acc0[2];
            sm.s_O[group + 8][vc0 + 1] = g1 * acc0[3];
            sm.s_O[group][vc1 + 0] = g0 * acc1[0];
            sm.s_O[group][vc1 + 1] = g0 * acc1[1];
            sm.s_O[group + 8][vc1 + 0] = g1 * acc1[2];
            sm.s_O[group + 8][vc1 + 1] = g1 * acc1[3];
        }
        __syncthreads();

        if (warp < 3) {
            const int mi = warp;
            const int r0 = mi * 16 + group;
            const int r1 = r0 + 8;
            const uint32_t* mr0 = reinterpret_cast<const uint32_t*>(bf.s_M16[r0]);
            const uint32_t* mr1 = reinterpret_cast<const uint32_t*>(bf.s_M16[r1]);
            const uint32_t* tc0 = reinterpret_cast<const uint32_t*>(sm.s_T[group]);
            const uint32_t* tc1 = reinterpret_cast<const uint32_t*>(sm.s_T[8 + group]);
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                const uint32_t af[4] = {mr0[ks * 8 + tig], mr1[ks * 8 + tig], mr0[ks * 8 + 4 + tig], mr1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(acc0, af, tc0[ks * 8 + tig], tc0[ks * 8 + 4 + tig]);
                gdp_mma_f16_m16n8k16(acc1, af, tc1[ks * 8 + tig], tc1[ks * 8 + 4 + tig]);
            }
            const int vc0 = tig * 2;
            const int vc1 = vc0 + 8;
            sm.u.s_VnewT[vc0 + 0][r0] = __float2half_rn(acc0[0]);
            sm.u.s_VnewT[vc0 + 1][r0] = __float2half_rn(acc0[1]);
            sm.u.s_VnewT[vc0 + 0][r1] = __float2half_rn(acc0[2]);
            sm.u.s_VnewT[vc0 + 1][r1] = __float2half_rn(acc0[3]);
            sm.u.s_VnewT[vc1 + 0][r0] = __float2half_rn(acc1[0]);
            sm.u.s_VnewT[vc1 + 1][r0] = __float2half_rn(acc1[1]);
            sm.u.s_VnewT[vc1 + 0][r1] = __float2half_rn(acc1[2]);
            sm.u.s_VnewT[vc1 + 1][r1] = __float2half_rn(acc1[3]);
        }
        __syncthreads();

        if (warp < 2) {
            const int nj = warp;
            const int vc0 = nj * 8 + tig * 2;
            float acc[4] = {sm.s_O[group][vc0], sm.s_O[group][vc0 + 1], sm.s_O[group + 8][vc0], sm.s_O[group + 8][vc0 + 1]};
            const uint32_t* pr0 = reinterpret_cast<const uint32_t*>(bf.s_P[group]);
            const uint32_t* pr1 = reinterpret_cast<const uint32_t*>(bf.s_P[group + 8]);
            const uint32_t* vnt = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[nj * 8 + group]);
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                const uint32_t af[4] = {pr0[ks * 8 + tig], pr1[ks * 8 + tig], pr0[ks * 8 + 4 + tig], pr1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(acc, af, vnt[ks * 8 + tig], vnt[ks * 8 + 4 + tig]);
            }
            if (group < B) {
                uint16_t* dst = out + (t0 + group) * out_st + static_cast<int64_t>(head) * out_sh + v0 + vc0;
                const uint16_t u0 = f32_to_bf16_u16(acc[0]);
                const uint16_t u1 = f32_to_bf16_u16(acc[1]);
                if (out_pair_aligned) {
                    *reinterpret_cast<uint32_t*>(dst) = static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
                } else {
                    dst[0] = u0;
                    dst[1] = u1;
                }
            }
            if (group + 8 < B) {
                uint16_t* dst = out + (t0 + group + 8) * out_st + static_cast<int64_t>(head) * out_sh + v0 + vc0;
                const uint16_t u2 = f32_to_bf16_u16(acc[2]);
                const uint16_t u3 = f32_to_bf16_u16(acc[3]);
                if (out_pair_aligned) {
                    *reinterpret_cast<uint32_t*>(dst) = static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16);
                } else {
                    dst[0] = u2;
                    dst[1] = u3;
                }
            }
        }

        // Handle rare non-16-aligned mid-chunk checkpoint offsets before S_reg advances to chunk end.
        while (ckpt_cur < ckpt_end && static_cast<int64_t>(ckpt_offsets[ckpt_cur]) < rel_end) {
            const int64_t off = static_cast<int64_t>(ckpt_offsets[ckpt_cur]);
            if (off > rel_start) {
                const int64_t c_slot = static_cast<int64_t>(ckpt_slots[ckpt_cur * ckpt_ss]);
                if (c_slot >= 0) {
                    const int b_ck = static_cast<int>((off - rel_start) - 1);
                    const int m_lim = 3 * b_ck + 3;
                    const float g_ck = bf.s_sc[b_ck];
                    const float G_ck = bf.s_sc[84 + b_ck];
                    float C_reg[2][4];
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        C_reg[nt][0] = g_ck * S_reg[nt][0];
                        C_reg[nt][1] = g_ck * S_reg[nt][1];
                        C_reg[nt][2] = g_ck * S_reg[nt][2];
                        C_reg[nt][3] = g_ck * S_reg[nt][3];
                    }
                    #pragma unroll 1
                    for (int m = 0; m < m_lim; ++m) {
                        const float w_m = expf(G_ck - bf.s_sc[84 + (m / 3)]);
                        const float u0 = __half2float(sm.u.s_VnewT[group][m]) * w_m;
                        const float u1 = __half2float(sm.u.s_VnewT[group + 8][m]) * w_m;
                        #pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const int kc = k_w0 + nt * 8 + tig * 2;
                            const float k0 = __half2float(bf.s_k[m][kc + 0]);
                            const float k1 = __half2float(bf.s_k[m][kc + 1]);
                            C_reg[nt][0] = fmaf(u0, k0, C_reg[nt][0]);
                            C_reg[nt][1] = fmaf(u0, k1, C_reg[nt][1]);
                            C_reg[nt][2] = fmaf(u1, k0, C_reg[nt][2]);
                            C_reg[nt][3] = fmaf(u1, k1, C_reg[nt][3]);
                        }
                    }
                    float* c_dst = ssm_state + c_slot * st_sp + static_cast<int64_t>(head) * st_sh;
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int kc = k_w0 + nt * 8 + tig * 2;
                        const int vr = v0 + group;
                        c_dst[static_cast<int64_t>(vr) * st_sv + kc + 0] = C_reg[nt][0];
                        c_dst[static_cast<int64_t>(vr) * st_sv + kc + 1] = C_reg[nt][1];
                        c_dst[static_cast<int64_t>(vr + 8) * st_sv + kc + 0] = C_reg[nt][2];
                        c_dst[static_cast<int64_t>(vr + 8) * st_sv + kc + 1] = C_reg[nt][3];
                    }
                }
            }
            ++ckpt_cur;
        }

        const float cdec = bf.s_sc[80];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            S_reg[nt][0] *= cdec;
            S_reg[nt][1] *= cdec;
            S_reg[nt][2] *= cdec;
            S_reg[nt][3] *= cdec;
        }
        #pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            const int i0 = ks * 16 + tig * 2;
            const int i1 = i0 + 8;
            const __half2 se0 = __floats2half2_rn(bf.s_sc[16 + (i0 / 3)], bf.s_sc[16 + ((i0 + 1) / 3)]);
            const __half2 se1 = __floats2half2_rn(bf.s_sc[16 + (i1 / 3)], bf.s_sc[16 + ((i1 + 1) / 3)]);
            const uint32_t* vr00 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[group]);
            const uint32_t* vr01 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[group + 8]);
            const uint32_t af0[4] = {vr00[ks * 8 + tig], vr01[ks * 8 + tig], vr00[ks * 8 + 4 + tig], vr01[ks * 8 + 4 + tig]};
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int kcol = k_w0 + nt * 8 + group;
                const __half2 bk0 = __hmul2(__halves2half2(bf.s_k[i0][kcol], bf.s_k[i0 + 1][kcol]), se0);
                const __half2 bk1 = __hmul2(__halves2half2(bf.s_k[i1][kcol], bf.s_k[i1 + 1][kcol]), se1);
                const uint32_t b0 = gdp_half2_to_u32(bk0);
                const uint32_t b1 = gdp_half2_to_u32(bk1);
                gdp_mma_f16_m16n8k16(S_reg[nt], af0, b0, b1);
            }
        }

        // Standard 16-token boundary (and sequence-end) prefix-cache snapshots.
        while (ckpt_cur < ckpt_end && static_cast<int64_t>(ckpt_offsets[ckpt_cur]) == rel_end) {
            const int64_t c_slot = static_cast<int64_t>(ckpt_slots[ckpt_cur * ckpt_ss]);
            if (c_slot >= 0) {
                float* c_dst = ssm_state + c_slot * st_sp + static_cast<int64_t>(head) * st_sh;
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int kc = k_w0 + nt * 8 + tig * 2;
                    const int vr = v0 + group;
                    c_dst[static_cast<int64_t>(vr) * st_sv + kc + 0] = S_reg[nt][0];
                    c_dst[static_cast<int64_t>(vr) * st_sv + kc + 1] = S_reg[nt][1];
                    c_dst[static_cast<int64_t>(vr + 8) * st_sv + kc + 0] = S_reg[nt][2];
                    c_dst[static_cast<int64_t>(vr + 8) * st_sv + kc + 1] = S_reg[nt][3];
                }
            }
            ++ckpt_cur;
        }
        __syncthreads();
    }

    if (state_slot >= 0 || (t_rel_base + static_cast<int64_t>(seq_nc) * kGdpWyChunkB < seq_len)) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int kc = k_w0 + nt * 8 + tig * 2;
            const int vr = v0 + group;
            s_head_ptr[static_cast<int64_t>(vr) * s_row_stride + kc + 0] = S_reg[nt][0];
            s_head_ptr[static_cast<int64_t>(vr) * s_row_stride + kc + 1] = S_reg[nt][1];
            s_head_ptr[static_cast<int64_t>(vr + 8) * s_row_stride + kc + 0] = S_reg[nt][2];
            s_head_ptr[static_cast<int64_t>(vr + 8) * s_row_stride + kc + 1] = S_reg[nt][3];
        }
    }
}


// ============================================================================
// Wave 6C-2: Ozaki-2 Scaled Dual-FP16 (hi + 2^-11 lo, 22-Bit Effective Mantissa)
//            Tensor Core GDP WY + Exact FP32 48x48 Forward-Substitution Inversion
//            (0 B extra VRAM; eliminates single-FP16 WY truncation drift)
// ============================================================================

constexpr float kGdpOzakiScale = 2048.0f;
constexpr float kGdpOzakiInvScale = 1.0f / 2048.0f;

M5_DEVICE void gdp_split_f32_to_fp16_hi_lo(float x, __half& hi, __half& lo) noexcept {
    const float xc = fminf(fmaxf(x, -65504.0f), 65504.0f);
    hi = __float2half_rn(xc);
    lo = __float2half_rn((xc - __half2float(hi)) * kGdpOzakiScale);
}

M5_DEVICE void gdp_split_f32x2_to_half2_hi_lo(float x0, float x1, __half2& hi2, __half2& lo2) noexcept {
    const float c0 = fminf(fmaxf(x0, -65504.0f), 65504.0f);
    const float c1 = fminf(fmaxf(x1, -65504.0f), 65504.0f);
    hi2 = __floats2half2_rn(c0, c1);
    const float2 hf2 = __half22float2(hi2);
    lo2 = __floats2half2_rn((c0 - hf2.x) * kGdpOzakiScale, (c1 - hf2.y) * kGdpOzakiScale);
}

struct alignas(16) Sm121GdpWyPrepOzaki2Smem {
    union {
        struct {
            __half s_k_hi[kGdpWyChunkM][136];
            __half s_k_lo[kGdpWyChunkM][136];
            __half s_q_hi[kGdpWyChunkB][136];
            __half s_q_lo[kGdpWyChunkB][136];
        } kq;
        struct {
            float s_Minv[kGdpWyChunkM][49];
            __half s_M_hi[kGdpWyChunkM][56];
            __half s_M_lo[kGdpWyChunkM][56];
            __half s_P_hi[kGdpWyChunkB][56];
            __half s_P_lo[kGdpWyChunkB][56];
        } mp;
    } u;
    float s_L_f32[kGdpWyChunkM][49];
    float s_P_f32[kGdpWyChunkB][49];
    float s_G[kGdpWyChunkB];
    float s_beta[kGdpWyChunkM];
};
static_assert(
    sizeof(Sm121GdpWyPrepOzaki2Smem) <= 48128,
    "Sm121GdpWyPrepOzaki2Smem must fit <= 48 KiB incl. 1 KiB driver SMEM for 2 CTAs/SM"
);

M5_DEVICE void gdp_wy_prep_ozaki2_finalize_from_smem(
    Sm121GdpWyPrepOzaki2Smem& sm,
    __half* __restrict__ K_hi_out,
    __half* __restrict__ K_lo_out,
    float* __restrict__ V_f32_out,
    __half* __restrict__ M_hi_out,
    __half* __restrict__ M_lo_out,
    __half* __restrict__ Q_hi_out,
    __half* __restrict__ Q_lo_out,
    __half* __restrict__ P_hi_out,
    __half* __restrict__ P_lo_out,
    float* __restrict__ SC_out,
    size_t hc,
    int B,
    int M,
    int tid,
    int warp,
    int lane,
    int group,
    int tig
) noexcept {
    constexpr int kThreads = 256;
    constexpr int kWarps = 8;
    constexpr int kQk = 128;
    constexpr int kVd = 64;
    if (B < kGdpWyChunkB) {
        float* Vd = V_f32_out + hc * (kGdpWyChunkM * kVd);
        for (int i = M + warp; i < kGdpWyChunkM; i += kWarps) {
            if (lane < 16) {
                reinterpret_cast<uint4*>(sm.u.kq.s_k_hi[i])[lane] = make_uint4(0U, 0U, 0U, 0U);
                reinterpret_cast<uint4*>(sm.u.kq.s_k_lo[i])[lane] = make_uint4(0U, 0U, 0U, 0U);
                reinterpret_cast<uint4*>(Vd + i * kVd)[lane] = make_uint4(0U, 0U, 0U, 0U);
            }
        }
        for (int i = B + warp; i < kGdpWyChunkB; i += kWarps) {
            if (lane < 16) {
                reinterpret_cast<uint4*>(sm.u.kq.s_q_hi[i])[lane] = make_uint4(0U, 0U, 0U, 0U);
                reinterpret_cast<uint4*>(sm.u.kq.s_q_lo[i])[lane] = make_uint4(0U, 0U, 0U, 0U);
            }
        }
    }
    __syncthreads();

    __half* Kd_hi = K_hi_out + hc * (kGdpWyChunkM * kQk);
    __half* Kd_lo = K_lo_out + hc * (kGdpWyChunkM * kQk);
    for (int i = tid; i < 768; i += kThreads) {
        const int r = i >> 4;
        const int u = i & 15;
        *reinterpret_cast<uint4*>(Kd_hi + r * kQk + u * 8) = *reinterpret_cast<const uint4*>(&sm.u.kq.s_k_hi[r][u * 8]);
        *reinterpret_cast<uint4*>(Kd_lo + r * kQk + u * 8) = *reinterpret_cast<const uint4*>(&sm.u.kq.s_k_lo[r][u * 8]);
    }
    __half* Qd_hi = Q_hi_out + hc * (kGdpWyChunkB * kQk);
    __half* Qd_lo = Q_lo_out + hc * (kGdpWyChunkB * kQk);
    {
        const int r = tid >> 4;
        const int u = tid & 15;
        *reinterpret_cast<uint4*>(Qd_hi + r * kQk + u * 8) = *reinterpret_cast<const uint4*>(&sm.u.kq.s_q_hi[r][u * 8]);
        *reinterpret_cast<uint4*>(Qd_lo + r * kQk + u * 8) = *reinterpret_cast<const uint4*>(&sm.u.kq.s_q_lo[r][u * 8]);
    }

    const float G_end = sm.s_G[B - 1];
    float* sc_dst = SC_out + hc * kGdpWyScFloats;
    if (tid < 16) {
        sc_dst[tid] = (tid < B) ? expf(sm.s_G[tid]) : 0.0f;
        sc_dst[16 + tid] = (tid < B) ? expf(G_end - sm.s_G[tid]) : 0.0f;
        sc_dst[84 + tid] = (tid < B) ? sm.s_G[tid] : 0.0f;
    }
    if (tid < 48) {
        sc_dst[32 + tid] = (tid < M) ? (sm.s_beta[tid] * expf(sm.s_G[tid / 3])) : 0.0f;
    }
    if (tid == 0) {
        sc_dst[80] = expf(G_end);
        sc_dst[81] = 0.0f;
        sc_dst[82] = 0.0f;
        sc_dst[83] = 0.0f;
    }

    // Wave 6E: Pack only the 18 active non-zero tiles (12 lower-triangular L tiles + 6 P tiles,
    // skipping 6 dead strictly-upper L tiles -> -25% MMA volume) while preserving Wave 6C's
    // exact single-acc_hl accumulation order for 0-bit-diff parity!
    static constexpr uint8_t kActiveLMi[12] = {0U, 0U, 1U, 1U, 1U, 1U, 2U, 2U, 2U, 2U, 2U, 2U};
    static constexpr uint8_t kActiveLNj[12] = {0U, 1U, 0U, 1U, 2U, 3U, 0U, 1U, 2U, 3U, 4U, 5U};
    for (int tile = warp; tile < 18; tile += kWarps) {
        float acc_hh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_hl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (tile < 12) {
            const int mi = static_cast<int>(kActiveLMi[tile]);
            const int nj = static_cast<int>(kActiveLNj[tile]);
            const int r0 = mi * 16 + group;
            const int r1 = r0 + 8;
            const int c_col = nj * 8 + tig * 2;
            const uint32_t* kh0 = reinterpret_cast<const uint32_t*>(sm.u.kq.s_k_hi[r0]);
            const uint32_t* kh1 = reinterpret_cast<const uint32_t*>(sm.u.kq.s_k_hi[r1]);
            const uint32_t* kl0 = reinterpret_cast<const uint32_t*>(sm.u.kq.s_k_lo[r0]);
            const uint32_t* kl1 = reinterpret_cast<const uint32_t*>(sm.u.kq.s_k_lo[r1]);
            const uint32_t* kch = reinterpret_cast<const uint32_t*>(sm.u.kq.s_k_hi[nj * 8 + group]);
            const uint32_t* kcl = reinterpret_cast<const uint32_t*>(sm.u.kq.s_k_lo[nj * 8 + group]);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af_h[4] = {kh0[ks * 8 + tig], kh1[ks * 8 + tig], kh0[ks * 8 + 4 + tig], kh1[ks * 8 + 4 + tig]};
                const uint32_t af_l[4] = {kl0[ks * 8 + tig], kl1[ks * 8 + tig], kl0[ks * 8 + 4 + tig], kl1[ks * 8 + 4 + tig]};
                const uint32_t bh0 = kch[ks * 8 + tig];
                const uint32_t bh1 = kch[ks * 8 + 4 + tig];
                const uint32_t bl0 = kcl[ks * 8 + tig];
                const uint32_t bl1 = kcl[ks * 8 + 4 + tig];
                gdp_mma_f16_m16n8k16(acc_hh, af_h, bh0, bh1);
                gdp_mma_f16_m16n8k16(acc_hl, af_h, bl0, bl1);
                gdp_mma_f16_m16n8k16(acc_hl, af_l, bh0, bh1);
            }
            auto eL = [&](int r, int col, float val) -> float {
                if (r > col && r < M && col < M) {
                    return sm.s_beta[r] * expf(sm.s_G[r / 3] - sm.s_G[col / 3]) * val;
                }
                return (r == col) ? 1.0f : 0.0f;
            };
            sm.s_L_f32[r0][c_col + 0] = eL(r0, c_col + 0, fmaf(kGdpOzakiInvScale, acc_hl[0], acc_hh[0]));
            sm.s_L_f32[r0][c_col + 1] = eL(r0, c_col + 1, fmaf(kGdpOzakiInvScale, acc_hl[1], acc_hh[1]));
            sm.s_L_f32[r1][c_col + 0] = eL(r1, c_col + 0, fmaf(kGdpOzakiInvScale, acc_hl[2], acc_hh[2]));
            sm.s_L_f32[r1][c_col + 1] = eL(r1, c_col + 1, fmaf(kGdpOzakiInvScale, acc_hl[3], acc_hh[3]));
        } else {
            const int nj = tile - 12;
            const uint32_t* qh0 = reinterpret_cast<const uint32_t*>(sm.u.kq.s_q_hi[group]);
            const uint32_t* qh1 = reinterpret_cast<const uint32_t*>(sm.u.kq.s_q_hi[group + 8]);
            const uint32_t* ql0 = reinterpret_cast<const uint32_t*>(sm.u.kq.s_q_lo[group]);
            const uint32_t* ql1 = reinterpret_cast<const uint32_t*>(sm.u.kq.s_q_lo[group + 8]);
            const uint32_t* kch = reinterpret_cast<const uint32_t*>(sm.u.kq.s_k_hi[nj * 8 + group]);
            const uint32_t* kcl = reinterpret_cast<const uint32_t*>(sm.u.kq.s_k_lo[nj * 8 + group]);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af_h[4] = {qh0[ks * 8 + tig], qh1[ks * 8 + tig], qh0[ks * 8 + 4 + tig], qh1[ks * 8 + 4 + tig]};
                const uint32_t af_l[4] = {ql0[ks * 8 + tig], ql1[ks * 8 + tig], ql0[ks * 8 + 4 + tig], ql1[ks * 8 + 4 + tig]};
                const uint32_t bh0 = kch[ks * 8 + tig];
                const uint32_t bh1 = kch[ks * 8 + 4 + tig];
                const uint32_t bl0 = kcl[ks * 8 + tig];
                const uint32_t bl1 = kcl[ks * 8 + 4 + tig];
                gdp_mma_f16_m16n8k16(acc_hh, af_h, bh0, bh1);
                gdp_mma_f16_m16n8k16(acc_hl, af_h, bl0, bl1);
                gdp_mma_f16_m16n8k16(acc_hl, af_l, bh0, bh1);
            }
            auto eP = [&](int b, int j, float val) -> float {
                return (b < B && j <= b * 3 + 2 && j < M) ? (val * expf(sm.s_G[b] - sm.s_G[j / 3])) : 0.0f;
            };
            const int c_col = nj * 8 + tig * 2;
            sm.s_P_f32[group][c_col + 0] = eP(group, c_col + 0, fmaf(kGdpOzakiInvScale, acc_hl[0], acc_hh[0]));
            sm.s_P_f32[group][c_col + 1] = eP(group, c_col + 1, fmaf(kGdpOzakiInvScale, acc_hl[1], acc_hh[1]));
            sm.s_P_f32[group + 8][c_col + 0] = eP(group + 8, c_col + 0, fmaf(kGdpOzakiInvScale, acc_hl[2], acc_hh[2]));
            sm.s_P_f32[group + 8][c_col + 1] = eP(group + 8, c_col + 1, fmaf(kGdpOzakiInvScale, acc_hl[3], acc_hh[3]));
        }
    }
    __syncthreads();

    // Wave 6E: Chained 256-Thread Exact Left-to-Right FP32 48x48 Unit-Triangular Forward Substitution
    //   - 0x00000000 bit-for-bit identical to Wave 6C's 47-step left-to-right column forward substitution
    //     while parallelizing all off-diagonal 16x16 / 16x32 prefix dot-products across 256 threads and
    //     keeping the three 16x16 diagonal solves in 16 unrolled scalar registers (0 B extra SMEM, STACK=0).
    const int sub_r = tid >> 4;
    const int sub_c = tid & 15;
    sm.u.mp.s_Minv[sub_r][16 + sub_c] = 0.0f;
    sm.u.mp.s_Minv[sub_r][32 + sub_c] = 0.0f;
    sm.u.mp.s_Minv[16 + sub_r][32 + sub_c] = 0.0f;
    if (tid < 16) {
        const int col = tid;
        float mc[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            mc[r] = (r == col) ? 1.0f : 0.0f;
        }
        #pragma unroll
        for (int r = 1; r < 16; ++r) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < r; ++k) {
                if (k >= col) {
                    sum = fmaf(sm.s_L_f32[r][k], mc[k], sum);
                }
            }
            if (col < r) {
                mc[r] = -sum;
            }
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            sm.u.mp.s_Minv[r][col] = mc[r];
        }
    } else if (tid >= 32) {
        for (int idx = tid - 32; idx < 384; idx += (kThreads - 32)) {
            const int br = idx / 24;
            const int c2 = (idx - br * 24) * 2;
            __half2 hi2, lo2;
            gdp_split_f32x2_to_half2_hi_lo(sm.s_P_f32[br][c2], sm.s_P_f32[br][c2 + 1], hi2, lo2);
            *reinterpret_cast<__half2*>(&sm.u.mp.s_P_hi[br][c2]) = hi2;
            *reinterpret_cast<__half2*>(&sm.u.mp.s_P_lo[br][c2]) = lo2;
        }
    }
    __syncthreads();

    {
        float p10 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (k >= sub_c) {
                p10 = fmaf(sm.s_L_f32[16 + sub_r][k], sm.u.mp.s_Minv[k][sub_c], p10);
            }
        }
        sm.u.mp.s_Minv[16 + sub_r][sub_c] = p10;
    }
    __syncthreads();

    if (tid < 32) {
        const int col = tid;
        float mc[16];
        #pragma unroll
        for (int sr = 0; sr < 16; ++sr) {
            const int r = 16 + sr;
            float sum = (col < 16) ? sm.u.mp.s_Minv[r][col] : 0.0f;
            #pragma unroll
            for (int sk = 0; sk < sr; ++sk) {
                if (16 + sk >= col) {
                    sum = fmaf(sm.s_L_f32[r][16 + sk], mc[sk], sum);
                }
            }
            const float val = (col == r) ? 1.0f : ((col < r) ? -sum : 0.0f);
            mc[sr] = val;
            sm.u.mp.s_Minv[r][col] = val;
        }
    }
    __syncthreads();

    {
        float p20 = 0.0f;
        float p21 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            if (k >= sub_c) {
                p20 = fmaf(sm.s_L_f32[32 + sub_r][k], sm.u.mp.s_Minv[k][sub_c], p20);
            }
        }
        #pragma unroll
        for (int k = 16; k < 32; ++k) {
            if (k >= 16 + sub_c) {
                p21 = fmaf(sm.s_L_f32[32 + sub_r][k], sm.u.mp.s_Minv[k][16 + sub_c], p21);
            }
        }
        sm.u.mp.s_Minv[32 + sub_r][sub_c] = p20;
        sm.u.mp.s_Minv[32 + sub_r][16 + sub_c] = p21;
    }
    __syncthreads();

    if (tid < 48) {
        const int col = tid;
        float mc[16];
        #pragma unroll
        for (int sr = 0; sr < 16; ++sr) {
            const int r = 32 + sr;
            float sum = (col < 32) ? sm.u.mp.s_Minv[r][col] : 0.0f;
            #pragma unroll
            for (int sk = 0; sk < sr; ++sk) {
                if (32 + sk >= col) {
                    sum = fmaf(sm.s_L_f32[r][32 + sk], mc[sk], sum);
                }
            }
            const float val = (col == r) ? 1.0f : ((col < r) ? -sum : 0.0f);
            mc[sr] = val;
            sm.u.mp.s_Minv[r][col] = val;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < 1152; idx += kThreads) {
        const int r = idx / 24;
        const int c2 = (idx - r * 24) * 2;
        __half2 hi2, lo2;
        gdp_split_f32x2_to_half2_hi_lo(sm.u.mp.s_Minv[r][c2], sm.u.mp.s_Minv[r][c2 + 1], hi2, lo2);
        *reinterpret_cast<__half2*>(&sm.u.mp.s_M_hi[r][c2]) = hi2;
        *reinterpret_cast<__half2*>(&sm.u.mp.s_M_lo[r][c2]) = lo2;
    }
    __syncthreads();

    if (tid < 96) {
        const int br = tid / 6;
        const int bu = tid - br * 6;
        const size_t p_off = hc * (kGdpWyChunkB * kGdpWyChunkM) + br * kGdpWyChunkM + bu * 8;
        *reinterpret_cast<uint4*>(P_hi_out + p_off) = *reinterpret_cast<const uint4*>(&sm.u.mp.s_P_hi[br][bu * 8]);
        *reinterpret_cast<uint4*>(P_lo_out + p_off) = *reinterpret_cast<const uint4*>(&sm.u.mp.s_P_lo[br][bu * 8]);
    }
    __half* Md_hi = M_hi_out + hc * (kGdpWyChunkM * kGdpWyChunkM);
    __half* Md_lo = M_lo_out + hc * (kGdpWyChunkM * kGdpWyChunkM);
    for (int i = tid; i < 288; i += kThreads) {
        const int r = i / 6;
        const int u = i - r * 6;
        *reinterpret_cast<uint4*>(Md_hi + r * kGdpWyChunkM + u * 8) = *reinterpret_cast<const uint4*>(&sm.u.mp.s_M_hi[r][u * 8]);
        *reinterpret_cast<uint4*>(Md_lo + r * kGdpWyChunkM + u * 8) = *reinterpret_cast<const uint4*>(&sm.u.mp.s_M_lo[r][u * 8]);
    }
}

template <typename CuT>
__global__ void __launch_bounds__(256, 2) sm121_gdp_wy_prep_ozaki2_kernel(
    const uint16_t* __restrict__ q,
    int64_t q_st, int64_t q_sh,
    const uint16_t* __restrict__ k,
    int64_t k_st, int64_t k_sh, int64_t k_sj,
    const uint16_t* __restrict__ v,
    int64_t v_st, int64_t v_sh, int64_t v_sj,
    const void* __restrict__ decay,
    int64_t dec_st, int64_t dec_sh, bool dec_bf16,
    const void* __restrict__ beta_logits,
    int64_t bet_st, int64_t bet_sh, int64_t bet_sj, bool bet_bf16,
    const void* __restrict__ a_log,
    bool a_log_bf16,
    const void* __restrict__ dt_bias,
    bool dt_bias_bf16,
    const CuT* __restrict__ cu_seqlens,
    __half* __restrict__ K_hi_out,
    __half* __restrict__ K_lo_out,
    float* __restrict__ V_f32_out,
    __half* __restrict__ M_hi_out,
    __half* __restrict__ M_lo_out,
    __half* __restrict__ Q_hi_out,
    __half* __restrict__ Q_lo_out,
    __half* __restrict__ P_hi_out,
    __half* __restrict__ P_lo_out,
    float* __restrict__ SC_out,
    int32_t c0,
    int32_t nc,
    int32_t H,
    float lower_bound,
    bool has_lower_bound
) {
    constexpr int kThreads = 256;
    constexpr int kWarps = 8;
    constexpr int kVd = 64;
    constexpr float kInvSqrtDk = 0.08838834764831845f;

    const int chunk = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int seq = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;

    const int64_t bos = static_cast<int64_t>(cu_seqlens[seq]);
    const int64_t eos = static_cast<int64_t>(cu_seqlens[seq + 1]);
    const int64_t seq_len = eos - bos;
    const int64_t t_rel = static_cast<int64_t>(c0 + chunk) * kGdpWyChunkB;
    if (t_rel >= seq_len) return;

    const int64_t t0 = bos + t_rel;
    const int B = static_cast<int>(
        (seq_len - t_rel < static_cast<int64_t>(kGdpWyChunkB))
            ? (seq_len - t_rel)
            : static_cast<int64_t>(kGdpWyChunkB)
    );
    const int M = B * 3;
    const size_t hc = (static_cast<size_t>(seq * H + h)) * static_cast<size_t>(nc) + static_cast<size_t>(chunk);

    __shared__ Sm121GdpWyPrepOzaki2Smem sm;

    const float a_val = load_scalar_f32(a_log, h, a_log_bf16);
    const float dt_val = load_scalar_f32(dt_bias, h, dt_bias_bf16);

    if (tid < B) {
        const int64_t gt = t0 + tid;
        const float dec_val = load_scalar_f32(decay, gt * dec_st + static_cast<int64_t>(h) * dec_sh, dec_bf16);
        sm.s_G[tid] = compute_gdp_log_gamma(dec_val, a_val, dt_val, lower_bound, has_lower_bound);
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float bl = load_scalar_f32(
                beta_logits,
                gt * bet_st + static_cast<int64_t>(h) * bet_sh + static_cast<int64_t>(r) * bet_sj,
                bet_bf16
            );
            sm.s_beta[tid * 3 + r] = 1.0f / (1.0f + expf(-bl));
        }
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int b = 0; b < B; ++b) {
            acc += sm.s_G[b];
            sm.s_G[b] = acc;
        }
    }

    const bool q_vec_ok = (((reinterpret_cast<uintptr_t>(q) & 7ULL) == 0ULL) && ((q_st & 3LL) == 0LL) && ((q_sh & 3LL) == 0LL));
    for (int b = warp; b < B; b += kWarps) {
        const uint16_t* qp = q + (t0 + b) * q_st + static_cast<int64_t>(h) * q_sh + (lane << 2);
        float q0, q1, q2, q3;
        if (q_vec_ok) {
            const uint2 raw = *reinterpret_cast<const uint2*>(qp);
            q0 = bf16_u16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFU));
            q1 = bf16_u16_to_f32(static_cast<uint16_t>(raw.x >> 16));
            q2 = bf16_u16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFU));
            q3 = bf16_u16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        } else {
            q0 = bf16_u16_to_f32(qp[0]);
            q1 = bf16_u16_to_f32(qp[1]);
            q2 = bf16_u16_to_f32(qp[2]);
            q3 = bf16_u16_to_f32(qp[3]);
        }
        const float q_sq = gdp_warp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        const float q_sc = rsqrtf(q_sq + 1e-6f) * kInvSqrtDk;
        __half2 h0, l0, h1, l1;
        gdp_split_f32x2_to_half2_hi_lo(q0 * q_sc, q1 * q_sc, h0, l0);
        gdp_split_f32x2_to_half2_hi_lo(q2 * q_sc, q3 * q_sc, h1, l1);
        *reinterpret_cast<uint2*>(&sm.u.kq.s_q_hi[b][lane << 2]) = make_uint2(gdp_half2_to_u32(h0), gdp_half2_to_u32(h1));
        *reinterpret_cast<uint2*>(&sm.u.kq.s_q_lo[b][lane << 2]) = make_uint2(gdp_half2_to_u32(l0), gdp_half2_to_u32(l1));
    }

    const bool k_vec_ok = (((reinterpret_cast<uintptr_t>(k) & 7ULL) == 0ULL) && ((k_st & 3LL) == 0LL) && ((k_sh & 3LL) == 0LL) && ((k_sj & 3LL) == 0LL));
    for (int m_idx = warp; m_idx < M; m_idx += kWarps) {
        const int b = m_idx / 3;
        const int r = m_idx - b * 3;
        const uint16_t* kp = k + (t0 + b) * k_st + static_cast<int64_t>(h) * k_sh + static_cast<int64_t>(r) * k_sj + (lane << 2);
        float k0, k1, k2, k3;
        if (k_vec_ok) {
            const uint2 raw = *reinterpret_cast<const uint2*>(kp);
            k0 = bf16_u16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFU));
            k1 = bf16_u16_to_f32(static_cast<uint16_t>(raw.x >> 16));
            k2 = bf16_u16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFU));
            k3 = bf16_u16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        } else {
            k0 = bf16_u16_to_f32(kp[0]);
            k1 = bf16_u16_to_f32(kp[1]);
            k2 = bf16_u16_to_f32(kp[2]);
            k3 = bf16_u16_to_f32(kp[3]);
        }
        const float k_sq = gdp_warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
        const float k_sc = rsqrtf(k_sq + 1e-6f);
        __half2 h0, l0, h1, l1;
        gdp_split_f32x2_to_half2_hi_lo(k0 * k_sc, k1 * k_sc, h0, l0);
        gdp_split_f32x2_to_half2_hi_lo(k2 * k_sc, k3 * k_sc, h1, l1);
        *reinterpret_cast<uint2*>(&sm.u.kq.s_k_hi[m_idx][lane << 2]) = make_uint2(gdp_half2_to_u32(h0), gdp_half2_to_u32(h1));
        *reinterpret_cast<uint2*>(&sm.u.kq.s_k_lo[m_idx][lane << 2]) = make_uint2(gdp_half2_to_u32(l0), gdp_half2_to_u32(l1));
    }

    float* Vd = V_f32_out + hc * (kGdpWyChunkM * kVd);
    for (int idx = tid; idx < M * kVd; idx += kThreads) {
        const int m_idx = idx >> 6;
        const int col = idx & 63;
        const int b = m_idx / 3;
        const int r = m_idx - b * 3;
        const float vf = bf16_u16_to_f32(
            v[(t0 + b) * v_st + static_cast<int64_t>(h) * v_sh + static_cast<int64_t>(r) * v_sj + col]
        );
        Vd[m_idx * kVd + col] = vf * sm.s_beta[m_idx];
    }

    gdp_wy_prep_ozaki2_finalize_from_smem(
        sm, K_hi_out, K_lo_out, V_f32_out, M_hi_out, M_lo_out,
        Q_hi_out, Q_lo_out, P_hi_out, P_lo_out, SC_out,
        hc, B, M, tid, warp, lane, group, tig
    );
}

template <typename IdxT, typename CuT>
__global__ void __launch_bounds__(256, 2) sm121_gdp_wy_prep_conv_ozaki2_kernel(
    const uint16_t* __restrict__ raw_qkv,
    int64_t qkv_st,
    const uint16_t* __restrict__ conv_w,
    int64_t cw_s0, int64_t cw_s1,
    const uint16_t* __restrict__ conv_state,
    int64_t cs_s0, int64_t cs_s1, int64_t cs_s2,
    const IdxT* __restrict__ state_indices,
    int64_t si_stride,
    const bool* __restrict__ has_init,
    int64_t null_state_idx,
    const void* __restrict__ decay,
    int64_t dec_st, int64_t dec_sh, bool dec_bf16,
    const void* __restrict__ beta_logits,
    int64_t bet_st, int64_t bet_sh, int64_t bet_sj, bool bet_bf16,
    const void* __restrict__ a_log,
    bool a_log_bf16,
    const void* __restrict__ dt_bias,
    bool dt_bias_bf16,
    const CuT* __restrict__ cu_seqlens,
    __half* __restrict__ K_hi_out,
    __half* __restrict__ K_lo_out,
    float* __restrict__ V_f32_out,
    __half* __restrict__ M_hi_out,
    __half* __restrict__ M_lo_out,
    __half* __restrict__ Q_hi_out,
    __half* __restrict__ Q_lo_out,
    __half* __restrict__ P_hi_out,
    __half* __restrict__ P_lo_out,
    float* __restrict__ SC_out,
    int32_t c0,
    int32_t nc,
    int32_t H,
    float lower_bound,
    bool has_lower_bound
) {
    constexpr int kVd = 64;
    constexpr float kInvSqrtDk = 0.08838834764831845f;

    const int chunk = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int seq = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;

    const int64_t bos = static_cast<int64_t>(cu_seqlens[seq]);
    const int64_t eos = static_cast<int64_t>(cu_seqlens[seq + 1]);
    const int64_t seq_len = eos - bos;
    const int64_t t_rel = static_cast<int64_t>(c0 + chunk) * kGdpWyChunkB;
    if (t_rel >= seq_len) return;

    const int64_t t0 = bos + t_rel;
    const int B = static_cast<int>(
        (seq_len - t_rel < static_cast<int64_t>(kGdpWyChunkB))
            ? (seq_len - t_rel)
            : static_cast<int64_t>(kGdpWyChunkB)
    );
    const int M = B * 3;
    const size_t hc = (static_cast<size_t>(seq * H + h)) * static_cast<size_t>(nc) + static_cast<size_t>(chunk);

    __shared__ Sm121GdpWyPrepOzaki2Smem sm;

    const float a_val = load_scalar_f32(a_log, h, a_log_bf16);
    const float dt_val = load_scalar_f32(dt_bias, h, dt_bias_bf16);

    if (tid < B) {
        const int64_t gt = t0 + tid;
        const float dec_val = load_scalar_f32(decay, gt * dec_st + static_cast<int64_t>(h) * dec_sh, dec_bf16);
        sm.s_G[tid] = compute_gdp_log_gamma(dec_val, a_val, dt_val, lower_bound, has_lower_bound);
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float bl = load_scalar_f32(
                beta_logits,
                gt * bet_st + static_cast<int64_t>(h) * bet_sh + static_cast<int64_t>(r) * bet_sj,
                bet_bf16
            );
            sm.s_beta[tid * 3 + r] = 1.0f / (1.0f + expf(-bl));
        }
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int b = 0; b < B; ++b) {
            acc += sm.s_G[b];
            sm.s_G[b] = acc;
        }
    }

    {
        const int64_t slot = static_cast<int64_t>(state_indices[static_cast<int64_t>(seq) * si_stride]);
        const bool use_init = (has_init != nullptr) && has_init[seq] && (slot >= 0) && (slot != null_state_idx);
        const bool vec8_ok = (((reinterpret_cast<uintptr_t>(raw_qkv) & 7ULL) == 0ULL) && ((qkv_st & 3LL) == 0LL));
        const bool vec4_ok = (((reinterpret_cast<uintptr_t>(raw_qkv) & 3ULL) == 0ULL) && ((qkv_st & 1LL) == 0LL));

        if (warp < 4) {
            const int64_t ch_base = (warp == 0)
                ? (static_cast<int64_t>(h) * 128LL)
                : (static_cast<int64_t>(H) * 128LL + static_cast<int64_t>(h * 3 + (warp - 1)) * 128LL);
            const int64_t c0_ch = ch_base + static_cast<int64_t>(lane << 2);

            float w0[4], w1[4], w2[4], w3[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint16_t* wp = conv_w + (c0_ch + i) * cw_s0;
                w0[i] = bf16_u16_to_f32(wp[0 * cw_s1]);
                w1[i] = bf16_u16_to_f32(wp[1 * cw_s1]);
                w2[i] = bf16_u16_to_f32(wp[2 * cw_s1]);
                w3[i] = bf16_u16_to_f32(wp[3 * cw_s1]);
            }

            auto load_hist4 = [&](int64_t rel, float (&dst)[4]) {
                if (rel >= 0) {
                    const uint16_t* rp = raw_qkv + (bos + rel) * qkv_st + c0_ch;
                    if (vec8_ok) {
                        const uint2 u = *reinterpret_cast<const uint2*>(rp);
                        dst[0] = bf16_u16_to_f32(static_cast<uint16_t>(u.x & 0xFFFFU));
                        dst[1] = bf16_u16_to_f32(static_cast<uint16_t>(u.x >> 16));
                        dst[2] = bf16_u16_to_f32(static_cast<uint16_t>(u.y & 0xFFFFU));
                        dst[3] = bf16_u16_to_f32(static_cast<uint16_t>(u.y >> 16));
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) dst[i] = bf16_u16_to_f32(rp[i]);
                    }
                } else if (use_init) {
                    const int64_t h_idx = 3 + rel;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dst[i] = bf16_u16_to_f32(conv_state[slot * cs_s0 + (c0_ch + i) * cs_s1 + h_idx * cs_s2]);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) dst[i] = 0.0f;
                }
            };

            float s0[4], s1[4], s2[4];
            load_hist4(t_rel - 3, s0);
            load_hist4(t_rel - 2, s1);
            load_hist4(t_rel - 1, s2);

            for (int b = 0; b < B; ++b) {
                float xv[4];
                const uint16_t* rp = raw_qkv + (t0 + b) * qkv_st + c0_ch;
                if (vec8_ok) {
                    const uint2 u = *reinterpret_cast<const uint2*>(rp);
                    xv[0] = bf16_u16_to_f32(static_cast<uint16_t>(u.x & 0xFFFFU));
                    xv[1] = bf16_u16_to_f32(static_cast<uint16_t>(u.x >> 16));
                    xv[2] = bf16_u16_to_f32(static_cast<uint16_t>(u.y & 0xFFFFU));
                    xv[3] = bf16_u16_to_f32(static_cast<uint16_t>(u.y >> 16));
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) xv[i] = bf16_u16_to_f32(rp[i]);
                }

                float y[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float acc = 0.0f;
                    acc += s0[i] * w0[i];
                    acc += s1[i] * w1[i];
                    acc += s2[i] * w2[i];
                    acc += xv[i] * w3[i];
                    const float silu = acc / (1.0f + expf(-acc));
                    y[i] = bf16_u16_to_f32(f32_to_bf16_u16(silu));
                    s0[i] = s1[i];
                    s1[i] = s2[i];
                    s2[i] = xv[i];
                }

                const float sq = gdp_warp_reduce_sum(y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3]);
                const float sc = (warp == 0) ? (rsqrtf(sq + 1e-6f) * kInvSqrtDk) : rsqrtf(sq + 1e-6f);
                __half2 h0, l0, h1, l1;
                gdp_split_f32x2_to_half2_hi_lo(y[0] * sc, y[1] * sc, h0, l0);
                gdp_split_f32x2_to_half2_hi_lo(y[2] * sc, y[3] * sc, h1, l1);
                if (warp == 0) {
                    *reinterpret_cast<uint2*>(&sm.u.kq.s_q_hi[b][lane << 2]) = make_uint2(gdp_half2_to_u32(h0), gdp_half2_to_u32(h1));
                    *reinterpret_cast<uint2*>(&sm.u.kq.s_q_lo[b][lane << 2]) = make_uint2(gdp_half2_to_u32(l0), gdp_half2_to_u32(l1));
                } else {
                    const int m_idx = b * 3 + (warp - 1);
                    *reinterpret_cast<uint2*>(&sm.u.kq.s_k_hi[m_idx][lane << 2]) = make_uint2(gdp_half2_to_u32(h0), gdp_half2_to_u32(h1));
                    *reinterpret_cast<uint2*>(&sm.u.kq.s_k_lo[m_idx][lane << 2]) = make_uint2(gdp_half2_to_u32(l0), gdp_half2_to_u32(l1));
                }
            }
        } else if (warp < 7) {
            const int vr = warp - 4;
            const int64_t ch_base = static_cast<int64_t>(H) * 512LL + static_cast<int64_t>(h * 3 + vr) * 64LL;
            const int64_t c0_ch = ch_base + static_cast<int64_t>(lane << 1);

            float vw0[2], vw1[2], vw2[2], vw3[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint16_t* wp = conv_w + (c0_ch + i) * cw_s0;
                vw0[i] = bf16_u16_to_f32(wp[0 * cw_s1]);
                vw1[i] = bf16_u16_to_f32(wp[1 * cw_s1]);
                vw2[i] = bf16_u16_to_f32(wp[2 * cw_s1]);
                vw3[i] = bf16_u16_to_f32(wp[3 * cw_s1]);
            }

            auto load_hist2 = [&](int64_t rel, float (&dst)[2]) {
                if (rel >= 0) {
                    const uint16_t* rp = raw_qkv + (bos + rel) * qkv_st + c0_ch;
                    if (vec4_ok) {
                        const uint32_t u = *reinterpret_cast<const uint32_t*>(rp);
                        dst[0] = bf16_u16_to_f32(static_cast<uint16_t>(u & 0xFFFFU));
                        dst[1] = bf16_u16_to_f32(static_cast<uint16_t>(u >> 16));
                    } else {
                        dst[0] = bf16_u16_to_f32(rp[0]);
                        dst[1] = bf16_u16_to_f32(rp[1]);
                    }
                } else if (use_init) {
                    const int64_t h_idx = 3 + rel;
                    dst[0] = bf16_u16_to_f32(conv_state[slot * cs_s0 + (c0_ch + 0) * cs_s1 + h_idx * cs_s2]);
                    dst[1] = bf16_u16_to_f32(conv_state[slot * cs_s0 + (c0_ch + 1) * cs_s1 + h_idx * cs_s2]);
                } else {
                    dst[0] = 0.0f;
                    dst[1] = 0.0f;
                }
            };

            float vs0[2], vs1[2], vs2[2];
            load_hist2(t_rel - 3, vs0);
            load_hist2(t_rel - 2, vs1);
            load_hist2(t_rel - 1, vs2);

            float* Vd = V_f32_out + hc * (kGdpWyChunkM * kVd);
            for (int b = 0; b < B; ++b) {
                float xv[2];
                const uint16_t* rp = raw_qkv + (t0 + b) * qkv_st + c0_ch;
                if (vec4_ok) {
                    const uint32_t u = *reinterpret_cast<const uint32_t*>(rp);
                    xv[0] = bf16_u16_to_f32(static_cast<uint16_t>(u & 0xFFFFU));
                    xv[1] = bf16_u16_to_f32(static_cast<uint16_t>(u >> 16));
                } else {
                    xv[0] = bf16_u16_to_f32(rp[0]);
                    xv[1] = bf16_u16_to_f32(rp[1]);
                }

                float vy[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float acc = 0.0f;
                    acc += vs0[i] * vw0[i];
                    acc += vs1[i] * vw1[i];
                    acc += vs2[i] * vw2[i];
                    acc += xv[i] * vw3[i];
                    const float silu = acc / (1.0f + expf(-acc));
                    vy[i] = bf16_u16_to_f32(f32_to_bf16_u16(silu));
                    vs0[i] = vs1[i];
                    vs1[i] = vs2[i];
                    vs2[i] = xv[i];
                }
                const int m_idx = b * 3 + vr;
                const float beta_v = sm.s_beta[m_idx];
                *reinterpret_cast<float2*>(&Vd[m_idx * kVd + (lane << 1)]) =
                    make_float2(vy[0] * beta_v, vy[1] * beta_v);
            }
        }
    }

    gdp_wy_prep_ozaki2_finalize_from_smem(
        sm, K_hi_out, K_lo_out, V_f32_out, M_hi_out, M_lo_out,
        Q_hi_out, Q_lo_out, P_hi_out, P_lo_out, SC_out,
        hc, B, M, tid, warp, lane, group, tig
    );
}

// Wave 6E: 48,080 B (+ 1,024 B SM121 driver SMEM = 49,104 B <= 49,152 B) Phased-Union 2-CTA/SM
// Ozaki-2 WY Scan Layout: runs all 96 CTAs (4 V-blocks x 24 heads) concurrently in 1 single wave
// across GB10's 48 SMs while overlapping 23 KiB next-chunk DMA with Phase 4 and preserving 100%
// 0-byte-diff bit-exactness with Wave 6C!
struct alignas(16) Sm121GdpWyScanV16Ozaki2Smem {
    __half s_k_hi[kGdpWyChunkM][136];
    __half s_k_lo[kGdpWyChunkM][136];
    float s_sc[kGdpWyScFloats];
    float s_O[kGdpWyChunkB][17];
    union {
        struct {
            __half s_q_hi[kGdpWyChunkB][136];
            __half s_q_lo[kGdpWyChunkB][136];
            float s_v_f32[kGdpWyChunkM][16];
        } qv;
        struct {
            __half s_M_hi[kGdpWyChunkM][56];
            __half s_M_lo[kGdpWyChunkM][56];
        } m;
        struct {
            __half s_P_hi[kGdpWyChunkB][56];
            __half s_P_lo[kGdpWyChunkB][56];
        } p;
    } stage_a;
    union {
        struct {
            __half s_S_hi[16][136];
            __half s_S_lo[16][136];
        } st;
        struct {
            float s_work_f32[kGdpWyChunkM][17];
            float s_O_lo[kGdpWyChunkB][17];
            __half s_T_hi[16][56];
            __half s_T_lo[16][56];
        } p12;
        struct {
            __half s_VnewT_hi[16][56];
            __half s_VnewT_lo[16][56];
            float s_O_lo[kGdpWyChunkB][17];
        } p3;
    } stage_b;
};
static_assert(
    sizeof(Sm121GdpWyScanV16Ozaki2Smem) <= 48128,
    "Sm121GdpWyScanV16Ozaki2Smem must fit <= 48 KiB incl. 1 KiB driver SMEM for 2 CTAs/SM"
);

template <typename IdxT, typename CuT, typename CkptIdxT>
__global__ void __launch_bounds__(256, 2) sm121_gdp_wy_scan_v16_ozaki2_kernel(
    const __half* __restrict__ K_hi_in,
    const __half* __restrict__ K_lo_in,
    const float* __restrict__ V_f32_in,
    const __half* __restrict__ M_hi_in,
    const __half* __restrict__ M_lo_in,
    const __half* __restrict__ Q_hi_in,
    const __half* __restrict__ Q_lo_in,
    const __half* __restrict__ P_hi_in,
    const __half* __restrict__ P_lo_in,
    const float* __restrict__ SC_in,
    float* __restrict__ ssm_state,
    int64_t st_sp, int64_t st_sh, int64_t st_sv,
    float* __restrict__ tmp_ssm,
    const IdxT* __restrict__ state_indices,
    int64_t si_s,
    const bool* __restrict__ has_init_state,
    const CuT* __restrict__ cu_seqlens,
    uint16_t* __restrict__ out,
    int64_t out_st, int64_t out_sh,
    const int32_t* __restrict__ ckpt_offsets,
    const CkptIdxT* __restrict__ ckpt_slots,
    int64_t ckpt_ss,
    const int32_t* __restrict__ ckpt_indptr,
    int64_t num_ckpts,
    int32_t c0,
    int32_t nc,
    int32_t H
) {
    constexpr int kQk = 128;
    constexpr int kVd = 64;

    extern __shared__ uint8_t smem_raw[];
    Sm121GdpWyScanV16Ozaki2Smem& sm = *reinterpret_cast<Sm121GdpWyScanV16Ozaki2Smem*>(smem_raw);

    const int v_blk = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int seq = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int v0 = v_blk * 16;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int k_w0 = warp * 16;

    const int64_t bos = static_cast<int64_t>(cu_seqlens[seq]);
    const int64_t eos = static_cast<int64_t>(cu_seqlens[seq + 1]);
    const int64_t seq_len = eos - bos;
    const int64_t t_rel_base = static_cast<int64_t>(c0) * kGdpWyChunkB;
    if (t_rel_base >= seq_len) return;

    const int64_t rem_chunks = (seq_len - t_rel_base + kGdpWyChunkB - 1) / kGdpWyChunkB;
    const int seq_nc = static_cast<int>((rem_chunks < static_cast<int64_t>(nc)) ? rem_chunks : static_cast<int64_t>(nc));

    const int64_t state_slot = static_cast<int64_t>(state_indices[seq * si_s]);
    float* s_head_ptr = (state_slot >= 0)
        ? (ssm_state + state_slot * st_sp + static_cast<int64_t>(head) * st_sh)
        : (tmp_ssm + (static_cast<int64_t>(seq) * kGdpWyMaxHeads + head) * (kVd * kQk));
    const int64_t s_row_stride = (state_slot >= 0) ? st_sv : static_cast<int64_t>(kQk);
    const bool load_state = (c0 > 0) || ((state_slot >= 0) && (has_init_state == nullptr || has_init_state[seq]));

    float S_reg[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    if (load_state) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int kc = k_w0 + nt * 8 + tig * 2;
            const int vr = v0 + group;
            S_reg[nt][0] = s_head_ptr[static_cast<int64_t>(vr) * s_row_stride + kc + 0];
            S_reg[nt][1] = s_head_ptr[static_cast<int64_t>(vr) * s_row_stride + kc + 1];
            S_reg[nt][2] = s_head_ptr[static_cast<int64_t>(vr + 8) * s_row_stride + kc + 0];
            S_reg[nt][3] = s_head_ptr[static_cast<int64_t>(vr + 8) * s_row_stride + kc + 1];
        }
    }

    int64_t ckpt_cur = 0;
    int64_t ckpt_end = 0;
    if (ckpt_offsets != nullptr && ckpt_slots != nullptr) {
        if (ckpt_indptr != nullptr) {
            ckpt_cur = static_cast<int64_t>(ckpt_indptr[seq]);
            ckpt_end = static_cast<int64_t>(ckpt_indptr[seq + 1]);
        } else if (static_cast<int64_t>(seq) < num_ckpts) {
            ckpt_cur = static_cast<int64_t>(seq);
            ckpt_end = ckpt_cur + 1;
        }
    }
    while (ckpt_cur < ckpt_end && static_cast<int64_t>(ckpt_offsets[ckpt_cur]) <= t_rel_base) {
        ++ckpt_cur;
    }

    const size_t hc_base = (static_cast<size_t>(seq * H + head)) * static_cast<size_t>(nc);
    auto issue_klo_qv = [&](int c) {
        const size_t hc = hc_base + static_cast<size_t>(c);
        const __half* Klo_p = K_lo_in + hc * (kGdpWyChunkM * kQk);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int idx = tid + k * 256;
            gdp_cp_async_ca_16(&sm.s_k_lo[idx >> 4][(idx & 15) * 8], Klo_p + idx * 8);
        }
        gdp_cp_async_ca_16(&sm.stage_a.qv.s_q_hi[tid >> 4][(tid & 15) * 8], Q_hi_in + hc * (kGdpWyChunkB * kQk) + tid * 8);
        gdp_cp_async_ca_16(&sm.stage_a.qv.s_q_lo[tid >> 4][(tid & 15) * 8], Q_lo_in + hc * (kGdpWyChunkB * kQk) + tid * 8);
        if (tid < 192) {
            const int vr = tid >> 2;
            const int vu = tid & 3;
            gdp_cp_async_ca_16(&sm.stage_a.qv.s_v_f32[vr][vu * 4], V_f32_in + hc * (kGdpWyChunkM * kVd) + vr * kVd + v0 + vu * 4);
        }
        gdp_cp_commit();
    };

    auto issue_khi_sc = [&](int c) {
        const size_t hc = hc_base + static_cast<size_t>(c);
        const __half* Khi_p = K_hi_in + hc * (kGdpWyChunkM * kQk);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int idx = tid + k * 256;
            gdp_cp_async_ca_16(&sm.s_k_hi[idx >> 4][(idx & 15) * 8], Khi_p + idx * 8);
        }
        if (tid < 25) {
            gdp_cp_async_ca_16(&sm.s_sc[tid * 4], SC_in + hc * kGdpWyScFloats + tid * 4);
        }
        gdp_cp_commit();
    };

    auto issue_m = [&](int c) {
        const size_t hc = hc_base + static_cast<size_t>(c);
        const __half* Mhi_p = M_hi_in + hc * (kGdpWyChunkM * kGdpWyChunkM);
        const __half* Mlo_p = M_lo_in + hc * (kGdpWyChunkM * kGdpWyChunkM);
        gdp_cp_async_ca_16(&sm.stage_a.m.s_M_hi[tid / 6][(tid % 6) * 8], Mhi_p + tid * 8);
        gdp_cp_async_ca_16(&sm.stage_a.m.s_M_lo[tid / 6][(tid % 6) * 8], Mlo_p + tid * 8);
        if (tid < 32) {
            const int idx = 256 + tid;
            gdp_cp_async_ca_16(&sm.stage_a.m.s_M_hi[idx / 6][(idx % 6) * 8], Mhi_p + idx * 8);
            gdp_cp_async_ca_16(&sm.stage_a.m.s_M_lo[idx / 6][(idx % 6) * 8], Mlo_p + idx * 8);
        }
        gdp_cp_commit();
    };

    auto issue_p = [&](int c) {
        const size_t hc = hc_base + static_cast<size_t>(c);
        if (tid < 96) {
            const int r = tid / 6;
            const int u = tid - r * 6;
            gdp_cp_async_ca_16(&sm.stage_a.p.s_P_hi[r][u * 8], P_hi_in + hc * (kGdpWyChunkB * kGdpWyChunkM) + tid * 8);
            gdp_cp_async_ca_16(&sm.stage_a.p.s_P_lo[r][u * 8], P_lo_in + hc * (kGdpWyChunkB * kGdpWyChunkM) + tid * 8);
        }
        gdp_cp_commit();
    };

    issue_klo_qv(0);
    const bool out_pair_aligned =
        (((reinterpret_cast<uintptr_t>(out) & 3ULL) == 0ULL) && ((out_st & 1LL) == 0LL) && ((out_sh & 1LL) == 0LL));

    for (int c = 0; c < seq_nc; ++c) {
        const int64_t rel_start = t_rel_base + static_cast<int64_t>(c) * kGdpWyChunkB;
        const int B = static_cast<int>(
            (seq_len - rel_start < static_cast<int64_t>(kGdpWyChunkB))
                ? (seq_len - rel_start)
                : static_cast<int64_t>(kGdpWyChunkB)
        );
        const int64_t rel_end = rel_start + B;
        const int64_t t0 = bos + rel_start;

        issue_khi_sc(c);
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int kc = k_w0 + nt * 8 + tig * 2;
            __half2 h0, l0, h1, l1;
            gdp_split_f32x2_to_half2_hi_lo(S_reg[nt][0], S_reg[nt][1], h0, l0);
            gdp_split_f32x2_to_half2_hi_lo(S_reg[nt][2], S_reg[nt][3], h1, l1);
            *reinterpret_cast<__half2*>(&sm.stage_b.st.s_S_hi[group][kc]) = h0;
            *reinterpret_cast<__half2*>(&sm.stage_b.st.s_S_lo[group][kc]) = l0;
            *reinterpret_cast<__half2*>(&sm.stage_b.st.s_S_hi[group + 8][kc]) = h1;
            *reinterpret_cast<__half2*>(&sm.stage_b.st.s_S_lo[group + 8][kc]) = l1;
        }
        gdp_cp_wait<0>();
        __syncthreads();

        // Phase 1: all 8 warps active concurrently; p1_acc0/1 held in registers until Barrier 2
        // while Warps 0..2 preload their 8 V_f32 floats so stage_a.qv & stage_b.st die together!
        float p1_acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float p1_acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v_reg0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v_reg1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (warp < 3) {
            const int mi = warp;
            const int r0 = mi * 16 + group;
            const int r1 = r0 + 8;
            const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(sm.s_k_hi[r0]);
            const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(sm.s_k_hi[r1]);
            const uint32_t* sc0 = reinterpret_cast<const uint32_t*>(sm.stage_b.st.s_S_hi[group]);
            const uint32_t* sc1 = reinterpret_cast<const uint32_t*>(sm.stage_b.st.s_S_hi[8 + group]);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af[4] = {kr0[ks * 8 + tig], kr1[ks * 8 + tig], kr0[ks * 8 + 4 + tig], kr1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(p1_acc0, af, sc0[ks * 8 + tig], sc0[ks * 8 + 4 + tig]);
                gdp_mma_f16_m16n8k16(p1_acc1, af, sc1[ks * 8 + tig], sc1[ks * 8 + 4 + tig]);
            }
            const int vc0 = tig * 2;
            const int vc1 = vc0 + 8;
            v_reg0[0] = sm.stage_a.qv.s_v_f32[r0][vc0 + 0];
            v_reg0[1] = sm.stage_a.qv.s_v_f32[r0][vc0 + 1];
            v_reg0[2] = sm.stage_a.qv.s_v_f32[r1][vc0 + 0];
            v_reg0[3] = sm.stage_a.qv.s_v_f32[r1][vc0 + 1];
            v_reg1[0] = sm.stage_a.qv.s_v_f32[r0][vc1 + 0];
            v_reg1[1] = sm.stage_a.qv.s_v_f32[r0][vc1 + 1];
            v_reg1[2] = sm.stage_a.qv.s_v_f32[r1][vc1 + 0];
            v_reg1[3] = sm.stage_a.qv.s_v_f32[r1][vc1 + 1];
        } else if (warp == 3) {
            const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(sm.stage_a.qv.s_q_hi[group]);
            const uint32_t* qr1 = reinterpret_cast<const uint32_t*>(sm.stage_a.qv.s_q_hi[group + 8]);
            const uint32_t* sc0 = reinterpret_cast<const uint32_t*>(sm.stage_b.st.s_S_hi[group]);
            const uint32_t* sc1 = reinterpret_cast<const uint32_t*>(sm.stage_b.st.s_S_hi[8 + group]);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af[4] = {qr0[ks * 8 + tig], qr1[ks * 8 + tig], qr0[ks * 8 + 4 + tig], qr1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(p1_acc0, af, sc0[ks * 8 + tig], sc0[ks * 8 + 4 + tig]);
                gdp_mma_f16_m16n8k16(p1_acc1, af, sc1[ks * 8 + tig], sc1[ks * 8 + 4 + tig]);
            }
            const float g0 = sm.s_sc[group];
            const float g1 = sm.s_sc[group + 8];
            const int vc0 = tig * 2;
            const int vc1 = vc0 + 8;
            sm.s_O[group][vc0 + 0] = g0 * p1_acc0[0];
            sm.s_O[group][vc0 + 1] = g0 * p1_acc0[1];
            sm.s_O[group + 8][vc0 + 0] = g1 * p1_acc0[2];
            sm.s_O[group + 8][vc0 + 1] = g1 * p1_acc0[3];
            sm.s_O[group][vc1 + 0] = g0 * p1_acc1[0];
            sm.s_O[group][vc1 + 1] = g0 * p1_acc1[1];
            sm.s_O[group + 8][vc1 + 0] = g1 * p1_acc1[2];
            sm.s_O[group + 8][vc1 + 1] = g1 * p1_acc1[3];
        } else if (warp < 7) {
            const int mi = warp - 4;
            const int r0 = mi * 16 + group;
            const int r1 = r0 + 8;
            const uint32_t* kh0 = reinterpret_cast<const uint32_t*>(sm.s_k_hi[r0]);
            const uint32_t* kh1 = reinterpret_cast<const uint32_t*>(sm.s_k_hi[r1]);
            const uint32_t* kl0 = reinterpret_cast<const uint32_t*>(sm.s_k_lo[r0]);
            const uint32_t* kl1 = reinterpret_cast<const uint32_t*>(sm.s_k_lo[r1]);
            const uint32_t* sh0 = reinterpret_cast<const uint32_t*>(sm.stage_b.st.s_S_hi[group]);
            const uint32_t* sh1 = reinterpret_cast<const uint32_t*>(sm.stage_b.st.s_S_hi[8 + group]);
            const uint32_t* sl0 = reinterpret_cast<const uint32_t*>(sm.stage_b.st.s_S_lo[group]);
            const uint32_t* sl1 = reinterpret_cast<const uint32_t*>(sm.stage_b.st.s_S_lo[8 + group]);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af_h[4] = {kh0[ks * 8 + tig], kh1[ks * 8 + tig], kh0[ks * 8 + 4 + tig], kh1[ks * 8 + 4 + tig]};
                const uint32_t af_l[4] = {kl0[ks * 8 + tig], kl1[ks * 8 + tig], kl0[ks * 8 + 4 + tig], kl1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(p1_acc0, af_h, sl0[ks * 8 + tig], sl0[ks * 8 + 4 + tig]);
                gdp_mma_f16_m16n8k16(p1_acc1, af_h, sl1[ks * 8 + tig], sl1[ks * 8 + 4 + tig]);
                gdp_mma_f16_m16n8k16(p1_acc0, af_l, sh0[ks * 8 + tig], sh0[ks * 8 + 4 + tig]);
                gdp_mma_f16_m16n8k16(p1_acc1, af_l, sh1[ks * 8 + tig], sh1[ks * 8 + 4 + tig]);
            }
        } else {
            const uint32_t* qh0 = reinterpret_cast<const uint32_t*>(sm.stage_a.qv.s_q_hi[group]);
            const uint32_t* qh1 = reinterpret_cast<const uint32_t*>(sm.stage_a.qv.s_q_hi[group + 8]);
            const uint32_t* ql0 = reinterpret_cast<const uint32_t*>(sm.stage_a.qv.s_q_lo[group]);
            const uint32_t* ql1 = reinterpret_cast<const uint32_t*>(sm.stage_a.qv.s_q_lo[group + 8]);
            const uint32_t* sh0 = reinterpret_cast<const uint32_t*>(sm.stage_b.st.s_S_hi[group]);
            const uint32_t* sh1 = reinterpret_cast<const uint32_t*>(sm.stage_b.st.s_S_hi[8 + group]);
            const uint32_t* sl0 = reinterpret_cast<const uint32_t*>(sm.stage_b.st.s_S_lo[group]);
            const uint32_t* sl1 = reinterpret_cast<const uint32_t*>(sm.stage_b.st.s_S_lo[8 + group]);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af_h[4] = {qh0[ks * 8 + tig], qh1[ks * 8 + tig], qh0[ks * 8 + 4 + tig], qh1[ks * 8 + 4 + tig]};
                const uint32_t af_l[4] = {ql0[ks * 8 + tig], ql1[ks * 8 + tig], ql0[ks * 8 + 4 + tig], ql1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(p1_acc0, af_h, sl0[ks * 8 + tig], sl0[ks * 8 + 4 + tig]);
                gdp_mma_f16_m16n8k16(p1_acc1, af_h, sl1[ks * 8 + tig], sl1[ks * 8 + 4 + tig]);
                gdp_mma_f16_m16n8k16(p1_acc0, af_l, sh0[ks * 8 + tig], sh0[ks * 8 + 4 + tig]);
                gdp_mma_f16_m16n8k16(p1_acc1, af_l, sh1[ks * 8 + tig], sh1[ks * 8 + 4 + tig]);
            }
        }
        __syncthreads();

        // stage_a.qv & stage_b.st are dead -> asynchronously DMA M_hi/lo (9 KiB) into stage_a.m
        // while Warps 4..7 commit p12.{s_work_f32, s_O_lo} and Warps 0..3 split T_hi/lo!
        issue_m(c);
        if (warp >= 4 && warp < 7) {
            const int mi = warp - 4;
            const int r0 = mi * 16 + group;
            const int r1 = r0 + 8;
            const int vc0 = tig * 2;
            const int vc1 = vc0 + 8;
            sm.stage_b.p12.s_work_f32[r0][vc0 + 0] = kGdpOzakiInvScale * p1_acc0[0];
            sm.stage_b.p12.s_work_f32[r0][vc0 + 1] = kGdpOzakiInvScale * p1_acc0[1];
            sm.stage_b.p12.s_work_f32[r1][vc0 + 0] = kGdpOzakiInvScale * p1_acc0[2];
            sm.stage_b.p12.s_work_f32[r1][vc0 + 1] = kGdpOzakiInvScale * p1_acc0[3];
            sm.stage_b.p12.s_work_f32[r0][vc1 + 0] = kGdpOzakiInvScale * p1_acc1[0];
            sm.stage_b.p12.s_work_f32[r0][vc1 + 1] = kGdpOzakiInvScale * p1_acc1[1];
            sm.stage_b.p12.s_work_f32[r1][vc1 + 0] = kGdpOzakiInvScale * p1_acc1[2];
            sm.stage_b.p12.s_work_f32[r1][vc1 + 1] = kGdpOzakiInvScale * p1_acc1[3];
        } else if (warp == 7) {
            const float g0 = sm.s_sc[group] * kGdpOzakiInvScale;
            const float g1 = sm.s_sc[group + 8] * kGdpOzakiInvScale;
            const int vc0 = tig * 2;
            const int vc1 = vc0 + 8;
            sm.stage_b.p12.s_O_lo[group][vc0 + 0] = g0 * p1_acc0[0];
            sm.stage_b.p12.s_O_lo[group][vc0 + 1] = g0 * p1_acc0[1];
            sm.stage_b.p12.s_O_lo[group + 8][vc0 + 0] = g1 * p1_acc0[2];
            sm.stage_b.p12.s_O_lo[group + 8][vc0 + 1] = g1 * p1_acc0[3];
            sm.stage_b.p12.s_O_lo[group][vc1 + 0] = g0 * p1_acc1[0];
            sm.stage_b.p12.s_O_lo[group][vc1 + 1] = g0 * p1_acc1[1];
            sm.stage_b.p12.s_O_lo[group + 8][vc1 + 0] = g1 * p1_acc1[2];
            sm.stage_b.p12.s_O_lo[group + 8][vc1 + 1] = g1 * p1_acc1[3];
        }
        __syncthreads();

        if (warp < 3) {
            const int mi = warp;
            const int r0 = mi * 16 + group;
            const int r1 = r0 + 8;
            const float sc_w0 = sm.s_sc[32 + r0];
            const float sc_w1 = sm.s_sc[32 + r1];
            auto store_t_oz2 = [&](int vc0, const float (&vr)[4], const float (&a)[4]) {
                const float t00 = vr[0] - sc_w0 * (a[0] + sm.stage_b.p12.s_work_f32[r0][vc0 + 0]);
                const float t01 = vr[1] - sc_w0 * (a[1] + sm.stage_b.p12.s_work_f32[r0][vc0 + 1]);
                const float t10 = vr[2] - sc_w1 * (a[2] + sm.stage_b.p12.s_work_f32[r1][vc0 + 0]);
                const float t11 = vr[3] - sc_w1 * (a[3] + sm.stage_b.p12.s_work_f32[r1][vc0 + 1]);
                gdp_split_f32_to_fp16_hi_lo(t00, sm.stage_b.p12.s_T_hi[vc0 + 0][r0], sm.stage_b.p12.s_T_lo[vc0 + 0][r0]);
                gdp_split_f32_to_fp16_hi_lo(t01, sm.stage_b.p12.s_T_hi[vc0 + 1][r0], sm.stage_b.p12.s_T_lo[vc0 + 1][r0]);
                gdp_split_f32_to_fp16_hi_lo(t10, sm.stage_b.p12.s_T_hi[vc0 + 0][r1], sm.stage_b.p12.s_T_lo[vc0 + 0][r1]);
                gdp_split_f32_to_fp16_hi_lo(t11, sm.stage_b.p12.s_T_hi[vc0 + 1][r1], sm.stage_b.p12.s_T_lo[vc0 + 1][r1]);
            };
            store_t_oz2(tig * 2, v_reg0, p1_acc0);
            store_t_oz2(8 + tig * 2, v_reg1, p1_acc1);
        } else if (warp == 3) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = lane + i * 32;
                const int r = idx >> 4;
                const int vc = idx & 15;
                sm.s_O[r][vc] += sm.stage_b.p12.s_O_lo[r][vc];
            }
        }
        gdp_cp_wait<0>();
        __syncthreads();

        // Phase 2: All 8 warps active via tile-level split preserving Wave 6C's exact single-acc order!
        //   Warps 0..1: mi=0..1 hi (vn=0,1 -> 6 MMAs)
        //   Warps 2..3: mi=2, vn=warp-2 hi (3 MMAs) + lo (6 MMAs) -> 9 MMAs
        //   Warps 4..7: mi=(warp-4)>>1, vn=(warp-4)&1 lo (6 MMAs)
        float p2_acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float p2_acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (warp < 2) {
            const int mi = warp;
            const int r0 = mi * 16 + group;
            const int r1 = r0 + 8;
            const uint32_t* mr0 = reinterpret_cast<const uint32_t*>(sm.stage_a.m.s_M_hi[r0]);
            const uint32_t* mr1 = reinterpret_cast<const uint32_t*>(sm.stage_a.m.s_M_hi[r1]);
            const uint32_t* tc0 = reinterpret_cast<const uint32_t*>(sm.stage_b.p12.s_T_hi[group]);
            const uint32_t* tc1 = reinterpret_cast<const uint32_t*>(sm.stage_b.p12.s_T_hi[8 + group]);
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                const uint32_t af[4] = {mr0[ks * 8 + tig], mr1[ks * 8 + tig], mr0[ks * 8 + 4 + tig], mr1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(p2_acc0, af, tc0[ks * 8 + tig], tc0[ks * 8 + 4 + tig]);
                gdp_mma_f16_m16n8k16(p2_acc1, af, tc1[ks * 8 + tig], tc1[ks * 8 + 4 + tig]);
            }
        } else if (warp < 4) {
            const int vn = warp - 2;
            const int r0 = 32 + group;
            const int r1 = 40 + group;
            const uint32_t* mh0 = reinterpret_cast<const uint32_t*>(sm.stage_a.m.s_M_hi[r0]);
            const uint32_t* mh1 = reinterpret_cast<const uint32_t*>(sm.stage_a.m.s_M_hi[r1]);
            const uint32_t* ml0 = reinterpret_cast<const uint32_t*>(sm.stage_a.m.s_M_lo[r0]);
            const uint32_t* ml1 = reinterpret_cast<const uint32_t*>(sm.stage_a.m.s_M_lo[r1]);
            const uint32_t* th = reinterpret_cast<const uint32_t*>(sm.stage_b.p12.s_T_hi[vn * 8 + group]);
            const uint32_t* tl = reinterpret_cast<const uint32_t*>(sm.stage_b.p12.s_T_lo[vn * 8 + group]);
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                const uint32_t af_h[4] = {mh0[ks * 8 + tig], mh1[ks * 8 + tig], mh0[ks * 8 + 4 + tig], mh1[ks * 8 + 4 + tig]};
                const uint32_t af_l[4] = {ml0[ks * 8 + tig], ml1[ks * 8 + tig], ml0[ks * 8 + 4 + tig], ml1[ks * 8 + 4 + tig]};
                const uint32_t bh0 = th[ks * 8 + tig];
                const uint32_t bh1 = th[ks * 8 + 4 + tig];
                const uint32_t bl0 = tl[ks * 8 + tig];
                const uint32_t bl1 = tl[ks * 8 + 4 + tig];
                gdp_mma_f16_m16n8k16(p2_acc0, af_h, bh0, bh1);
                gdp_mma_f16_m16n8k16(p2_acc1, af_h, bl0, bl1);
                gdp_mma_f16_m16n8k16(p2_acc1, af_l, bh0, bh1);
            }
            const int vc = vn * 8 + tig * 2;
            sm.stage_b.p12.s_work_f32[r0][vc + 0] = kGdpOzakiInvScale * p2_acc1[0];
            sm.stage_b.p12.s_work_f32[r0][vc + 1] = kGdpOzakiInvScale * p2_acc1[1];
            sm.stage_b.p12.s_work_f32[r1][vc + 0] = kGdpOzakiInvScale * p2_acc1[2];
            sm.stage_b.p12.s_work_f32[r1][vc + 1] = kGdpOzakiInvScale * p2_acc1[3];
        } else {
            const int mi = (warp - 4) >> 1;
            const int vn = (warp - 4) & 1;
            const int r0 = mi * 16 + group;
            const int r1 = r0 + 8;
            const uint32_t* mh0 = reinterpret_cast<const uint32_t*>(sm.stage_a.m.s_M_hi[r0]);
            const uint32_t* mh1 = reinterpret_cast<const uint32_t*>(sm.stage_a.m.s_M_hi[r1]);
            const uint32_t* ml0 = reinterpret_cast<const uint32_t*>(sm.stage_a.m.s_M_lo[r0]);
            const uint32_t* ml1 = reinterpret_cast<const uint32_t*>(sm.stage_a.m.s_M_lo[r1]);
            const uint32_t* th = reinterpret_cast<const uint32_t*>(sm.stage_b.p12.s_T_hi[vn * 8 + group]);
            const uint32_t* tl = reinterpret_cast<const uint32_t*>(sm.stage_b.p12.s_T_lo[vn * 8 + group]);
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                const uint32_t af_h[4] = {mh0[ks * 8 + tig], mh1[ks * 8 + tig], mh0[ks * 8 + 4 + tig], mh1[ks * 8 + 4 + tig]};
                const uint32_t af_l[4] = {ml0[ks * 8 + tig], ml1[ks * 8 + tig], ml0[ks * 8 + 4 + tig], ml1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(p2_acc0, af_h, tl[ks * 8 + tig], tl[ks * 8 + 4 + tig]);
                gdp_mma_f16_m16n8k16(p2_acc0, af_l, th[ks * 8 + tig], th[ks * 8 + 4 + tig]);
            }
            const int vc = vn * 8 + tig * 2;
            sm.stage_b.p12.s_work_f32[r0][vc + 0] = kGdpOzakiInvScale * p2_acc0[0];
            sm.stage_b.p12.s_work_f32[r0][vc + 1] = kGdpOzakiInvScale * p2_acc0[1];
            sm.stage_b.p12.s_work_f32[r1][vc + 0] = kGdpOzakiInvScale * p2_acc0[2];
            sm.stage_b.p12.s_work_f32[r1][vc + 1] = kGdpOzakiInvScale * p2_acc0[3];
        }
        __syncthreads();

        // stage_a.m is dead -> asynchronously DMA P_hi/lo (3 KiB) into stage_a.p while combining Vnew!
        issue_p(c);
        if (warp < 2) {
            const int mi = warp;
            const int r0 = mi * 16 + group;
            const int r1 = r0 + 8;
            const int vc0 = tig * 2;
            const int vc1 = 8 + tig * 2;
            p2_acc0[0] += sm.stage_b.p12.s_work_f32[r0][vc0 + 0];
            p2_acc0[1] += sm.stage_b.p12.s_work_f32[r0][vc0 + 1];
            p2_acc0[2] += sm.stage_b.p12.s_work_f32[r1][vc0 + 0];
            p2_acc0[3] += sm.stage_b.p12.s_work_f32[r1][vc0 + 1];
            p2_acc1[0] += sm.stage_b.p12.s_work_f32[r0][vc1 + 0];
            p2_acc1[1] += sm.stage_b.p12.s_work_f32[r0][vc1 + 1];
            p2_acc1[2] += sm.stage_b.p12.s_work_f32[r1][vc1 + 0];
            p2_acc1[3] += sm.stage_b.p12.s_work_f32[r1][vc1 + 1];
        } else if (warp < 4) {
            const int vn = warp - 2;
            const int r0 = 32 + group;
            const int r1 = 40 + group;
            const int vc = vn * 8 + tig * 2;
            p2_acc0[0] += sm.stage_b.p12.s_work_f32[r0][vc + 0];
            p2_acc0[1] += sm.stage_b.p12.s_work_f32[r0][vc + 1];
            p2_acc0[2] += sm.stage_b.p12.s_work_f32[r1][vc + 0];
            p2_acc0[3] += sm.stage_b.p12.s_work_f32[r1][vc + 1];
        }
        __syncthreads();

        if (warp < 2) {
            const int mi = warp;
            const int r0 = mi * 16 + group;
            const int r1 = r0 + 8;
            const int vc0 = tig * 2;
            const int vc1 = 8 + tig * 2;
            gdp_split_f32_to_fp16_hi_lo(p2_acc0[0], sm.stage_b.p3.s_VnewT_hi[vc0 + 0][r0], sm.stage_b.p3.s_VnewT_lo[vc0 + 0][r0]);
            gdp_split_f32_to_fp16_hi_lo(p2_acc0[1], sm.stage_b.p3.s_VnewT_hi[vc0 + 1][r0], sm.stage_b.p3.s_VnewT_lo[vc0 + 1][r0]);
            gdp_split_f32_to_fp16_hi_lo(p2_acc0[2], sm.stage_b.p3.s_VnewT_hi[vc0 + 0][r1], sm.stage_b.p3.s_VnewT_lo[vc0 + 0][r1]);
            gdp_split_f32_to_fp16_hi_lo(p2_acc0[3], sm.stage_b.p3.s_VnewT_hi[vc0 + 1][r1], sm.stage_b.p3.s_VnewT_lo[vc0 + 1][r1]);
            gdp_split_f32_to_fp16_hi_lo(p2_acc1[0], sm.stage_b.p3.s_VnewT_hi[vc1 + 0][r0], sm.stage_b.p3.s_VnewT_lo[vc1 + 0][r0]);
            gdp_split_f32_to_fp16_hi_lo(p2_acc1[1], sm.stage_b.p3.s_VnewT_hi[vc1 + 1][r0], sm.stage_b.p3.s_VnewT_lo[vc1 + 1][r0]);
            gdp_split_f32_to_fp16_hi_lo(p2_acc1[2], sm.stage_b.p3.s_VnewT_hi[vc1 + 0][r1], sm.stage_b.p3.s_VnewT_lo[vc1 + 0][r1]);
            gdp_split_f32_to_fp16_hi_lo(p2_acc1[3], sm.stage_b.p3.s_VnewT_hi[vc1 + 1][r1], sm.stage_b.p3.s_VnewT_lo[vc1 + 1][r1]);
        } else if (warp < 4) {
            const int vn = warp - 2;
            const int r0 = 32 + group;
            const int r1 = 40 + group;
            const int vc = vn * 8 + tig * 2;
            gdp_split_f32_to_fp16_hi_lo(p2_acc0[0], sm.stage_b.p3.s_VnewT_hi[vc + 0][r0], sm.stage_b.p3.s_VnewT_lo[vc + 0][r0]);
            gdp_split_f32_to_fp16_hi_lo(p2_acc0[1], sm.stage_b.p3.s_VnewT_hi[vc + 1][r0], sm.stage_b.p3.s_VnewT_lo[vc + 1][r0]);
            gdp_split_f32_to_fp16_hi_lo(p2_acc0[2], sm.stage_b.p3.s_VnewT_hi[vc + 0][r1], sm.stage_b.p3.s_VnewT_lo[vc + 0][r1]);
            gdp_split_f32_to_fp16_hi_lo(p2_acc0[3], sm.stage_b.p3.s_VnewT_hi[vc + 1][r1], sm.stage_b.p3.s_VnewT_lo[vc + 1][r1]);
        }
        gdp_cp_wait<0>();
        __syncthreads();

        // Phase 3: Exact Wave 6C single-accumulator order (0-bit-diff!)
        if (warp < 2) {
            const int nj = warp;
            const int vc0 = nj * 8 + tig * 2;
            float acc[4] = {sm.s_O[group][vc0], sm.s_O[group][vc0 + 1], sm.s_O[group + 8][vc0], sm.s_O[group + 8][vc0 + 1]};
            const uint32_t* pr0 = reinterpret_cast<const uint32_t*>(sm.stage_a.p.s_P_hi[group]);
            const uint32_t* pr1 = reinterpret_cast<const uint32_t*>(sm.stage_a.p.s_P_hi[group + 8]);
            const uint32_t* vnt = reinterpret_cast<const uint32_t*>(sm.stage_b.p3.s_VnewT_hi[nj * 8 + group]);
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                const uint32_t af[4] = {pr0[ks * 8 + tig], pr1[ks * 8 + tig], pr0[ks * 8 + 4 + tig], pr1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(acc, af, vnt[ks * 8 + tig], vnt[ks * 8 + 4 + tig]);
            }
            sm.s_O[group][vc0 + 0] = acc[0];
            sm.s_O[group][vc0 + 1] = acc[1];
            sm.s_O[group + 8][vc0 + 0] = acc[2];
            sm.s_O[group + 8][vc0 + 1] = acc[3];
        } else if (warp < 4) {
            const int nj = warp - 2;
            const int vc0 = nj * 8 + tig * 2;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t* ph0 = reinterpret_cast<const uint32_t*>(sm.stage_a.p.s_P_hi[group]);
            const uint32_t* ph1 = reinterpret_cast<const uint32_t*>(sm.stage_a.p.s_P_hi[group + 8]);
            const uint32_t* pl0 = reinterpret_cast<const uint32_t*>(sm.stage_a.p.s_P_lo[group]);
            const uint32_t* pl1 = reinterpret_cast<const uint32_t*>(sm.stage_a.p.s_P_lo[group + 8]);
            const uint32_t* vnh = reinterpret_cast<const uint32_t*>(sm.stage_b.p3.s_VnewT_hi[nj * 8 + group]);
            const uint32_t* vnl = reinterpret_cast<const uint32_t*>(sm.stage_b.p3.s_VnewT_lo[nj * 8 + group]);
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                const uint32_t af_h[4] = {ph0[ks * 8 + tig], ph1[ks * 8 + tig], ph0[ks * 8 + 4 + tig], ph1[ks * 8 + 4 + tig]};
                const uint32_t af_l[4] = {pl0[ks * 8 + tig], pl1[ks * 8 + tig], pl0[ks * 8 + 4 + tig], pl1[ks * 8 + 4 + tig]};
                gdp_mma_f16_m16n8k16(acc, af_h, vnl[ks * 8 + tig], vnl[ks * 8 + 4 + tig]);
                gdp_mma_f16_m16n8k16(acc, af_l, vnh[ks * 8 + tig], vnh[ks * 8 + 4 + tig]);
            }
            sm.stage_b.p3.s_O_lo[group][vc0 + 0] = kGdpOzakiInvScale * acc[0];
            sm.stage_b.p3.s_O_lo[group][vc0 + 1] = kGdpOzakiInvScale * acc[1];
            sm.stage_b.p3.s_O_lo[group + 8][vc0 + 0] = kGdpOzakiInvScale * acc[2];
            sm.stage_b.p3.s_O_lo[group + 8][vc0 + 1] = kGdpOzakiInvScale * acc[3];
        }
        __syncthreads();

        if (warp < 2) {
            const int nj = warp;
            const int vc0 = nj * 8 + tig * 2;
            if (group < B) {
                uint16_t* dst = out + (t0 + group) * out_st + static_cast<int64_t>(head) * out_sh + v0 + vc0;
                const uint16_t u0 = f32_to_bf16_u16(sm.s_O[group][vc0 + 0] + sm.stage_b.p3.s_O_lo[group][vc0 + 0]);
                const uint16_t u1 = f32_to_bf16_u16(sm.s_O[group][vc0 + 1] + sm.stage_b.p3.s_O_lo[group][vc0 + 1]);
                if (out_pair_aligned) {
                    *reinterpret_cast<uint32_t*>(dst) = static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
                } else {
                    dst[0] = u0;
                    dst[1] = u1;
                }
            }
            if (group + 8 < B) {
                uint16_t* dst = out + (t0 + group + 8) * out_st + static_cast<int64_t>(head) * out_sh + v0 + vc0;
                const uint16_t u2 = f32_to_bf16_u16(sm.s_O[group + 8][vc0 + 0] + sm.stage_b.p3.s_O_lo[group + 8][vc0 + 0]);
                const uint16_t u3 = f32_to_bf16_u16(sm.s_O[group + 8][vc0 + 1] + sm.stage_b.p3.s_O_lo[group + 8][vc0 + 1]);
                if (out_pair_aligned) {
                    *reinterpret_cast<uint32_t*>(dst) = static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16);
                } else {
                    dst[0] = u2;
                    dst[1] = u3;
                }
            }
        }

        // Handle rare non-16-aligned mid-chunk checkpoint offsets before S_reg advances to chunk end.
        while (ckpt_cur < ckpt_end && static_cast<int64_t>(ckpt_offsets[ckpt_cur]) < rel_end) {
            const int64_t off = static_cast<int64_t>(ckpt_offsets[ckpt_cur]);
            if (off > rel_start) {
                const int64_t c_slot = static_cast<int64_t>(ckpt_slots[ckpt_cur * ckpt_ss]);
                if (c_slot >= 0) {
                    const int b_ck = static_cast<int>((off - rel_start) - 1);
                    const int m_lim = 3 * b_ck + 3;
                    const float g_ck = sm.s_sc[b_ck];
                    const float G_ck = sm.s_sc[84 + b_ck];
                    float C_reg[2][4];
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        C_reg[nt][0] = g_ck * S_reg[nt][0];
                        C_reg[nt][1] = g_ck * S_reg[nt][1];
                        C_reg[nt][2] = g_ck * S_reg[nt][2];
                        C_reg[nt][3] = g_ck * S_reg[nt][3];
                    }
                    #pragma unroll 1
                    for (int m = 0; m < m_lim; ++m) {
                        const float w_m = expf(G_ck - sm.s_sc[84 + (m / 3)]);
                        const float u0 = (__half2float(sm.stage_b.p3.s_VnewT_hi[group][m]) + kGdpOzakiInvScale * __half2float(sm.stage_b.p3.s_VnewT_lo[group][m])) * w_m;
                        const float u1 = (__half2float(sm.stage_b.p3.s_VnewT_hi[group + 8][m]) + kGdpOzakiInvScale * __half2float(sm.stage_b.p3.s_VnewT_lo[group + 8][m])) * w_m;
                        #pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const int kc = k_w0 + nt * 8 + tig * 2;
                            const float k0 = __half2float(sm.s_k_hi[m][kc + 0]) + kGdpOzakiInvScale * __half2float(sm.s_k_lo[m][kc + 0]);
                            const float k1 = __half2float(sm.s_k_hi[m][kc + 1]) + kGdpOzakiInvScale * __half2float(sm.s_k_lo[m][kc + 1]);
                            C_reg[nt][0] = fmaf(u0, k0, C_reg[nt][0]);
                            C_reg[nt][1] = fmaf(u0, k1, C_reg[nt][1]);
                            C_reg[nt][2] = fmaf(u1, k0, C_reg[nt][2]);
                            C_reg[nt][3] = fmaf(u1, k1, C_reg[nt][3]);
                        }
                    }
                    float* c_dst = ssm_state + c_slot * st_sp + static_cast<int64_t>(head) * st_sh;
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int kc = k_w0 + nt * 8 + tig * 2;
                        const int vr = v0 + group;
                        c_dst[static_cast<int64_t>(vr) * st_sv + kc + 0] = C_reg[nt][0];
                        c_dst[static_cast<int64_t>(vr) * st_sv + kc + 1] = C_reg[nt][1];
                        c_dst[static_cast<int64_t>(vr + 8) * st_sv + kc + 0] = C_reg[nt][2];
                        c_dst[static_cast<int64_t>(vr + 8) * st_sv + kc + 1] = C_reg[nt][3];
                    }
                }
            }
            ++ckpt_cur;
        }

        // Pre-load each thread's 12 packed __half2 k_lo registers and immediately issue
        // issue_klo_qv(c + 1) so 23 KiB (K_lo + Q_hi + Q_lo + V_f32) DMA overlaps 100% of Phase 4!
        __half2 klo_p0[3][2];
        __half2 klo_p1[3][2];
        #pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            const int i0 = ks * 16 + tig * 2;
            const int i1 = i0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int kcol = k_w0 + nt * 8 + group;
                klo_p0[ks][nt] = __halves2half2(sm.s_k_lo[i0][kcol], sm.s_k_lo[i0 + 1][kcol]);
                klo_p1[ks][nt] = __halves2half2(sm.s_k_lo[i1][kcol], sm.s_k_lo[i1 + 1][kcol]);
            }
        }
        __syncthreads();
        if (c + 1 < seq_nc) {
            issue_klo_qv(c + 1);
        }

        // Phase 4: All 8 warps advance S_reg via nt=0,1-interleaved 3-MMA Ozaki-2 (0-bit-diff vs Wave 6C)
        const float cdec = sm.s_sc[80];
        float S_lo_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            S_reg[nt][0] *= cdec;
            S_reg[nt][1] *= cdec;
            S_reg[nt][2] *= cdec;
            S_reg[nt][3] *= cdec;
        }
        #pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            const int i0 = ks * 16 + tig * 2;
            const int i1 = i0 + 8;
            const float sc00 = sm.s_sc[16 + (i0 / 3)];
            const float sc01 = sm.s_sc[16 + ((i0 + 1) / 3)];
            const float sc10 = sm.s_sc[16 + (i1 / 3)];
            const float sc11 = sm.s_sc[16 + ((i1 + 1) / 3)];
            const uint32_t* vh0 = reinterpret_cast<const uint32_t*>(sm.stage_b.p3.s_VnewT_hi[group]);
            const uint32_t* vh1 = reinterpret_cast<const uint32_t*>(sm.stage_b.p3.s_VnewT_hi[group + 8]);
            const uint32_t* vl0 = reinterpret_cast<const uint32_t*>(sm.stage_b.p3.s_VnewT_lo[group]);
            const uint32_t* vl1 = reinterpret_cast<const uint32_t*>(sm.stage_b.p3.s_VnewT_lo[group + 8]);
            const uint32_t af_h[4] = {vh0[ks * 8 + tig], vh1[ks * 8 + tig], vh0[ks * 8 + 4 + tig], vh1[ks * 8 + 4 + tig]};
            const uint32_t af_l[4] = {vl0[ks * 8 + tig], vl1[ks * 8 + tig], vl0[ks * 8 + 4 + tig], vl1[ks * 8 + 4 + tig]};
            uint32_t bh0[2];
            uint32_t bh1[2];
            uint32_t bl0[2];
            uint32_t bl1[2];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int kcol = k_w0 + nt * 8 + group;
                const float2 klf0 = __half22float2(klo_p0[ks][nt]);
                const float2 klf1 = __half22float2(klo_p1[ks][nt]);
                const float kf00 = (__half2float(sm.s_k_hi[i0][kcol]) + kGdpOzakiInvScale * klf0.x) * sc00;
                const float kf01 = (__half2float(sm.s_k_hi[i0 + 1][kcol]) + kGdpOzakiInvScale * klf0.y) * sc01;
                const float kf10 = (__half2float(sm.s_k_hi[i1][kcol]) + kGdpOzakiInvScale * klf1.x) * sc10;
                const float kf11 = (__half2float(sm.s_k_hi[i1 + 1][kcol]) + kGdpOzakiInvScale * klf1.y) * sc11;
                __half2 h2_0, l2_0, h2_1, l2_1;
                gdp_split_f32x2_to_half2_hi_lo(kf00, kf01, h2_0, l2_0);
                gdp_split_f32x2_to_half2_hi_lo(kf10, kf11, h2_1, l2_1);
                bh0[nt] = gdp_half2_to_u32(h2_0);
                bh1[nt] = gdp_half2_to_u32(h2_1);
                bl0[nt] = gdp_half2_to_u32(l2_0);
                bl1[nt] = gdp_half2_to_u32(l2_1);
            }
            gdp_mma_f16_m16n8k16(S_reg[0], af_h, bh0[0], bh1[0]);
            gdp_mma_f16_m16n8k16(S_reg[1], af_h, bh0[1], bh1[1]);
            gdp_mma_f16_m16n8k16(S_lo_acc[0], af_h, bl0[0], bl1[0]);
            gdp_mma_f16_m16n8k16(S_lo_acc[1], af_h, bl0[1], bl1[1]);
            gdp_mma_f16_m16n8k16(S_lo_acc[0], af_l, bh0[0], bh1[0]);
            gdp_mma_f16_m16n8k16(S_lo_acc[1], af_l, bh0[1], bh1[1]);
        }
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            S_reg[nt][0] = fmaf(kGdpOzakiInvScale, S_lo_acc[nt][0], S_reg[nt][0]);
            S_reg[nt][1] = fmaf(kGdpOzakiInvScale, S_lo_acc[nt][1], S_reg[nt][1]);
            S_reg[nt][2] = fmaf(kGdpOzakiInvScale, S_lo_acc[nt][2], S_reg[nt][2]);
            S_reg[nt][3] = fmaf(kGdpOzakiInvScale, S_lo_acc[nt][3], S_reg[nt][3]);
        }

        while (ckpt_cur < ckpt_end && static_cast<int64_t>(ckpt_offsets[ckpt_cur]) == rel_end) {
            const int64_t c_slot = static_cast<int64_t>(ckpt_slots[ckpt_cur * ckpt_ss]);
            if (c_slot >= 0) {
                float* c_dst = ssm_state + c_slot * st_sp + static_cast<int64_t>(head) * st_sh;
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int kc = k_w0 + nt * 8 + tig * 2;
                    const int vr = v0 + group;
                    c_dst[static_cast<int64_t>(vr) * st_sv + kc + 0] = S_reg[nt][0];
                    c_dst[static_cast<int64_t>(vr) * st_sv + kc + 1] = S_reg[nt][1];
                    c_dst[static_cast<int64_t>(vr + 8) * st_sv + kc + 0] = S_reg[nt][2];
                    c_dst[static_cast<int64_t>(vr + 8) * st_sv + kc + 1] = S_reg[nt][3];
                }
            }
            ++ckpt_cur;
        }
        __syncthreads();
    }

    if (state_slot >= 0 || (t_rel_base + static_cast<int64_t>(seq_nc) * kGdpWyChunkB < seq_len)) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int kc = k_w0 + nt * 8 + tig * 2;
            const int vr = v0 + group;
            s_head_ptr[static_cast<int64_t>(vr) * s_row_stride + kc + 0] = S_reg[nt][0];
            s_head_ptr[static_cast<int64_t>(vr) * s_row_stride + kc + 1] = S_reg[nt][1];
            s_head_ptr[static_cast<int64_t>(vr + 8) * s_row_stride + kc + 0] = S_reg[nt][2];
            s_head_ptr[static_cast<int64_t>(vr + 8) * s_row_stride + kc + 1] = S_reg[nt][3];
        }
    }
}

struct DeviceGdpWyWorkspace {
    int device_idx = -1;
    torch::Tensor scratch_u8;
    torch::Tensor tmp_ssm_f32;
    size_t off_K = 0;
    size_t off_V = 0;
    size_t off_M16 = 0;
    size_t off_Q = 0;
    size_t off_P = 0;
    size_t off_SC = 0;

    void ensure(int dev) {
        if (device_idx == dev && scratch_u8.defined()) return;
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~static_cast<size_t>(255ULL); };
        const size_t nhc = static_cast<size_t>(kGdpWyAllocHeadChunks);
        size_t total = 0;
        off_K = total;
        total += align256(nhc * kGdpWyChunkM * 128ULL * sizeof(__half));
        off_V = total;
        total += align256(nhc * kGdpWyChunkM * 64ULL * sizeof(__half));
        off_M16 = total;
        total += align256(nhc * kGdpWyChunkM * kGdpWyChunkM * sizeof(__half));
        off_Q = total;
        total += align256(nhc * kGdpWyChunkB * 128ULL * sizeof(__half));
        off_P = total;
        total += align256(nhc * kGdpWyChunkB * kGdpWyChunkM * sizeof(__half));
        off_SC = total;
        total += align256(nhc * kGdpWyScFloats * sizeof(float));

        const auto u8_opts = torch::TensorOptions().device(torch::kCUDA, dev).dtype(torch::kUInt8);
        const auto f32_opts = torch::TensorOptions().device(torch::kCUDA, dev).dtype(torch::kFloat32);
        scratch_u8 = torch::empty({static_cast<int64_t>(total)}, u8_opts);
        tmp_ssm_f32 = torch::empty({kGdpWyMaxSeqs, kGdpWyMaxHeads, 64, 128}, f32_opts);
        device_idx = dev;
    }
};

DeviceGdpWyWorkspace& get_gdp_wy_workspace(int dev) {
    static std::mutex mu;
    static DeviceGdpWyWorkspace workspaces[16];
    TORCH_CHECK(dev >= 0 && dev < 16, "Unsupported CUDA device index: ", dev);
    DeviceGdpWyWorkspace& ws = workspaces[dev];
    if (ws.device_idx != dev || !ws.scratch_u8.defined()) {
        std::lock_guard<std::mutex> lock(mu);
        ws.ensure(dev);
    }
    return ws;
}

bool gdp_wy_prefill_enabled() noexcept {
    const char* e = std::getenv("SPARK_M5_GDP_WY_PREFILL");
    return !(e != nullptr && (e[0] == '0' || e[0] == 'f' || e[0] == 'F'));
}

bool gdp_wy_ozaki2_enabled() noexcept {
    const char* e = std::getenv("SPARK_M5_GDP_WY_OZAKI2");
    return !(e != nullptr && (e[0] == '0' || e[0] == 'f' || e[0] == 'F'));
}

int64_t gdp_wy_min_tokens() noexcept {
    const char* e = std::getenv("SPARK_M5_GDP_WY_MIN_TOKENS");
    if (e == nullptr || e[0] == '\0') return 256;
    const long v = std::strtol(e, nullptr, 10);
    return (v >= 16) ? static_cast<int64_t>(v) : 16;
}

void gdp_prefill_in_pool_op(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor decay,
    torch::Tensor beta_logits,
    torch::Tensor a_log,
    torch::Tensor dt_bias,
    torch::Tensor ssm_state,
    torch::Tensor state_indices,
    std::optional<torch::Tensor> has_initial_state,
    torch::Tensor cu_seqlens,
    torch::Tensor out,
    double lower_bound,
    bool has_lower_bound,
    std::optional<torch::Tensor> checkpoint_offsets,
    std::optional<torch::Tensor> checkpoint_state_indices,
    std::optional<torch::Tensor> checkpoint_indptr
) {
    TORCH_CHECK(q.is_cuda() && ssm_state.is_cuda(), "GDP prefill tensors must be on CUDA");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && k.scalar_type() == torch::kBFloat16 && v.scalar_type() == torch::kBFloat16, "q, k, v must be bfloat16");
    TORCH_CHECK(ssm_state.scalar_type() == torch::kFloat32, "ssm_state must be float32");
    TORCH_CHECK(out.scalar_type() == torch::kBFloat16, "out must be bfloat16");
    TORCH_CHECK(q.stride(-1) == 1 && k.stride(-1) == 1 && v.stride(-1) == 1 && out.stride(-1) == 1 && ssm_state.stride(-1) == 1, "innermost dim must have stride 1");

    const int64_t T = q.size(0);
    const int64_t H = q.size(1);
    const int64_t K = q.size(2);
    const int64_t J = k.size(2);
    const int64_t V = v.size(3);
    const int64_t num_seqs = cu_seqlens.size(0) - 1;
    if (T == 0 || num_seqs <= 0) return;
    TORCH_CHECK(K == 128 && V == 64 && J == 3, "gdp_prefill_in_pool supports K=128, V=64, J=3");
    TORCH_CHECK(cu_seqlens.is_contiguous(), "cu_seqlens must be contiguous");

    const bool* has_init_ptr = nullptr;
    torch::Tensor has_init_contig;
    if (has_initial_state.has_value()) {
        has_init_contig = has_initial_state->to(torch::kBool).contiguous();
        has_init_ptr = has_init_contig.data_ptr<bool>();
    }

    const int32_t* ckpt_off_ptr = nullptr;
    torch::Tensor ckpt_off_contig;
    int64_t num_ckpts = 0;
    if (checkpoint_offsets.has_value() && checkpoint_state_indices.has_value()) {
        ckpt_off_contig = checkpoint_offsets->to(torch::kInt32).contiguous();
        ckpt_off_ptr = ckpt_off_contig.data_ptr<int32_t>();
        num_ckpts = ckpt_off_contig.numel();
    }
    const int32_t* ckpt_indptr_ptr = nullptr;
    torch::Tensor ckpt_indptr_contig;
    if (checkpoint_indptr.has_value()) {
        ckpt_indptr_contig = checkpoint_indptr->to(torch::kInt32).contiguous();
        ckpt_indptr_ptr = ckpt_indptr_contig.data_ptr<int32_t>();
    }

    const int dev = q.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    const dim3 grid(static_cast<uint32_t>(H), 4U, static_cast<uint32_t>(num_seqs));

    const int64_t wy_min = gdp_wy_min_tokens();
    const bool use_wy =
        gdp_wy_prefill_enabled() &&
        H > 0 && H <= kGdpWyMaxHeads &&
        num_seqs <= kGdpWyMaxSeqs &&
        T >= num_seqs * wy_min;

    auto dispatch = [&](auto idx_tag, auto cu_tag, auto ck_tag) {
        using IdxT = decltype(idx_tag);
        using CuT = decltype(cu_tag);
        using CkptIdxT = decltype(ck_tag);
        const CkptIdxT* ck_ptr = (num_ckpts > 0) ? checkpoint_state_indices->data_ptr<CkptIdxT>() : nullptr;
        const int64_t ck_ss = (num_ckpts > 0) ? checkpoint_state_indices->stride(0) : 0;

        if (use_wy) {
            DeviceGdpWyWorkspace& ws = get_gdp_wy_workspace(dev);
            uint8_t* base = ws.scratch_u8.data_ptr<uint8_t>();
            const int64_t base_nhc = (H > 12) ? kGdpWyAllocHeadChunks : kGdpWyMaxHeadChunks;
            const int64_t oz2_nhc = base_nhc / 2;
            const dim3 scan_grid(4U, static_cast<uint32_t>(H), static_cast<uint32_t>(num_seqs));
            const int64_t max_chunks_bound = (T + kGdpWyChunkB - 1) / kGdpWyChunkB;

            static int oz2_smem_state[16] = {};
            if (gdp_wy_ozaki2_enabled() && (num_seqs * H <= oz2_nhc)) {
                if (oz2_smem_state[dev] == 0) {
                    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap == cudaStreamCaptureStatusNone) {
                        const cudaError_t attr_rc = cudaFuncSetAttribute(
                            sm121_gdp_wy_scan_v16_ozaki2_kernel<IdxT, CuT, CkptIdxT>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            static_cast<int>(sizeof(Sm121GdpWyScanV16Ozaki2Smem))
                        );
                        (void)cudaGetLastError();
                        oz2_smem_state[dev] = (attr_rc == cudaSuccess) ? 1 : -1;
                    }
                }
                if (oz2_smem_state[dev] == 1) {
                    constexpr size_t kHalfAllocNhc = static_cast<size_t>(kGdpWyAllocHeadChunks / 2);
                    __half* d_K_hi = reinterpret_cast<__half*>(base + ws.off_K);
                    __half* d_K_lo = d_K_hi + kHalfAllocNhc * kGdpWyChunkM * 128ULL;
                    float* d_V_f32 = reinterpret_cast<float*>(base + ws.off_V);
                    __half* d_M_hi = reinterpret_cast<__half*>(base + ws.off_M16);
                    __half* d_M_lo = d_M_hi + kHalfAllocNhc * kGdpWyChunkM * kGdpWyChunkM;
                    __half* d_Q_hi = reinterpret_cast<__half*>(base + ws.off_Q);
                    __half* d_Q_lo = d_Q_hi + kHalfAllocNhc * kGdpWyChunkB * 128ULL;
                    __half* d_P_hi = reinterpret_cast<__half*>(base + ws.off_P);
                    __half* d_P_lo = d_P_hi + kHalfAllocNhc * kGdpWyChunkB * kGdpWyChunkM;
                    float* d_SC = reinterpret_cast<float*>(base + ws.off_SC);

                    const int64_t nc_step_oz2 = std::max<int64_t>(1, (oz2_nhc / H) / num_seqs);
                    for (int64_t c0 = 0; c0 < max_chunks_bound; c0 += nc_step_oz2) {
                        const int32_t nc = static_cast<int32_t>(std::min<int64_t>(nc_step_oz2, max_chunks_bound - c0));
                        const dim3 prep_grid(static_cast<uint32_t>(nc), static_cast<uint32_t>(H), static_cast<uint32_t>(num_seqs));
                        sm121_gdp_wy_prep_ozaki2_kernel<CuT><<<prep_grid, 256, 0, st>>>(
                            reinterpret_cast<const uint16_t*>(q.data_ptr()),
                            q.stride(0), q.stride(1),
                            reinterpret_cast<const uint16_t*>(k.data_ptr()),
                            k.stride(0), k.stride(1), k.stride(2),
                            reinterpret_cast<const uint16_t*>(v.data_ptr()),
                            v.stride(0), v.stride(1), v.stride(2),
                            decay.data_ptr(), decay.stride(0), decay.stride(1), decay.scalar_type() == torch::kBFloat16,
                            beta_logits.data_ptr(), beta_logits.stride(0), beta_logits.stride(1), beta_logits.stride(2), beta_logits.scalar_type() == torch::kBFloat16,
                            a_log.data_ptr(), a_log.scalar_type() == torch::kBFloat16,
                            dt_bias.data_ptr(), dt_bias.scalar_type() == torch::kBFloat16,
                            cu_seqlens.data_ptr<CuT>(),
                            d_K_hi, d_K_lo, d_V_f32, d_M_hi, d_M_lo, d_Q_hi, d_Q_lo, d_P_hi, d_P_lo, d_SC,
                            static_cast<int32_t>(c0),
                            nc,
                            static_cast<int32_t>(H),
                            static_cast<float>(lower_bound),
                            has_lower_bound
                        );
                        sm121_gdp_wy_scan_v16_ozaki2_kernel<IdxT, CuT, CkptIdxT><<<scan_grid, 256, sizeof(Sm121GdpWyScanV16Ozaki2Smem), st>>>(
                            d_K_hi, d_K_lo, d_V_f32, d_M_hi, d_M_lo, d_Q_hi, d_Q_lo, d_P_hi, d_P_lo, d_SC,
                            ssm_state.data_ptr<float>(), ssm_state.stride(0), ssm_state.stride(1), ssm_state.stride(2),
                            ws.tmp_ssm_f32.data_ptr<float>(),
                            state_indices.data_ptr<IdxT>(), state_indices.stride(0),
                            has_init_ptr,
                            cu_seqlens.data_ptr<CuT>(),
                            reinterpret_cast<uint16_t*>(out.data_ptr()),
                            out.stride(0), out.stride(1),
                            ckpt_off_ptr,
                            ck_ptr,
                            ck_ss,
                            ckpt_indptr_ptr,
                            num_ckpts,
                            static_cast<int32_t>(c0),
                            nc,
                            static_cast<int32_t>(H)
                        );
                    }
                    return;
                }
            }

            __half* d_K = reinterpret_cast<__half*>(base + ws.off_K);
            __half* d_V = reinterpret_cast<__half*>(base + ws.off_V);
            __half* d_M16 = reinterpret_cast<__half*>(base + ws.off_M16);
            __half* d_Q = reinterpret_cast<__half*>(base + ws.off_Q);
            __half* d_P = reinterpret_cast<__half*>(base + ws.off_P);
            float* d_SC = reinterpret_cast<float*>(base + ws.off_SC);

            static bool scan_smem_init[16] = {};
            if (!scan_smem_init[dev]) {
                cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap == cudaStreamCaptureStatusNone) {
                    (void)cudaFuncSetAttribute(
                        sm121_gdp_wy_scan_v16_kernel<IdxT, CuT, CkptIdxT>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(sizeof(Sm121GdpWyScanV16Smem))
                    );
                    (void)cudaGetLastError();
                    scan_smem_init[dev] = true;
                }
            }

            const int64_t nc_step = std::max<int64_t>(1, (base_nhc / H) / num_seqs);
            for (int64_t c0 = 0; c0 < max_chunks_bound; c0 += nc_step) {
                const int32_t nc = static_cast<int32_t>(std::min<int64_t>(nc_step, max_chunks_bound - c0));
                const dim3 prep_grid(static_cast<uint32_t>(nc), static_cast<uint32_t>(H), static_cast<uint32_t>(num_seqs));
                sm121_gdp_wy_prep_kernel<CuT><<<prep_grid, 256, 0, st>>>(
                    reinterpret_cast<const uint16_t*>(q.data_ptr()),
                    q.stride(0), q.stride(1),
                    reinterpret_cast<const uint16_t*>(k.data_ptr()),
                    k.stride(0), k.stride(1), k.stride(2),
                    reinterpret_cast<const uint16_t*>(v.data_ptr()),
                    v.stride(0), v.stride(1), v.stride(2),
                    decay.data_ptr(), decay.stride(0), decay.stride(1), decay.scalar_type() == torch::kBFloat16,
                    beta_logits.data_ptr(), beta_logits.stride(0), beta_logits.stride(1), beta_logits.stride(2), beta_logits.scalar_type() == torch::kBFloat16,
                    a_log.data_ptr(), a_log.scalar_type() == torch::kBFloat16,
                    dt_bias.data_ptr(), dt_bias.scalar_type() == torch::kBFloat16,
                    cu_seqlens.data_ptr<CuT>(),
                    d_K, d_V, d_M16, d_Q, d_P, d_SC,
                    static_cast<int32_t>(c0),
                    nc,
                    static_cast<int32_t>(H),
                    static_cast<float>(lower_bound),
                    has_lower_bound
                );
                sm121_gdp_wy_scan_v16_kernel<IdxT, CuT, CkptIdxT><<<scan_grid, 256, sizeof(Sm121GdpWyScanV16Smem), st>>>(
                    d_K, d_V, d_M16, d_Q, d_P, d_SC,
                    ssm_state.data_ptr<float>(), ssm_state.stride(0), ssm_state.stride(1), ssm_state.stride(2),
                    ws.tmp_ssm_f32.data_ptr<float>(),
                    state_indices.data_ptr<IdxT>(), state_indices.stride(0),
                    has_init_ptr,
                    cu_seqlens.data_ptr<CuT>(),
                    reinterpret_cast<uint16_t*>(out.data_ptr()),
                    out.stride(0), out.stride(1),
                    ckpt_off_ptr,
                    ck_ptr,
                    ck_ss,
                    ckpt_indptr_ptr,
                    num_ckpts,
                    static_cast<int32_t>(c0),
                    nc,
                    static_cast<int32_t>(H)
                );
            }
            return;
        }

        sm121_gdp_prefill_in_pool_kernel<IdxT, CuT, CkptIdxT><<<grid, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(q.data_ptr()),
            q.stride(0), q.stride(1),
            reinterpret_cast<const uint16_t*>(k.data_ptr()),
            k.stride(0), k.stride(1), k.stride(2),
            reinterpret_cast<const uint16_t*>(v.data_ptr()),
            v.stride(0), v.stride(1), v.stride(2),
            decay.data_ptr(), decay.stride(0), decay.stride(1), decay.scalar_type() == torch::kBFloat16,
            beta_logits.data_ptr(), beta_logits.stride(0), beta_logits.stride(1), beta_logits.stride(2), beta_logits.scalar_type() == torch::kBFloat16,
            a_log.data_ptr(), a_log.scalar_type() == torch::kBFloat16,
            dt_bias.data_ptr(), dt_bias.scalar_type() == torch::kBFloat16,
            ssm_state.data_ptr<float>(), ssm_state.stride(0), ssm_state.stride(1),
            state_indices.data_ptr<IdxT>(), state_indices.stride(0),
            has_init_ptr,
            cu_seqlens.data_ptr<CuT>(),
            reinterpret_cast<uint16_t*>(out.data_ptr()),
            out.stride(0), out.stride(1),
            static_cast<float>(lower_bound),
            has_lower_bound,
            ckpt_off_ptr,
            ck_ptr,
            ck_ss,
            ckpt_indptr_ptr,
            num_ckpts
        );
    };

    const bool si_i64 = (state_indices.scalar_type() == torch::kInt64);
    const bool cu_i64 = (cu_seqlens.scalar_type() == torch::kInt64);
    const bool ck_i64 = (num_ckpts > 0 && checkpoint_state_indices->scalar_type() == torch::kInt64);
    auto dispatch_ck = [&](auto idx_tag, auto cu_tag) {
        if (ck_i64) {
            dispatch(idx_tag, cu_tag, int64_t{});
        } else {
            dispatch(idx_tag, cu_tag, int32_t{});
        }
    };
    if (!si_i64 && !cu_i64) {
        dispatch_ck(int32_t{}, int32_t{});
    } else if (si_i64 && !cu_i64) {
        dispatch_ck(int64_t{}, int32_t{});
    } else if (!si_i64 && cu_i64) {
        dispatch_ck(int32_t{}, int64_t{});
    } else {
        dispatch_ck(int64_t{}, int64_t{});
    }
}

void gdp_conv_wy_prefill_in_pool_op(
    torch::Tensor raw_mixed_qkv,
    torch::Tensor conv_weight,
    torch::Tensor conv_state,
    torch::Tensor decay,
    torch::Tensor beta_logits,
    torch::Tensor a_log,
    torch::Tensor dt_bias,
    torch::Tensor ssm_state,
    torch::Tensor state_indices,
    std::optional<torch::Tensor> has_initial_state,
    torch::Tensor cu_seqlens,
    torch::Tensor out,
    double lower_bound,
    bool has_lower_bound,
    int64_t null_state_idx,
    std::optional<torch::Tensor> checkpoint_offsets,
    std::optional<torch::Tensor> checkpoint_state_indices,
    std::optional<torch::Tensor> checkpoint_indptr,
    std::optional<torch::Tensor> checkpoint_query_indices
) {
    TORCH_CHECK(
        raw_mixed_qkv.is_cuda() && conv_weight.is_cuda() && conv_state.is_cuda() && ssm_state.is_cuda(),
        "gdp_conv_wy_prefill_in_pool tensors must be on CUDA"
    );
    TORCH_CHECK(
        raw_mixed_qkv.scalar_type() == torch::kBFloat16 &&
            conv_weight.scalar_type() == torch::kBFloat16 &&
            conv_state.scalar_type() == torch::kBFloat16,
        "raw_mixed_qkv, conv_weight, conv_state must be bfloat16"
    );
    TORCH_CHECK(ssm_state.scalar_type() == torch::kFloat32, "ssm_state must be float32");
    TORCH_CHECK(out.scalar_type() == torch::kBFloat16, "out must be bfloat16");
    TORCH_CHECK(
        raw_mixed_qkv.dim() == 2 && raw_mixed_qkv.stride(1) == 1 && out.stride(-1) == 1 && ssm_state.stride(-1) == 1,
        "raw_mixed_qkv, out, ssm_state innermost dim must have stride 1"
    );
    TORCH_CHECK(cu_seqlens.is_contiguous(), "cu_seqlens must be contiguous");

    torch::Tensor cw_2d = (conv_weight.dim() == 3 && conv_weight.size(1) == 1)
        ? conv_weight.squeeze(1)
        : conv_weight;
    TORCH_CHECK(cw_2d.dim() == 2 && cw_2d.size(1) == 4, "conv_weight must have shape [width, 4] or [width, 1, 4]");

    const int64_t T = raw_mixed_qkv.size(0);
    const int64_t width = raw_mixed_qkv.size(1);
    const int64_t H = out.size(1);
    const int64_t V = out.size(2);
    const int64_t num_seqs = cu_seqlens.size(0) - 1;
    if (T == 0 || num_seqs <= 0) return;

    TORCH_CHECK(V == 64 && width == H * 704, "Expected width == H * 704 (K=128, J=3, V=64), got width=", width, " H=", H);
    TORCH_CHECK(cw_2d.size(0) == width, "conv_weight width mismatch");
    TORCH_CHECK(conv_state.dim() == 3 && conv_state.size(1) == width && conv_state.size(2) >= 3, "conv_state shape mismatch");
    TORCH_CHECK(
        H > 0 && H <= kGdpWyMaxHeads && num_seqs <= kGdpWyMaxSeqs,
        "gdp_conv_wy_prefill_in_pool requires 1 <= H <= 32 and num_seqs <= 16"
    );

    const bool* has_init_ptr = nullptr;
    torch::Tensor has_init_contig;
    if (has_initial_state.has_value()) {
        has_init_contig = has_initial_state->to(torch::kBool).contiguous();
        has_init_ptr = has_init_contig.data_ptr<bool>();
    }

    const int32_t* ckpt_off_ptr = nullptr;
    torch::Tensor ckpt_off_contig;
    int64_t num_ckpts = 0;
    if (checkpoint_offsets.has_value() && checkpoint_state_indices.has_value()) {
        ckpt_off_contig = checkpoint_offsets->to(torch::kInt32).contiguous();
        ckpt_off_ptr = ckpt_off_contig.data_ptr<int32_t>();
        num_ckpts = ckpt_off_contig.numel();
    }
    const int32_t* ckpt_indptr_ptr = nullptr;
    torch::Tensor ckpt_indptr_contig;
    if (checkpoint_indptr.has_value()) {
        ckpt_indptr_contig = checkpoint_indptr->to(torch::kInt32).contiguous();
        ckpt_indptr_ptr = ckpt_indptr_contig.data_ptr<int32_t>();
    }
    const int32_t* ckpt_qidx_ptr = nullptr;
    torch::Tensor ckpt_qidx_contig;
    if (checkpoint_query_indices.has_value()) {
        ckpt_qidx_contig = checkpoint_query_indices->to(torch::kInt32).contiguous();
        ckpt_qidx_ptr = ckpt_qidx_contig.data_ptr<int32_t>();
    }

    const int dev = raw_mixed_qkv.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();

    auto dispatch = [&](auto idx_tag, auto cu_tag, auto ck_tag) {
        using IdxT = decltype(idx_tag);
        using CuT = decltype(cu_tag);
        using CkptIdxT = decltype(ck_tag);
        const CkptIdxT* ck_ptr = (num_ckpts > 0) ? checkpoint_state_indices->data_ptr<CkptIdxT>() : nullptr;
        const int64_t ck_ss = (num_ckpts > 0) ? checkpoint_state_indices->stride(0) : 0;

        DeviceGdpWyWorkspace& ws = get_gdp_wy_workspace(dev);
        uint8_t* base = ws.scratch_u8.data_ptr<uint8_t>();
        const int64_t eff_nhc = (H > 12) ? kGdpWyAllocHeadChunks : kGdpWyMaxHeadChunks;
        const int64_t oz2_nhc = eff_nhc / 2;
        const int64_t max_chunks_bound = (T + kGdpWyChunkB - 1) / kGdpWyChunkB;
        const dim3 scan_grid(4U, static_cast<uint32_t>(H), static_cast<uint32_t>(num_seqs));

        bool ran_oz2_conv = false;
        static int oz2_smem_state_conv[16] = {};
        if (gdp_wy_ozaki2_enabled() && (num_seqs * H <= oz2_nhc)) {
            if (oz2_smem_state_conv[dev] == 0) {
                cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap == cudaStreamCaptureStatusNone) {
                    const cudaError_t attr_rc = cudaFuncSetAttribute(
                        sm121_gdp_wy_scan_v16_ozaki2_kernel<IdxT, CuT, CkptIdxT>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(sizeof(Sm121GdpWyScanV16Ozaki2Smem))
                    );
                    (void)cudaGetLastError();
                    oz2_smem_state_conv[dev] = (attr_rc == cudaSuccess) ? 1 : -1;
                }
            }
            if (oz2_smem_state_conv[dev] == 1) {
                constexpr size_t kHalfAllocNhc = static_cast<size_t>(kGdpWyAllocHeadChunks / 2);
                __half* d_K_hi = reinterpret_cast<__half*>(base + ws.off_K);
                __half* d_K_lo = d_K_hi + kHalfAllocNhc * kGdpWyChunkM * 128ULL;
                float* d_V_f32 = reinterpret_cast<float*>(base + ws.off_V);
                __half* d_M_hi = reinterpret_cast<__half*>(base + ws.off_M16);
                __half* d_M_lo = d_M_hi + kHalfAllocNhc * kGdpWyChunkM * kGdpWyChunkM;
                __half* d_Q_hi = reinterpret_cast<__half*>(base + ws.off_Q);
                __half* d_Q_lo = d_Q_hi + kHalfAllocNhc * kGdpWyChunkB * 128ULL;
                __half* d_P_hi = reinterpret_cast<__half*>(base + ws.off_P);
                __half* d_P_lo = d_P_hi + kHalfAllocNhc * kGdpWyChunkB * kGdpWyChunkM;
                float* d_SC = reinterpret_cast<float*>(base + ws.off_SC);

                const int64_t nc_step_oz2 = std::max<int64_t>(1, (oz2_nhc / H) / num_seqs);
                for (int64_t c0 = 0; c0 < max_chunks_bound; c0 += nc_step_oz2) {
                    const int32_t nc = static_cast<int32_t>(std::min<int64_t>(nc_step_oz2, max_chunks_bound - c0));
                    const dim3 prep_grid(static_cast<uint32_t>(nc), static_cast<uint32_t>(H), static_cast<uint32_t>(num_seqs));
                    sm121_gdp_wy_prep_conv_ozaki2_kernel<IdxT, CuT><<<prep_grid, 256, 0, st>>>(
                        reinterpret_cast<const uint16_t*>(raw_mixed_qkv.data_ptr()),
                        raw_mixed_qkv.stride(0),
                        reinterpret_cast<const uint16_t*>(cw_2d.data_ptr()),
                        cw_2d.stride(0), cw_2d.stride(1),
                        reinterpret_cast<const uint16_t*>(conv_state.data_ptr()),
                        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
                        state_indices.data_ptr<IdxT>(), state_indices.stride(0),
                        has_init_ptr,
                        null_state_idx,
                        decay.data_ptr(), decay.stride(0), decay.stride(1), decay.scalar_type() == torch::kBFloat16,
                        beta_logits.data_ptr(), beta_logits.stride(0), beta_logits.stride(1), beta_logits.stride(2), beta_logits.scalar_type() == torch::kBFloat16,
                        a_log.data_ptr(), a_log.scalar_type() == torch::kBFloat16,
                        dt_bias.data_ptr(), dt_bias.scalar_type() == torch::kBFloat16,
                        cu_seqlens.data_ptr<CuT>(),
                        d_K_hi, d_K_lo, d_V_f32, d_M_hi, d_M_lo, d_Q_hi, d_Q_lo, d_P_hi, d_P_lo, d_SC,
                        static_cast<int32_t>(c0),
                        nc,
                        static_cast<int32_t>(H),
                        static_cast<float>(lower_bound),
                        has_lower_bound
                    );
                    sm121_gdp_wy_scan_v16_ozaki2_kernel<IdxT, CuT, CkptIdxT><<<scan_grid, 256, sizeof(Sm121GdpWyScanV16Ozaki2Smem), st>>>(
                        d_K_hi, d_K_lo, d_V_f32, d_M_hi, d_M_lo, d_Q_hi, d_Q_lo, d_P_hi, d_P_lo, d_SC,
                        ssm_state.data_ptr<float>(), ssm_state.stride(0), ssm_state.stride(1), ssm_state.stride(2),
                        ws.tmp_ssm_f32.data_ptr<float>(),
                        state_indices.data_ptr<IdxT>(), state_indices.stride(0),
                        has_init_ptr,
                        cu_seqlens.data_ptr<CuT>(),
                        reinterpret_cast<uint16_t*>(out.data_ptr()),
                        out.stride(0), out.stride(1),
                        ckpt_off_ptr,
                        ck_ptr,
                        ck_ss,
                        ckpt_indptr_ptr,
                        num_ckpts,
                        static_cast<int32_t>(c0),
                        nc,
                        static_cast<int32_t>(H)
                    );
                }
                ran_oz2_conv = true;
            }
        }

        // 1. Fallback single-FP16 WY scan when SPARK_M5_GDP_WY_OZAKI2=0
        if (!ran_oz2_conv) {
            __half* d_K = reinterpret_cast<__half*>(base + ws.off_K);
            __half* d_V = reinterpret_cast<__half*>(base + ws.off_V);
            __half* d_M16 = reinterpret_cast<__half*>(base + ws.off_M16);
            __half* d_Q = reinterpret_cast<__half*>(base + ws.off_Q);
            __half* d_P = reinterpret_cast<__half*>(base + ws.off_P);
            float* d_SC = reinterpret_cast<float*>(base + ws.off_SC);

            static bool scan_smem_init_conv[16] = {};
            if (!scan_smem_init_conv[dev]) {
                cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap == cudaStreamCaptureStatusNone) {
                    (void)cudaFuncSetAttribute(
                        sm121_gdp_wy_scan_v16_kernel<IdxT, CuT, CkptIdxT>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(sizeof(Sm121GdpWyScanV16Smem))
                    );
                    (void)cudaGetLastError();
                    scan_smem_init_conv[dev] = true;
                }
            }

            const int64_t nc_step = std::max<int64_t>(1, (eff_nhc / H) / num_seqs);
            for (int64_t c0 = 0; c0 < max_chunks_bound; c0 += nc_step) {
                const int32_t nc = static_cast<int32_t>(std::min<int64_t>(nc_step, max_chunks_bound - c0));
                const dim3 prep_grid(static_cast<uint32_t>(nc), static_cast<uint32_t>(H), static_cast<uint32_t>(num_seqs));
                sm121_gdp_wy_prep_conv_kernel<IdxT, CuT><<<prep_grid, 256, 0, st>>>(
                    reinterpret_cast<const uint16_t*>(raw_mixed_qkv.data_ptr()),
                    raw_mixed_qkv.stride(0),
                    reinterpret_cast<const uint16_t*>(cw_2d.data_ptr()),
                    cw_2d.stride(0), cw_2d.stride(1),
                    reinterpret_cast<const uint16_t*>(conv_state.data_ptr()),
                    conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
                    state_indices.data_ptr<IdxT>(), state_indices.stride(0),
                    has_init_ptr,
                    null_state_idx,
                    decay.data_ptr(), decay.stride(0), decay.stride(1), decay.scalar_type() == torch::kBFloat16,
                    beta_logits.data_ptr(), beta_logits.stride(0), beta_logits.stride(1), beta_logits.stride(2), beta_logits.scalar_type() == torch::kBFloat16,
                    a_log.data_ptr(), a_log.scalar_type() == torch::kBFloat16,
                    dt_bias.data_ptr(), dt_bias.scalar_type() == torch::kBFloat16,
                    cu_seqlens.data_ptr<CuT>(),
                    d_K, d_V, d_M16, d_Q, d_P, d_SC,
                    static_cast<int32_t>(c0),
                    nc,
                    static_cast<int32_t>(H),
                    static_cast<float>(lower_bound),
                    has_lower_bound
                );
                sm121_gdp_wy_scan_v16_kernel<IdxT, CuT, CkptIdxT><<<scan_grid, 256, sizeof(Sm121GdpWyScanV16Smem), st>>>(
                    d_K, d_V, d_M16, d_Q, d_P, d_SC,
                    ssm_state.data_ptr<float>(), ssm_state.stride(0), ssm_state.stride(1), ssm_state.stride(2),
                    ws.tmp_ssm_f32.data_ptr<float>(),
                    state_indices.data_ptr<IdxT>(), state_indices.stride(0),
                    has_init_ptr,
                    cu_seqlens.data_ptr<CuT>(),
                    reinterpret_cast<uint16_t*>(out.data_ptr()),
                    out.stride(0), out.stride(1),
                    ckpt_off_ptr,
                    ck_ptr,
                    ck_ss,
                    ckpt_indptr_ptr,
                    num_ckpts,
                    static_cast<int32_t>(c0),
                    nc,
                    static_cast<int32_t>(H)
                );
            }
        }

        // 2. Write 16-token prefix-cache conv_state boundary snapshots (3 rows/checkpoint, coalesced)
        const uint32_t ch_blocks = static_cast<uint32_t>((width + 255) / 256);
        if (num_ckpts > 0) {
            sm121_gdp_store_conv_checkpoints_kernel<CuT, CkptIdxT><<<dim3(static_cast<uint32_t>(num_ckpts), ch_blocks, 1U), 256, 0, st>>>(
                reinterpret_cast<const uint16_t*>(raw_mixed_qkv.data_ptr()),
                raw_mixed_qkv.stride(0),
                reinterpret_cast<uint16_t*>(conv_state.data_ptr()),
                conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
                cu_seqlens.data_ptr<CuT>(),
                static_cast<int32_t>(num_seqs),
                ckpt_off_ptr,
                ck_ptr,
                ck_ss,
                ckpt_qidx_ptr,
                ckpt_indptr_ptr,
                null_state_idx,
                static_cast<int32_t>(width)
            );
        }

        // 3. Update final sequence conv_state slots (handles seq_len == 1, 2, >= 3 identically to causal_conv1d_fn)
        sm121_gdp_update_final_conv_state_kernel<IdxT, CuT><<<dim3(static_cast<uint32_t>(num_seqs), ch_blocks, 1U), 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(raw_mixed_qkv.data_ptr()),
            raw_mixed_qkv.stride(0),
            reinterpret_cast<uint16_t*>(conv_state.data_ptr()),
            conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
            state_indices.data_ptr<IdxT>(), state_indices.stride(0),
            has_init_ptr,
            cu_seqlens.data_ptr<CuT>(),
            null_state_idx,
            static_cast<int32_t>(width)
        );
    };

    const bool si_i64 = (state_indices.scalar_type() == torch::kInt64);
    const bool cu_i64 = (cu_seqlens.scalar_type() == torch::kInt64);
    const bool ck_i64 = (num_ckpts > 0 && checkpoint_state_indices->scalar_type() == torch::kInt64);
    auto dispatch_ck = [&](auto idx_tag, auto cu_tag) {
        if (ck_i64) {
            dispatch(idx_tag, cu_tag, int64_t{});
        } else {
            dispatch(idx_tag, cu_tag, int32_t{});
        }
    };
    if (!si_i64 && !cu_i64) {
        dispatch_ck(int32_t{}, int32_t{});
    } else if (si_i64 && !cu_i64) {
        dispatch_ck(int64_t{}, int32_t{});
    } else if (!si_i64 && cu_i64) {
        dispatch_ck(int32_t{}, int64_t{});
    } else {
        dispatch_ck(int64_t{}, int64_t{});
    }
}

// ============================================================================
// PART 3: SM121 Fused BF16->MXFP8 x MXFP4 Dense / Draft Vocab Linear Kernel
// ============================================================================
// Single-launch, zero-workspace, CUDA-Graph-safe MXFP4 linear projection:
//   x:            [M, K] bfloat16 (contiguous)
//   weight:       [N, K / 2] uint8 (packed E2M1 nibbles: lo = elem 2i, hi = elem 2i+1)
//   weight_scale: [N, K / 128] uint32 (packed 4x UE8M0 bytes per 128 K-elements)
//   output:       [M, N] bfloat16 (contiguous)
__global__ void __launch_bounds__(256, 2) sm121_mxfp4_linear_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_mxfp4,
    const uint32_t* __restrict__ w_scale_u32,
    uint16_t* __restrict__ out_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    constexpr uint32_t kWarps = 8U;
    __shared__ uint8_t s_a[16][512];
    __shared__ uint8_t s_sa[16][16];
    __shared__ uint4 s_b[kWarps][8][5];
    __shared__ uint32_t s_bs[kWarps][8];

    const uint32_t cta_n0 = blockIdx.x * 64U;
    const uint32_t m_cta0 = blockIdx.y * 16U;
    if (cta_n0 >= N || m_cta0 >= M) return;

    const uint32_t m_valid = ((M - m_cta0) < 16U) ? (M - m_cta0) : 16U;
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid = lane & 3U;
    const uint32_t n_base = cta_n0 + wid * 8U;

    const uint32_t r_sub = lane >> 2;
    const uint32_t c_u4 = lane & 3U;
    const uint32_t nr = n_base + r_sub;
    const uint32_t sc_nr = n_base + lane;
    const uint32_t packed_k = K >> 1;
    const uint32_t total_it4 = K >> 7;

    const uint8_t* w_row =
        (nr < N) ? (w_mxfp4 + static_cast<size_t>(nr) * packed_k) : nullptr;

    uint32_t d[4] = {0U, 0U, 0U, 0U};

    for (uint32_t chunk_it4 = 0U; chunk_it4 < total_it4; chunk_it4 += 4U) {
        const uint32_t cur_it4 = ((total_it4 - chunk_it4) < 4U) ? (total_it4 - chunk_it4) : 4U;
        const uint32_t cur_b32 = cur_it4 << 2;
        const uint32_t k_off = chunk_it4 << 7;

        const uint32_t total_q_blks = m_valid * cur_b32;
        for (uint32_t qb = wid; qb < total_q_blks; qb += kWarps) {
            const uint32_t r = qb / cur_b32;
            const uint32_t b = qb % cur_b32;
            const float val = bf16_u16_to_f32(
                x_bf16[static_cast<size_t>(m_cta0 + r) * K + k_off + (b << 5) + lane]
            );
            warp_quantize_lane_mxfp8(val, &s_a[r][b << 5], &s_sa[r][b], lane);
        }
        __syncthreads();

        if (n_base < N) {
            uint4 pre = (w_row != nullptr)
                            ? moe_ld_u4_l1na(reinterpret_cast<const uint4*>(w_row + (static_cast<size_t>(chunk_it4) << 6)) + c_u4)
                            : make_uint4(0U, 0U, 0U, 0U);
            uint32_t pre_sc = (lane < 8U && sc_nr < N)
                                  ? w_scale_u32[static_cast<size_t>(sc_nr) * total_it4 + chunk_it4]
                                  : 0x7f7f7f7fU;

            for (uint32_t it = 0U; it < cur_it4; ++it) {
                s_b[wid][r_sub][c_u4] = pre;
                if (lane < 8U) s_bs[wid][lane] = pre_sc;
                __syncwarp();

                if (it + 1U < cur_it4) {
                    const uint32_t next_glob_it = chunk_it4 + it + 1U;
                    pre = (w_row != nullptr)
                              ? moe_ld_u4_l1na(reinterpret_cast<const uint4*>(w_row + (static_cast<size_t>(next_glob_it) << 6)) + c_u4)
                              : make_uint4(0U, 0U, 0U, 0U);
                    if (lane < 8U && sc_nr < N) {
                        pre_sc = w_scale_u32[static_cast<size_t>(sc_nr) * total_it4 + next_glob_it];
                    }
                }

                const uint32_t local_blk = it << 2;
                const uint32_t sfb_w = (tid == 0U) ? s_bs[wid][gid] : 0x7f7f7f7fU;
                uint32_t sfa_w = 0x7f7f7f7fU;
                if (tid == 0U && gid < m_valid) {
                    sfa_w = *reinterpret_cast<const uint32_t*>(&s_sa[gid][local_blk]);
                } else if (tid == 1U && (gid + 8U) < m_valid) {
                    sfa_w = *reinterpret_cast<const uint32_t*>(&s_sa[gid + 8U][local_blk]);
                }

                #pragma unroll
                for (uint32_t s = 0U; s < 4U; ++s) {
                    const uint32_t cur_blk = local_blk + s;
                    const uint32_t k0 = (cur_blk << 5) + (tid << 2);
                    uint32_t a_reg[4];
                    a_reg[0] = (gid < m_valid) ? *reinterpret_cast<const uint32_t*>(&s_a[gid][k0]) : 0U;
                    a_reg[1] = ((gid + 8U) < m_valid) ? *reinterpret_cast<const uint32_t*>(&s_a[gid + 8U][k0]) : 0U;
                    a_reg[2] = (gid < m_valid) ? *reinterpret_cast<const uint32_t*>(&s_a[gid][k0 + 16U]) : 0U;
                    a_reg[3] = ((gid + 8U) < m_valid) ? *reinterpret_cast<const uint32_t*>(&s_a[gid + 8U][k0 + 16U]) : 0U;

                    const uint4 bv = s_b[wid][gid][s];
                    const uint32_t w_lo32 = (tid & 2U) ? bv.y : bv.x;
                    const uint32_t w_hi32 = (tid & 2U) ? bv.w : bv.z;
                    uint32_t b0 = 0U, b1 = 0U;
                    moe_expand_e2m1x8_prmt(w_lo32, w_hi32, tid, b0, b1);
                    const uint16_t bid = static_cast<uint16_t>(s);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%12, 0}, %11, {%12, 0};\n"
                        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                        : "r"(a_reg[0]), "r"(a_reg[1]), "r"(a_reg[2]), "r"(a_reg[3]),
                          "r"(b0), "r"(b1), "r"(sfa_w), "r"(sfb_w), "h"(bid)
                    );
#endif
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    const uint32_t n_out = n_base + (tid << 1);
    if (n_out < N) {
        const bool pair_aligned = ((n_out + 1U) < N) && ((N & 1U) == 0U);
        if (gid < m_valid) {
            uint16_t* row_out = out_bf16 + static_cast<size_t>(m_cta0 + gid) * N + n_out;
            const uint16_t u0 = f32_to_bf16_u16(__uint_as_float(d[0]));
            const uint16_t u1 = f32_to_bf16_u16(__uint_as_float(d[1]));
            if (pair_aligned) {
                *reinterpret_cast<uint32_t*>(row_out) =
                    static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
            } else {
                row_out[0] = u0;
                if ((n_out + 1U) < N) row_out[1] = u1;
            }
        }
        if ((gid + 8U) < m_valid) {
            uint16_t* row_out = out_bf16 + static_cast<size_t>(m_cta0 + gid + 8U) * N + n_out;
            const uint16_t u2 = f32_to_bf16_u16(__uint_as_float(d[2]));
            const uint16_t u3 = f32_to_bf16_u16(__uint_as_float(d[3]));
            if (pair_aligned) {
                *reinterpret_cast<uint32_t*>(row_out) =
                    static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16);
            } else {
                row_out[0] = u2;
                if ((n_out + 1U) < N) row_out[1] = u3;
            }
        }
    }
}

void mxfp4_linear_op(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor weight_scale,
    torch::Tensor output
) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && weight_scale.is_cuda() && output.is_cuda(), "mxfp4_linear tensors must be on CUDA");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && output.scalar_type() == torch::kBFloat16, "mxfp4_linear x and output must be bfloat16");
    TORCH_CHECK(weight.scalar_type() == torch::kUInt8, "mxfp4_linear weight must be uint8");
    TORCH_CHECK(weight_scale.scalar_type() == torch::kUInt32, "mxfp4_linear weight_scale must be uint32");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && weight_scale.is_contiguous() && output.is_contiguous(), "mxfp4_linear tensors must be contiguous");

    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    const int64_t N = weight.size(0);
    if (M == 0 || N == 0) return;
    TORCH_CHECK((K % 128) == 0 && weight.size(1) * 2 == K, "mxfp4_linear K must be a multiple of 128 matching weight");
    TORCH_CHECK(weight_scale.size(0) == N && weight_scale.size(1) * 128 == K, "mxfp4_linear weight_scale shape mismatch");
    TORCH_CHECK(output.size(0) == M && output.size(1) == N, "mxfp4_linear output shape mismatch");

    const int dev = x.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();

    const dim3 grid(
        static_cast<uint32_t>((N + 63) / 64),
        static_cast<uint32_t>((M + 15) / 16)
    );
    sm121_mxfp4_linear_kernel<<<grid, 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(x.data_ptr()),
        weight.data_ptr<uint8_t>(),
        weight_scale.data_ptr<uint32_t>(),
        reinterpret_cast<uint16_t*>(output.data_ptr()),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(N),
        static_cast<uint32_t>(K)
    );
}

// ============================================================================
// 5. Fused SM121 Wide-Residual Write + Dual Read + RMSNorm + Swizzled MXFP8
//    Exact 0-spill geometry for Mistral 5 Nano (HIDDEN_SIZE=3072, NUM_STREAMS=3):
//    384 threads (12 warps) x 8 BF16 (uint4) = 3072 cols, 4 lanes = 1 MXFP8 group!
// ============================================================================

M5_DEVICE void wide_unpack_bf16x8(uint4 v, float out[8]) noexcept {
    out[0] = bf16_u16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFU));
    out[1] = bf16_u16_to_f32(static_cast<uint16_t>(v.x >> 16));
    out[2] = bf16_u16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFU));
    out[3] = bf16_u16_to_f32(static_cast<uint16_t>(v.y >> 16));
    out[4] = bf16_u16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFU));
    out[5] = bf16_u16_to_f32(static_cast<uint16_t>(v.z >> 16));
    out[6] = bf16_u16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFU));
    out[7] = bf16_u16_to_f32(static_cast<uint16_t>(v.w >> 16));
}

M5_DEVICE uint2 wide_pack_f32x8_to_fp8_e4m3(const float y[8], float inv_scale) noexcept {
    float q[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = y[i] * inv_scale;
        if (v > 448.0f) v = 448.0f;
        if (v < -448.0f) v = -448.0f;
        q[i] = v;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const uint16_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(q[0], q[1]), __NV_SATFINITE, __NV_E4M3);
    const uint16_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(q[2], q[3]), __NV_SATFINITE, __NV_E4M3);
    const uint16_t p2 = __nv_cvt_float2_to_fp8x2(make_float2(q[4], q[5]), __NV_SATFINITE, __NV_E4M3);
    const uint16_t p3 = __nv_cvt_float2_to_fp8x2(make_float2(q[6], q[7]), __NV_SATFINITE, __NV_E4M3);
    return make_uint2(
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
        static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16)
    );
#else
    uint8_t b[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        b[i] = f32_to_fp8_e4m3_rtne(q[i]);
    }
    uint2 res;
    std::memcpy(&res, b, sizeof(res));
    return res;
#endif
}

template <bool kQuant>
M5_DEVICE void wide_rmsnorm_epilogue_3072(
    const float x[8],
    float rstd,
    const uint16_t* __restrict__ weight_ptr,
    uint16_t* __restrict__ out_ptr,
    int64_t out_row_stride,
    uint8_t* __restrict__ q_ptr,
    uint8_t* __restrict__ scale_ptr,
    uint32_t row,
    uint32_t tid,
    bool store_normed
) noexcept {
    const uint32_t col0 = tid << 3;
    const uint4 wv = *reinterpret_cast<const uint4*>(weight_ptr + col0);
    float wf[8];
    wide_unpack_bf16x8(wv, wf);

    uint16_t ob[8];
    float yf[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob[i] = f32_to_bf16_u16(x[i] * rstd * wf[i]);
        if constexpr (kQuant) {
            yf[i] = bf16_u16_to_f32(ob[i]);
        }
    }
    if (store_normed) {
        uint4 ov;
        ov.x = static_cast<uint32_t>(ob[0]) | (static_cast<uint32_t>(ob[1]) << 16);
        ov.y = static_cast<uint32_t>(ob[2]) | (static_cast<uint32_t>(ob[3]) << 16);
        ov.z = static_cast<uint32_t>(ob[4]) | (static_cast<uint32_t>(ob[5]) << 16);
        ov.w = static_cast<uint32_t>(ob[6]) | (static_cast<uint32_t>(ob[7]) << 16);
        *reinterpret_cast<uint4*>(out_ptr + static_cast<size_t>(row) * out_row_stride + col0) = ov;
    }
    if constexpr (kQuant) {
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            amax = fmaxf(amax, fabsf(yf[i]));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));

        const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
        const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFFU);
        const uint32_t mantissa = bits & 0x7FFFFFU;
        const int32_t round_up =
            ((mantissa != 0U) && ((exponent != 0) || (mantissa > 0x400000U))) ? 1 : 0;
        const int32_t e8m0 = (exponent + round_up < 254) ? (exponent + round_up) : 254;
        const float inv_scale =
            (e8m0 == 0) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254 - e8m0) << 23);

        const uint2 qv = wide_pack_f32x8_to_fp8_e4m3(yf, inv_scale);
        *reinterpret_cast<uint2*>(q_ptr + static_cast<size_t>(row) * 3072ULL + col0) = qv;

        if ((tid & 3U) == 0U) {
            const uint32_t g = tid >> 2;
            const size_t sf_off =
                static_cast<size_t>(g & 3U) +
                (static_cast<size_t>(g >> 2) << 9) +
                (static_cast<size_t>(row & 31U) << 4) +
                (static_cast<size_t>((row & 127U) >> 5) << 2) +
                static_cast<size_t>(row >> 7) * (128ULL * 96ULL);
            scale_ptr[sf_off] = static_cast<uint8_t>(e8m0);
        }
    }
}

template <bool kWrite, bool kQuant1, bool kRead2, bool kQuant2, bool kGlp>
__global__ void __launch_bounds__(384, 2) sm121_wide_write_read_rmsnorm_mxfp8_kernel(
    const uint16_t* __restrict__ streams_ptr,
    const float* __restrict__ read_logit1_ptr,
    const uint16_t* __restrict__ weight1_ptr,
    uint16_t* __restrict__ out1_ptr,
    uint8_t* __restrict__ q1_ptr,
    uint8_t* __restrict__ scale1_ptr,
    const float* __restrict__ read_logit2_ptr,
    const uint16_t* __restrict__ weight2_ptr,
    uint16_t* __restrict__ out2_ptr,
    uint8_t* __restrict__ q2_ptr,
    uint8_t* __restrict__ scale2_ptr,
    const uint16_t* __restrict__ update_ptr,
    const uint16_t* __restrict__ extra_update_ptr,
    const float* __restrict__ write_logit_ptr,
    const float* __restrict__ retention_logit_ptr,
    uint16_t* __restrict__ new_streams_ptr,
    uint32_t num_tokens,
    int64_t streams_row_stride,
    int64_t out1_row_stride,
    int64_t out2_row_stride,
    int64_t update_row_stride,
    int64_t extra_update_row_stride,
    float eps1,
    float eps2,
    float max_forget,
    bool has_extra_update,
    bool store1,
    bool store2,
    const float* __restrict__ glp_dirs_ptr,
    const float* __restrict__ glp_alphas_ptr,
    const int32_t* __restrict__ glp_rows_ptr,
    int glp_rank
) {
    constexpr uint32_t kHidden = 3072U;
    constexpr uint32_t kStreams = 3U;
    constexpr uint32_t kGroups = kHidden >> 5; // 96

    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (row >= num_tokens) {
        if constexpr (kQuant1 || (kRead2 && kQuant2)) {
            if (tid < kGroups) {
                const uint32_t g = tid;
                const size_t sf_off =
                    static_cast<size_t>(g & 3U) +
                    (static_cast<size_t>(g >> 2) << 9) +
                    (static_cast<size_t>(row & 31U) << 4) +
                    (static_cast<size_t>((row & 127U) >> 5) << 2) +
                    static_cast<size_t>(row >> 7) * (128ULL * kGroups);
                if constexpr (kQuant1) {
                    scale1_ptr[sf_off] = 0U;
                }
                if constexpr (kRead2 && kQuant2) {
                    scale2_ptr[sf_off] = 0U;
                }
            }
        }
        return;
    }

    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t col0 = tid << 3;

    float r1_f = 0.0f;
    float r2_f = 0.0f;
    float wr_f = 0.0f;
    float ret_f = 0.0f;
    if (lane < kStreams) {
        const float rl1 = read_logit1_ptr[lane];
        const float f1 = __fdiv_rn(1.0f, 1.0f + expf(-rl1));
        r1_f = bf16_u16_to_f32(f32_to_bf16_u16(f1));
        if constexpr (kRead2) {
            const float rl2 = read_logit2_ptr[lane];
            const float f2 = __fdiv_rn(1.0f, 1.0f + expf(-rl2));
            r2_f = bf16_u16_to_f32(f32_to_bf16_u16(f2));
        }
        if constexpr (kWrite) {
            const float wl = write_logit_ptr[lane];
            wr_f = (1.0f / (1.0f + expf(-wl))) * 2.0f;
            const float retl = retention_logit_ptr[lane];
            ret_f = fmaf(1.0f / (1.0f + expf(retl)), -max_forget, 1.0f);
        }
    }

    float upd[8] = {};
    if constexpr (kWrite) {
        const uint4 uv = *reinterpret_cast<const uint4*>(
            update_ptr + static_cast<size_t>(row) * update_row_stride + col0
        );
        wide_unpack_bf16x8(uv, upd);
        if (has_extra_update) {
            const uint4 ev = *reinterpret_cast<const uint4*>(
                extra_update_ptr + static_cast<size_t>(row) * extra_update_row_stride + col0
            );
            float ef[8];
            wide_unpack_bf16x8(ev, ef);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                upd[i] += ef[i];
            }
        }
    }

    const uint16_t* row_streams = streams_ptr + static_cast<size_t>(row) * streams_row_stride;
    uint16_t* row_new_streams =
        kWrite ? (new_streams_ptr + static_cast<size_t>(row) * (kStreams * kHidden)) : nullptr;

    float mix1[8] = {};
    float mix2[8] = {};

    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        const uint4 xv = *reinterpret_cast<const uint4*>(
            row_streams + static_cast<uint32_t>(s) * kHidden + col0
        );
        float xf[8];
        wide_unpack_bf16x8(xv, xf);

        if constexpr (kWrite) {
            const float wr_s = __shfl_sync(0xFFFFFFFFU, wr_f, s);
            const float ret_s = __shfl_sync(0xFFFFFFFFU, ret_f, s);
            uint16_t xb[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                xb[i] = f32_to_bf16_u16(fmaf(upd[i], wr_s, xf[i] * ret_s));
                xf[i] = bf16_u16_to_f32(xb[i]);
            }
            uint4 nv;
            nv.x = static_cast<uint32_t>(xb[0]) | (static_cast<uint32_t>(xb[1]) << 16);
            nv.y = static_cast<uint32_t>(xb[2]) | (static_cast<uint32_t>(xb[3]) << 16);
            nv.z = static_cast<uint32_t>(xb[4]) | (static_cast<uint32_t>(xb[5]) << 16);
            nv.w = static_cast<uint32_t>(xb[6]) | (static_cast<uint32_t>(xb[7]) << 16);
            *reinterpret_cast<uint4*>(row_new_streams + static_cast<uint32_t>(s) * kHidden + col0) = nv;
        }

        const float fac1_s = __shfl_sync(0xFFFFFFFFU, r1_f, s);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            mix1[i] = fmaf(fac1_s, xf[i], mix1[i]);
        }
        if constexpr (kRead2) {
            const float fac2_s = __shfl_sync(0xFFFFFFFFU, r2_f, s);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                mix2[i] = fmaf(fac2_s, xf[i], mix2[i]);
            }
        }
    }

    __shared__ float s_sq1[12];
    __shared__ float s_sq2[12];
    __shared__ float s_rstd[2];

    if constexpr (kGlp) {
        if (glp_rows_ptr != nullptr && glp_rows_ptr[row] != 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                mix1[i] = bf16_u16_to_f32(f32_to_bf16_u16(mix1[i]));
                if constexpr (kRead2) {
                    mix2[i] = bf16_u16_to_f32(f32_to_bf16_u16(mix2[i]));
                }
            }
            for (int r = 0; r < glp_rank; ++r) {
                const float* dir_r = glp_dirs_ptr + static_cast<size_t>(r) * kHidden + col0;
                const float4 d0 = *reinterpret_cast<const float4*>(dir_r);
                const float4 d1 = *reinterpret_cast<const float4*>(dir_r + 4);
                const float d[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
                float dot1 = 0.0f;
                float dot2 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dot1 = fmaf(mix1[i], d[i], dot1);
                    if constexpr (kRead2) {
                        dot2 = fmaf(mix2[i], d[i], dot2);
                    }
                }
                dot1 += __shfl_xor_sync(0xFFFFFFFFU, dot1, 16);
                dot1 += __shfl_xor_sync(0xFFFFFFFFU, dot1, 8);
                dot1 += __shfl_xor_sync(0xFFFFFFFFU, dot1, 4);
                dot1 += __shfl_xor_sync(0xFFFFFFFFU, dot1, 2);
                dot1 += __shfl_xor_sync(0xFFFFFFFFU, dot1, 1);
                if constexpr (kRead2) {
                    dot2 += __shfl_xor_sync(0xFFFFFFFFU, dot2, 16);
                    dot2 += __shfl_xor_sync(0xFFFFFFFFU, dot2, 8);
                    dot2 += __shfl_xor_sync(0xFFFFFFFFU, dot2, 4);
                    dot2 += __shfl_xor_sync(0xFFFFFFFFU, dot2, 2);
                    dot2 += __shfl_xor_sync(0xFFFFFFFFU, dot2, 1);
                }
                if (lane == 0U) {
                    s_sq1[wid] = dot1;
                    if constexpr (kRead2) {
                        s_sq2[wid] = dot2;
                    }
                }
                __syncthreads();
                if (wid == 0U) {
                    float v1 = (lane < 12U) ? s_sq1[lane] : 0.0f;
                    v1 += __shfl_xor_sync(0xFFFFFFFFU, v1, 16);
                    v1 += __shfl_xor_sync(0xFFFFFFFFU, v1, 8);
                    v1 += __shfl_xor_sync(0xFFFFFFFFU, v1, 4);
                    v1 += __shfl_xor_sync(0xFFFFFFFFU, v1, 2);
                    v1 += __shfl_xor_sync(0xFFFFFFFFU, v1, 1);
                    if (lane == 0U) {
                        s_rstd[0] = v1 * glp_alphas_ptr[r];
                    }
                } else if (kRead2 && wid == 1U) {
                    float v2 = (lane < 12U) ? s_sq2[lane] : 0.0f;
                    v2 += __shfl_xor_sync(0xFFFFFFFFU, v2, 16);
                    v2 += __shfl_xor_sync(0xFFFFFFFFU, v2, 8);
                    v2 += __shfl_xor_sync(0xFFFFFFFFU, v2, 4);
                    v2 += __shfl_xor_sync(0xFFFFFFFFU, v2, 2);
                    v2 += __shfl_xor_sync(0xFFFFFFFFU, v2, 1);
                    if (lane == 0U) {
                        s_rstd[1] = v2 * glp_alphas_ptr[r];
                    }
                }
                __syncthreads();
                const float coeff1 = s_rstd[0];
                const float coeff2 = kRead2 ? s_rstd[1] : 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    mix1[i] = fmaf(-coeff1, d[i], mix1[i]);
                    if constexpr (kRead2) {
                        mix2[i] = fmaf(-coeff2, d[i], mix2[i]);
                    }
                }
                __syncthreads();
            }
        }
    }

    float sq1 = 0.0f;
    float sq2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        mix1[i] = bf16_u16_to_f32(f32_to_bf16_u16(mix1[i]));
        sq1 = fmaf(mix1[i], mix1[i], sq1);
        if constexpr (kRead2) {
            mix2[i] = bf16_u16_to_f32(f32_to_bf16_u16(mix2[i]));
            sq2 = fmaf(mix2[i], mix2[i], sq2);
        }
    }

    sq1 += __shfl_xor_sync(0xFFFFFFFFU, sq1, 16);
    sq1 += __shfl_xor_sync(0xFFFFFFFFU, sq1, 8);
    sq1 += __shfl_xor_sync(0xFFFFFFFFU, sq1, 4);
    sq1 += __shfl_xor_sync(0xFFFFFFFFU, sq1, 2);
    sq1 += __shfl_xor_sync(0xFFFFFFFFU, sq1, 1);
    if constexpr (kRead2) {
        sq2 += __shfl_xor_sync(0xFFFFFFFFU, sq2, 16);
        sq2 += __shfl_xor_sync(0xFFFFFFFFU, sq2, 8);
        sq2 += __shfl_xor_sync(0xFFFFFFFFU, sq2, 4);
        sq2 += __shfl_xor_sync(0xFFFFFFFFU, sq2, 2);
        sq2 += __shfl_xor_sync(0xFFFFFFFFU, sq2, 1);
    }

    if (lane == 0U) {
        s_sq1[wid] = sq1;
        if constexpr (kRead2) {
            s_sq2[wid] = sq2;
        }
    }
    __syncthreads();

    if (wid == 0U) {
        float v1 = (lane < 12U) ? s_sq1[lane] : 0.0f;
        v1 += __shfl_xor_sync(0xFFFFFFFFU, v1, 16);
        v1 += __shfl_xor_sync(0xFFFFFFFFU, v1, 8);
        v1 += __shfl_xor_sync(0xFFFFFFFFU, v1, 4);
        v1 += __shfl_xor_sync(0xFFFFFFFFU, v1, 2);
        v1 += __shfl_xor_sync(0xFFFFFFFFU, v1, 1);
        if (lane == 0U) {
            s_rstd[0] = rsqrtf(__fdiv_rn(v1, 3072.0f) + eps1);
        }
    } else if (kRead2 && wid == 1U) {
        float v2 = (lane < 12U) ? s_sq2[lane] : 0.0f;
        v2 += __shfl_xor_sync(0xFFFFFFFFU, v2, 16);
        v2 += __shfl_xor_sync(0xFFFFFFFFU, v2, 8);
        v2 += __shfl_xor_sync(0xFFFFFFFFU, v2, 4);
        v2 += __shfl_xor_sync(0xFFFFFFFFU, v2, 2);
        v2 += __shfl_xor_sync(0xFFFFFFFFU, v2, 1);
        if (lane == 0U) {
            s_rstd[1] = rsqrtf(__fdiv_rn(v2, 3072.0f) + eps2);
        }
    }
    __syncthreads();

    wide_rmsnorm_epilogue_3072<kQuant1>(
        mix1, s_rstd[0], weight1_ptr, out1_ptr, out1_row_stride, q1_ptr, scale1_ptr, row, tid, store1
    );
    if constexpr (kRead2) {
        wide_rmsnorm_epilogue_3072<kQuant2>(
            mix2, s_rstd[1], weight2_ptr, out2_ptr, out2_row_stride, q2_ptr, scale2_ptr, row, tid, store2
        );
    }
}

void wide_write_read_rmsnorm_mxfp8_op(
    torch::Tensor streams,
    std::optional<torch::Tensor> update,
    std::optional<torch::Tensor> extra_update,
    std::optional<torch::Tensor> write_logit,
    std::optional<torch::Tensor> retention_logit,
    double max_forget,
    torch::Tensor read_logit1,
    torch::Tensor weight1,
    double eps1,
    bool store_normed1,
    bool quantize1,
    torch::Tensor out1,
    torch::Tensor q1,
    torch::Tensor scale1,
    std::optional<torch::Tensor> read_logit2,
    std::optional<torch::Tensor> weight2,
    double eps2,
    bool store_normed2,
    bool quantize2,
    torch::Tensor out2,
    torch::Tensor q2,
    torch::Tensor scale2,
    torch::Tensor new_streams,
    std::optional<torch::Tensor> glp_dirs = std::nullopt,
    std::optional<torch::Tensor> glp_alphas = std::nullopt,
    std::optional<torch::Tensor> glp_rows = std::nullopt
) {
    const int64_t M = streams.size(0);
    if (M == 0) return;
    TORCH_CHECK(streams.is_cuda() && streams.scalar_type() == torch::kBFloat16, "streams must be CUDA bfloat16");
    TORCH_CHECK(streams.size(1) == 9216 && weight1.size(0) == 3072, "wide_write_read_rmsnorm_mxfp8 expects 3x3072");

    const bool do_write = update.has_value();
    const bool has_extra = do_write && extra_update.has_value();
    const bool do_read2 = read_logit2.has_value();
    const bool q2_active = do_read2 && quantize2;
    const bool s2_active = do_read2 && store_normed2;

    const uint32_t num_tokens = static_cast<uint32_t>(M);
    const uint32_t grid_rows =
        (quantize1 || q2_active) ? (((num_tokens + 127U) / 128U) * 128U) : num_tokens;

    const int dev = streams.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();

    const uint16_t* streams_p = reinterpret_cast<const uint16_t*>(streams.data_ptr());
    const float* rl1_p = read_logit1.data_ptr<float>();
    const uint16_t* w1_p = reinterpret_cast<const uint16_t*>(weight1.data_ptr());
    uint16_t* out1_p = store_normed1 ? reinterpret_cast<uint16_t*>(out1.data_ptr()) : nullptr;
    uint8_t* q1_p = quantize1 ? reinterpret_cast<uint8_t*>(q1.data_ptr()) : nullptr;
    uint8_t* sc1_p = quantize1 ? scale1.data_ptr<uint8_t>() : nullptr;

    const float* rl2_p = do_read2 ? read_logit2->data_ptr<float>() : rl1_p;
    const uint16_t* w2_p = do_read2 ? reinterpret_cast<const uint16_t*>(weight2->data_ptr()) : w1_p;
    uint16_t* out2_p = s2_active ? reinterpret_cast<uint16_t*>(out2.data_ptr()) : nullptr;
    uint8_t* q2_p = q2_active ? reinterpret_cast<uint8_t*>(q2.data_ptr()) : nullptr;
    uint8_t* sc2_p = q2_active ? scale2.data_ptr<uint8_t>() : nullptr;

    const uint16_t* upd_p = do_write ? reinterpret_cast<const uint16_t*>(update->data_ptr()) : nullptr;
    const uint16_t* ex_p = has_extra ? reinterpret_cast<const uint16_t*>(extra_update->data_ptr()) : nullptr;
    const float* wl_p = do_write ? write_logit->data_ptr<float>() : nullptr;
    const float* retl_p = do_write ? retention_logit->data_ptr<float>() : nullptr;
    uint16_t* ns_p = do_write ? reinterpret_cast<uint16_t*>(new_streams.data_ptr()) : nullptr;

    const int64_t st_stride = streams.stride(0);
    const int64_t o1_stride = store_normed1 ? out1.stride(0) : 0;
    const int64_t o2_stride = s2_active ? out2.stride(0) : 0;
    const int64_t up_stride = do_write ? update->stride(0) : 0;
    const int64_t ex_stride = has_extra ? extra_update->stride(0) : 0;

    const bool has_glp = glp_dirs.has_value() && glp_alphas.has_value() && glp_rows.has_value();
    const float* glp_dirs_p = nullptr;
    const float* glp_alphas_p = nullptr;
    const int32_t* glp_rows_p = nullptr;
    int glp_rank = 0;
    if (has_glp) {
        TORCH_CHECK(
            glp_dirs->is_cuda() && glp_dirs->get_device() == dev
                && glp_dirs->scalar_type() == torch::kFloat32 && glp_dirs->is_contiguous(),
            "glp_dirs must be contiguous CUDA float32 on same device as streams"
        );
        TORCH_CHECK(
            glp_dirs->dim() == 2 && glp_dirs->size(0) > 0 && glp_dirs->size(1) == 3072,
            "glp_dirs must have shape [rank>0, 3072]"
        );
        TORCH_CHECK(
            glp_alphas->is_cuda() && glp_alphas->get_device() == dev
                && glp_alphas->scalar_type() == torch::kFloat32 && glp_alphas->is_contiguous(),
            "glp_alphas must be contiguous CUDA float32 on same device as streams"
        );
        TORCH_CHECK(
            glp_rows->is_cuda() && glp_rows->get_device() == dev
                && glp_rows->scalar_type() == torch::kInt32 && glp_rows->is_contiguous(),
            "glp_rows must be contiguous CUDA int32 on same device as streams"
        );
        TORCH_CHECK(
            glp_rows->size(0) >= M,
            "glp_rows length must be >= num_tokens"
        );
        glp_rank = static_cast<int>(glp_dirs->size(0));
        TORCH_CHECK(glp_alphas->dim() == 1 && glp_alphas->size(0) == glp_rank, "glp_alphas length must match glp_rank");
        glp_dirs_p = glp_dirs->data_ptr<float>();
        glp_alphas_p = glp_alphas->data_ptr<float>();
        glp_rows_p = glp_rows->data_ptr<int32_t>();
    }

    auto launch = [&](auto w_tag, auto q1_tag, auto r2_tag, auto q2_tag) {
        constexpr bool kW = decltype(w_tag)::value;
        constexpr bool kQ1 = decltype(q1_tag)::value;
        constexpr bool kR2 = decltype(r2_tag)::value;
        constexpr bool kQ2 = decltype(q2_tag)::value;
        if (has_glp) {
            sm121_wide_write_read_rmsnorm_mxfp8_kernel<kW, kQ1, kR2, kQ2, true><<<grid_rows, 384, 0, st>>>(
                streams_p, rl1_p, w1_p, out1_p, q1_p, sc1_p,
                rl2_p, w2_p, out2_p, q2_p, sc2_p,
                upd_p, ex_p, wl_p, retl_p, ns_p,
                num_tokens, st_stride, o1_stride, o2_stride, up_stride, ex_stride,
                static_cast<float>(eps1), static_cast<float>(eps2), static_cast<float>(max_forget),
                has_extra, store_normed1, s2_active,
                glp_dirs_p, glp_alphas_p, glp_rows_p, glp_rank
            );
        } else {
            sm121_wide_write_read_rmsnorm_mxfp8_kernel<kW, kQ1, kR2, kQ2, false><<<grid_rows, 384, 0, st>>>(
                streams_p, rl1_p, w1_p, out1_p, q1_p, sc1_p,
                rl2_p, w2_p, out2_p, q2_p, sc2_p,
                upd_p, ex_p, wl_p, retl_p, ns_p,
                num_tokens, st_stride, o1_stride, o2_stride, up_stride, ex_stride,
                static_cast<float>(eps1), static_cast<float>(eps2), static_cast<float>(max_forget),
                has_extra, store_normed1, s2_active,
                nullptr, nullptr, nullptr, 0
            );
        }
    };

    auto dispatch_r2 = [&](auto w_tag, auto q1_tag) {
        if (!do_read2) {
            launch(w_tag, q1_tag, std::false_type{}, std::false_type{});
        } else if (q2_active) {
            launch(w_tag, q1_tag, std::true_type{}, std::true_type{});
        } else {
            launch(w_tag, q1_tag, std::true_type{}, std::false_type{});
        }
    };

    auto dispatch_q1 = [&](auto w_tag) {
        if (quantize1) {
            dispatch_r2(w_tag, std::true_type{});
        } else {
            dispatch_r2(w_tag, std::false_type{});
        }
    };

    if (do_write) {
        dispatch_q1(std::true_type{});
    } else {
        dispatch_q1(std::false_type{});
    }
}

// ============================================================================
// PART 6: SM121 Double-Buffered cp.async Split-K 528B fp8_ds_mla Sparse-MQA
// ============================================================================

constexpr int kSparseMqaDim = 256;
constexpr int kSparseMqaRowBytes = 528;
constexpr int kSparseMqaKvTile = 16;
constexpr int kSparseMqaSplitFloats = 258;  // 256 acc + m_max + l_sum
constexpr int kSparseMqaMaxTokens = 128;
constexpr int kSparseMqaMaxHeads = 16;
constexpr int kSparseMqaMaxTokenSplits = 1024;  // max(M * S) for M=1..128, S in {64,48,32,24,16,8}

M5_DEVICE float4 m5_e4m3x4_to_f4(uint32_t packed) noexcept {
    __nv_fp8x4_e4m3 q;
    q.__x = packed;
    return static_cast<float4>(q);
}

M5_DEVICE void m5_cp_async_ca_16(void* dst_smem, const void* src_gmem) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src_gmem));
#else
    *reinterpret_cast<uint4*>(dst_smem) = *reinterpret_cast<const uint4*>(src_gmem);
#endif
}

M5_DEVICE void m5_cp_async_commit() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
M5_DEVICE void m5_cp_async_wait() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

template <int kWarps, int kSplits>
__global__ void __launch_bounds__(kWarps * 32, (kWarps == 8 ? 3 : 2)) sm121_sparse_mqa_fp8_splitk_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint8_t* __restrict__ kv_u8,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ topk_length,
    float* __restrict__ split_buf,
    int seq_kv,
    int n_heads,
    int index_topk,
    int64_t stride_q_tok,
    int64_t stride_q_head,
    int64_t stride_kv_row,
    int64_t stride_idx_tok,
    float sm_scale,
    bool kv_aligned16
) {
    __shared__ __align__(16) uint32_t s_kv[2][kSparseMqaKvTile][136];
    __shared__ int32_t s_valid[2][kSparseMqaKvTile];

    const int split = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t c0 = lane * 4U;
    const uint32_t c1 = 128U + lane * 4U;
    const bool head_active = (static_cast<int>(warp) < n_heads);

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    float q4 = 0.0f, q5 = 0.0f, q6 = 0.0f, q7 = 0.0f;
    if (head_active) {
        const uint16_t* q_row =
            q_bf16 + static_cast<int64_t>(tok) * stride_q_tok + static_cast<int64_t>(warp) * stride_q_head;
        q0 = bf16_u16_to_f32(q_row[c0 + 0U]) * sm_scale;
        q1 = bf16_u16_to_f32(q_row[c0 + 1U]) * sm_scale;
        q2 = bf16_u16_to_f32(q_row[c0 + 2U]) * sm_scale;
        q3 = bf16_u16_to_f32(q_row[c0 + 3U]) * sm_scale;
        q4 = bf16_u16_to_f32(q_row[c1 + 0U]) * sm_scale;
        q5 = bf16_u16_to_f32(q_row[c1 + 1U]) * sm_scale;
        q6 = bf16_u16_to_f32(q_row[c1 + 2U]) * sm_scale;
        q7 = bf16_u16_to_f32(q_row[c1 + 3U]) * sm_scale;
    }

    int eff_len = index_topk;
    if (topk_length != nullptr) {
        const int vl = topk_length[tok];
        if (vl < eff_len) eff_len = vl;
    }
    if (eff_len < 0) eff_len = 0;

    const int32_t* sel = indices + static_cast<int64_t>(tok) * stride_idx_tok;
    const int per_split = (eff_len > 0) ? (((eff_len + kSplits - 1) / kSplits + 15) & ~15) : 0;
    const int i_begin = split * per_split;
    const int i_end = (i_begin + per_split < eff_len) ? (i_begin + per_split) : eff_len;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    auto issue_tile = [&](int buf, int tile_base) {
        #pragma unroll
        for (int r_step = 0; r_step < kSparseMqaKvTile; r_step += kWarps) {
            const int k = r_step + static_cast<int>(warp);
            const int idx = tile_base + k;
            const int32_t sl = (idx < i_end) ? sel[idx] : -1;
            const bool ok = (sl >= 0 && sl < seq_kv);
            if (lane == 0U) {
                s_valid[buf][k] = ok ? 1 : 0;
            }
            if (ok) {
                const uint8_t* src = kv_u8 + static_cast<int64_t>(sl) * stride_kv_row;
                if (kv_aligned16) {
                    m5_cp_async_ca_16(&s_kv[buf][k][lane * 4U], src + lane * 16U);
                    if (lane == 0U) {
                        m5_cp_async_ca_16(&s_kv[buf][k][128U], src + 512U);
                    }
                } else {
                    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src);
                    s_kv[buf][k][lane] = __ldcs(src32 + lane);
                    s_kv[buf][k][32U + lane] = __ldcs(src32 + 32U + lane);
                    s_kv[buf][k][64U + lane] = __ldcs(src32 + 64U + lane);
                    s_kv[buf][k][96U + lane] = __ldcs(src32 + 96U + lane);
                    if (lane < 4U) {
                        s_kv[buf][k][128U + lane] = __ldcs(src32 + 128U + lane);
                    }
                }
            }
        }
        if (kv_aligned16) {
            m5_cp_async_commit();
        }
    };

    auto process_tile = [&](int buf, int tile_n) {
        for (int k = 0; k < tile_n; ++k) {
            if (s_valid[buf][k] == 0) continue;
            const uint32_t* row32 = s_kv[buf][k];
            const float sk0 = __uint_as_float(row32[128]);
            const float sk1 = __uint_as_float(row32[129]);
            const float sv0 = __uint_as_float(row32[130]);
            const float sv1 = __uint_as_float(row32[131]);

            const float4 kf0 = m5_e4m3x4_to_f4(row32[lane]);
            const float4 kf1 = m5_e4m3x4_to_f4(row32[32U + lane]);
            float score = (q0 * kf0.x + q1 * kf0.y + q2 * kf0.z + q3 * kf0.w) * sk0 +
                          (q4 * kf1.x + q5 * kf1.y + q6 * kf1.z + q7 * kf1.w) * sk1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                score += __shfl_xor_sync(0xFFFFFFFFU, score, off);
            }

            const float4 vf0 = m5_e4m3x4_to_f4(row32[64U + lane]);
            const float4 vf1 = m5_e4m3x4_to_f4(row32[96U + lane]);
            if (score > m_max) {
                const float alpha = (m_max == -INFINITY) ? 0.0f : __expf(m_max - score);
                a0 = fmaf(a0, alpha, sv0 * vf0.x);
                a1 = fmaf(a1, alpha, sv0 * vf0.y);
                a2 = fmaf(a2, alpha, sv0 * vf0.z);
                a3 = fmaf(a3, alpha, sv0 * vf0.w);
                a4 = fmaf(a4, alpha, sv1 * vf1.x);
                a5 = fmaf(a5, alpha, sv1 * vf1.y);
                a6 = fmaf(a6, alpha, sv1 * vf1.z);
                a7 = fmaf(a7, alpha, sv1 * vf1.w);
                l_sum = fmaf(l_sum, alpha, 1.0f);
                m_max = score;
            } else {
                const float beta = __expf(score - m_max);
                const float bv0 = beta * sv0;
                const float bv1 = beta * sv1;
                a0 = fmaf(bv0, vf0.x, a0);
                a1 = fmaf(bv0, vf0.y, a1);
                a2 = fmaf(bv0, vf0.z, a2);
                a3 = fmaf(bv0, vf0.w, a3);
                a4 = fmaf(bv1, vf1.x, a4);
                a5 = fmaf(bv1, vf1.y, a5);
                a6 = fmaf(bv1, vf1.z, a6);
                a7 = fmaf(bv1, vf1.w, a7);
                l_sum += beta;
            }
        }
    };

    const int n_tiles = (i_end > i_begin) ? ((i_end - i_begin + 15) >> 4) : 0;
    if (n_tiles > 0) {
        int cur = 0;
        issue_tile(0, i_begin);
        if (kv_aligned16) {
            m5_cp_async_wait<0>();
        }
        __syncthreads();

        for (int t = 0; t < n_tiles; ++t) {
            const bool has_nxt = (t + 1 < n_tiles);
            if (has_nxt) {
                issue_tile(cur ^ 1, i_begin + ((t + 1) << 4));
            }
            const int rem = i_end - (i_begin + (t << 4));
            const int tile_n = (rem < kSparseMqaKvTile) ? rem : kSparseMqaKvTile;
            process_tile(cur, tile_n);
            if (has_nxt) {
                if (kv_aligned16) {
                    m5_cp_async_wait<0>();
                }
                __syncthreads();
                cur ^= 1;
            }
        }
    }

    if (!head_active) return;
    float* dst = split_buf + ((static_cast<size_t>(tok) * n_heads + warp) * kSplits + split) * kSparseMqaSplitFloats;
    dst[c0 + 0U] = a0;
    dst[c0 + 1U] = a1;
    dst[c0 + 2U] = a2;
    dst[c0 + 3U] = a3;
    dst[c1 + 0U] = a4;
    dst[c1 + 1U] = a5;
    dst[c1 + 2U] = a6;
    dst[c1 + 3U] = a7;
    if (lane == 0U) {
        dst[kSparseMqaDim] = m_max;
        dst[kSparseMqaDim + 1] = l_sum;
    }
}

template <int kSplits>
__global__ void __launch_bounds__(256, 2) sm121_sparse_mqa_fp8_reduce_kernel(
    const float* __restrict__ split_buf,
    uint16_t* __restrict__ out_bf16,
    int n_heads,
    int64_t stride_o_tok,
    int64_t stride_o_head
) {
    const int head = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    const float* base = split_buf + (static_cast<size_t>(tok) * n_heads + head) * kSplits * kSparseMqaSplitFloats;
    float gm = -INFINITY;
    #pragma unroll
    for (int s = 0; s < kSplits; ++s) {
        gm = fmaxf(gm, base[s * kSparseMqaSplitFloats + kSparseMqaDim]);
    }
    float gl = 0.0f;
    float ga = 0.0f;
    #pragma unroll
    for (int s = 0; s < kSplits; ++s) {
        const float* row = base + s * kSparseMqaSplitFloats;
        const float sl = row[kSparseMqaDim + 1];
        if (sl > 0.0f) {
            const float fac = __expf(row[kSparseMqaDim] - gm);
            gl = fmaf(sl, fac, gl);
            ga = fmaf(row[tid], fac, ga);
        }
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    out_bf16[static_cast<int64_t>(tok) * stride_o_tok + static_cast<int64_t>(head) * stride_o_head + tid] =
        f32_to_bf16_u16(ga * inv_l);
}

struct DeviceSparseMqaWorkspace {
    int device_idx = -1;
    int64_t cap_floats = 0;
    torch::Tensor split_buf;

    void ensure(int dev, int64_t max_tokens, int64_t max_heads) {
        const int64_t clamped_heads = std::min<int64_t>(std::max<int64_t>(max_heads, 8), kSparseMqaMaxHeads);
        const int64_t max_ts = std::max<int64_t>(static_cast<int64_t>(kSparseMqaMaxTokenSplits), max_tokens * 8);
        const int64_t req_floats = max_ts * clamped_heads * kSparseMqaSplitFloats;
        if (device_idx == dev && req_floats <= cap_floats) {
            return;
        }
        cudaStream_t cur_st = c10::cuda::getCurrentCUDAStream(dev).stream();
        TORCH_CHECK(
            !is_stream_capturing(cur_st),
            "SparseMQA native workspace must be reserved before CUDA Graph capture"
        );
        split_buf = torch::empty(
            {req_floats},
            torch::TensorOptions().device(torch::kCUDA, dev).dtype(torch::kFloat32)
        );
        device_idx = dev;
        cap_floats = req_floats;
    }
};

DeviceSparseMqaWorkspace& get_sparse_mqa_workspace(int dev, int64_t max_tokens, int64_t max_heads) {
    static std::mutex mu;
    static DeviceSparseMqaWorkspace workspaces[16];
    TORCH_CHECK(dev >= 0 && dev < 16, "Unsupported CUDA device index: ", dev);
    DeviceSparseMqaWorkspace& ws = workspaces[dev];
    const int64_t clamped_heads = std::min<int64_t>(std::max<int64_t>(max_heads, 8), kSparseMqaMaxHeads);
    const int64_t max_ts = std::max<int64_t>(static_cast<int64_t>(kSparseMqaMaxTokenSplits), max_tokens * 8);
    const int64_t req_floats = max_ts * clamped_heads * kSparseMqaSplitFloats;
    if (ws.device_idx != dev || req_floats > ws.cap_floats) {
        std::lock_guard<std::mutex> lock(mu);
        ws.ensure(dev, max_tokens, max_heads);
    }
    return ws;
}

void sparse_mqa_reserve_workspace_op(int64_t max_tokens, int64_t max_heads, c10::Device device) {
    const int dev = device.has_index() ? device.index() : c10::cuda::current_device();
    c10::cuda::CUDAGuard guard(dev);
    (void)get_sparse_mqa_workspace(dev, max_tokens, max_heads);
}

template <int kWarps, int kSplits>
inline void launch_sparse_mqa_splitk_pair(
    const uint16_t* q_ptr,
    const uint8_t* kv_ptr,
    const int32_t* idx_ptr,
    const int32_t* len_ptr,
    float* split_ptr,
    uint16_t* out_ptr,
    int s_q,
    int seq_kv,
    int h_q,
    int index_topk,
    int64_t stride_q_tok,
    int64_t stride_q_head,
    int64_t stride_kv_row,
    int64_t stride_idx_tok,
    int64_t stride_o_tok,
    int64_t stride_o_head,
    float sm_scale,
    bool kv_aligned16,
    cudaStream_t st
) {
    const dim3 grid_split(static_cast<uint32_t>(kSplits), static_cast<uint32_t>(s_q), 1U);
    sm121_sparse_mqa_fp8_splitk_kernel<kWarps, kSplits><<<grid_split, kWarps * 32, 0, st>>>(
        q_ptr, kv_ptr, idx_ptr, len_ptr, split_ptr,
        seq_kv, h_q, index_topk,
        stride_q_tok, stride_q_head, stride_kv_row, stride_idx_tok,
        sm_scale, kv_aligned16
    );
    const dim3 grid_red(static_cast<uint32_t>(h_q), static_cast<uint32_t>(s_q), 1U);
    sm121_sparse_mqa_fp8_reduce_kernel<kSplits><<<grid_red, 256, 0, st>>>(
        split_ptr, out_ptr, h_q, stride_o_tok, stride_o_head
    );
}

// Wave 4B-2: Native SM121 Multi-Token Shared-KV Tensor Core Paged Sparse-MQA Prefill Kernel.
//   - Puts gathered 32-row FP8 KV tile on `m16` (A) and 8-head Q on `n8` (B) of `mma.m16n8k16.f32.bf16.bf16.f32`
//     for 100% Tensor Core utilization at TP=2 (h_q=8) & TP=1 (h_q=16), eliminating Triton's 50% BLOCK_H=16 waste.
//   - Uses 1-cycle `__byte_perm` (`PRMT`) exact 0-ULP E4M3-derived FP32 -> BF16x2 packing.
//   - Uses column-bijection `d_local = group*8 + bit3*4 + mt` on `V^T [64, 32] x P^T [32, 8]` so 8 vectorized
//     `uint32_t` SMEM loads feed all 4 `m16n8k16` MMAs per warp with only 16 FP32 accumulator registers/thread.
constexpr int kSparseMqaPrefillTileN = 32;

M5_DEVICE uint32_t m5_exact_e4m3f2_to_bf16x2(float lo, float hi) noexcept {
    // Every finite E4M3 value has only 3 mantissa bits -> low 16 bits of IEEE FP32 are identically 0x0000!
    return __byte_perm(__float_as_uint(lo), __float_as_uint(hi), 0x7632U);
}

// Direct 0-ULP E4M3x2 -> BF16x2 widening (exact across all 254 finite E4M3 values incl. subnormals & +/-0).
M5_DEVICE uint32_t m5_e4m3x2_to_bf16x2(uint32_t two_e4m3) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t h2;
    asm("{.reg .b16 lo; cvt.u16.u32 lo, %1; cvt.rn.f16x2.e4m3x2 %0, lo;}" : "=r"(h2) : "r"(two_e4m3));
    uint16_t b0, b1;
    asm("cvt.rn.bf16.f16 %0, %1;" : "=h"(b0) : "h"(static_cast<uint16_t>(h2 & 0xFFFFU)));
    asm("cvt.rn.bf16.f16 %0, %1;" : "=h"(b1) : "h"(static_cast<uint16_t>(h2 >> 16)));
    return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
#else
    const float4 f = m5_e4m3x4_to_f4(two_e4m3 & 0xFFFFU);
    return m5_exact_e4m3f2_to_bf16x2(f.x, f.y);
#endif
}

M5_DEVICE void m5_mma_bf16_m16n8k16(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1
) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
    );
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

inline bool sparse_mqa_fp8_qk_enabled() {
    const char* env = std::getenv("SPARK_M5_SPARSE_MQA_FP8_QK");
    if (!env || env[0] == '\0') return false;
    return !(env[0] == '0' || env[0] == 'f' || env[0] == 'F');
}

M5_DEVICE void m5_mma_e4m3_m16n8k32(
    float (&d)[4],
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1
) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
#endif
}

M5_DEVICE uint32_t m5_pack_f4_to_e4m3x4(
    float f0, float f1, float f2, float f3, float quant_scale
) noexcept {
    float q[4] = {f0 * quant_scale, f1 * quant_scale, f2 * quant_scale, f3 * quant_scale};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (q[i] > 448.0f) q[i] = 448.0f;
        if (q[i] < -448.0f) q[i] = -448.0f;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint16_t p01 = 0U, p23 = 0U;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p01) : "f"(q[1]), "f"(q[0]));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p23) : "f"(q[3]), "f"(q[2]));
    return static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p23) << 16);
#else
    return static_cast<uint32_t>(f32_to_fp8_e4m3_rtne(q[0])) |
           (static_cast<uint32_t>(f32_to_fp8_e4m3_rtne(q[1])) << 8) |
           (static_cast<uint32_t>(f32_to_fp8_e4m3_rtne(q[2])) << 16) |
           (static_cast<uint32_t>(f32_to_fp8_e4m3_rtne(q[3])) << 24);
#endif
}

struct alignas(16) Sm121SparseMqaPrefillSmem {
    uint32_t s_kv[2][kSparseMqaPrefillTileN][132];  // 33,792 B (132 words = 528B, +4 bank skew per row!)
    int32_t s_valid[2][kSparseMqaPrefillTileN];     //    256 B
    union {
        uint16_t s_q[8][264];                       //  4,224 B (BF16-QK: 256 cols + 8 bank-skew pad)
        uint32_t s_q_fp8[8][66];                    //  2,112 B (FP8-QK: 64 u32 = 256 e4m3 + 2 pad)
    };
    float s_qk_part[2][8][36];                      //  2,304 B
    uint16_t s_p0[8][36];                           //    576 B
    uint16_t s_p1[8][36];                           //    576 B
    float s_emax[8];                                //     32 B
    float s_esum[8];                                //     32 B
    float s_rescale[8];                             //     32 B
    float s_q_scale[8][2];                          //     64 B (FP8-QK per-head, per-128d-half scale)
};
// Keep Q staged in SMEM (41,888 B <= 49,152 B -> 2 CTAs/SM, ~116 regs vs 143 regs) and
// preserve cp.async.ca (L1 + 24 MiB L2 normal LRU, never L2::evict_first) for KV reuse!
static_assert(sizeof(Sm121SparseMqaPrefillSmem) <= 49152, "Sm121SparseMqaPrefillSmem must fit 2 CTAs/SM in static SMEM");

template <bool kFp8Qk = false>
__global__ void __launch_bounds__(128, 2) sm121_sparse_mqa_fp8_tc_prefill_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint8_t* __restrict__ kv_u8,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ topk_length,
    uint16_t* __restrict__ out_bf16,
    int seq_kv,
    int n_heads,
    int index_topk,
    int64_t stride_q_tok,
    int64_t stride_q_head,
    int64_t stride_kv_row,
    int64_t stride_idx_tok,
    int64_t stride_o_tok,
    int64_t stride_o_head,
    float sm_scale_log2,
    bool kv_aligned16
) {
    __shared__ Sm121SparseMqaPrefillSmem sm;

    const int64_t tok = static_cast<int64_t>(blockIdx.x);
    const int head_base = static_cast<int>(blockIdx.y) * 8;
    const int valid_heads = ((n_heads - head_base) < 8) ? (n_heads - head_base) : 8;
    if (valid_heads <= 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t group = lane >> 2;
    const uint32_t tig = lane & 3U;

    int eff_len = index_topk;
    if (topk_length != nullptr) {
        const int tl = topk_length[tok];
        if (tl < eff_len) eff_len = tl;
    }
    if (eff_len < 0) eff_len = 0;

    // Stage 8 query heads [8, 256] into SMEM once (zero live Q registers across the 64-tile loop!)
    const uint16_t* q_tok = q_bf16 + tok * stride_q_tok;
    if constexpr (!kFp8Qk) {
        for (uint32_t idx = tid; idx < 8U * 32U; idx += 128U) {
            const int h = static_cast<int>(idx >> 5);
            const uint32_t c8 = (idx & 31U) << 3;
            uint16_t* dst = &sm.s_q[h][c8];
            if (h < valid_heads) {
                const uint16_t* src = q_tok + static_cast<int64_t>(head_base + h) * stride_q_head + c8;
                if ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL) {
                    uint4 tmp;
                    __builtin_memcpy(&tmp, src, sizeof(uint4));
                    __builtin_memcpy(dst, &tmp, sizeof(uint4));
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dst[i] = src[i];
                }
            } else {
                const uint4 z = make_uint4(0U, 0U, 0U, 0U);
                __builtin_memcpy(dst, &z, sizeof(uint4));
            }
        }
    } else {
        // 128 threads = 8 heads x 2 d-halves (128 cols each) x 8 threads (16 cols/thread)
        const int h = static_cast<int>(tid >> 4);
        const uint32_t d_half_q = (tid >> 3) & 1U;
        const uint32_t sub8 = tid & 7U;
        const uint32_t col0 = d_half_q * 128U + sub8 * 16U;
        float qf[16];
        float q_amax = 0.0f;
        if (h < valid_heads) {
            const uint16_t* src = q_tok + static_cast<int64_t>(head_base + h) * stride_q_head + col0;
            #pragma unroll
            for (uint32_t i = 0U; i < 16U; ++i) {
                const float v = bf16_u16_to_f32(src[i]);
                qf[i] = v;
                q_amax = fmaxf(q_amax, fabsf(v));
            }
        } else {
            #pragma unroll
            for (uint32_t i = 0U; i < 16U; ++i) qf[i] = 0.0f;
        }
        q_amax = fmaxf(q_amax, __shfl_xor_sync(0xFFFFFFFFU, q_amax, 4));
        q_amax = fmaxf(q_amax, __shfl_xor_sync(0xFFFFFFFFU, q_amax, 2));
        q_amax = fmaxf(q_amax, __shfl_xor_sync(0xFFFFFFFFU, q_amax, 1));
#if defined(__CUDA_ARCH__)
        const float my_sq = (q_amax > 0.0f) ? __fdiv_rn(q_amax, 448.0f) : 1.0f;
        const float q_inv_sc = (q_amax > 0.0f) ? __fdiv_rn(448.0f, q_amax) : 0.0f;
#else
        const float my_sq = (q_amax > 0.0f) ? (q_amax / 448.0f) : 1.0f;
        const float q_inv_sc = (q_amax > 0.0f) ? (448.0f / q_amax) : 0.0f;
#endif
        const uint32_t w_base = d_half_q * 32U + sub8 * 4U;
        #pragma unroll
        for (uint32_t w = 0U; w < 4U; ++w) {
            sm.s_q_fp8[h][w_base + w] = (h < valid_heads)
                ? m5_pack_f4_to_e4m3x4(
                      qf[w * 4U + 0U],
                      qf[w * 4U + 1U],
                      qf[w * 4U + 2U],
                      qf[w * 4U + 3U],
                      q_inv_sc
                  )
                : 0U;
        }
        if (sub8 == 0U) {
            sm.s_q_scale[h][d_half_q] = my_sq;
        }
    }
    if (tid < 8U) {
        sm.s_emax[tid] = -INFINITY;
        sm.s_esum[tid] = 0.0f;
        sm.s_rescale[tid] = 1.0f;
    }

    float o_acc[4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        o_acc[mt][0] = 0.0f;
        o_acc[mt][1] = 0.0f;
        o_acc[mt][2] = 0.0f;
        o_acc[mt][3] = 0.0f;
    }

    const int32_t* idx_row = indices + tok * stride_idx_tok;

    // 128 threads = 32 KV rows x 4 threads/row (zero integer division in cp.async.ca gather!)
    // CRITICAL: Must use cp.async.ca with default L2::evict_normal (NEVER cp.async.cg + L2::evict_first!)
    // so co-resident CTAs share KV tiles in SM L1 and hot DSA top-2048 KV rows stay in GB10's 24 MiB L2!
    const int ld_row = static_cast<int>(tid >> 2);
    const int ld_sub = static_cast<int>(tid & 3U);

    auto issue_tile = [&](int stage, int base_k) {
        const int pos = base_k + ld_row;
        const int32_t g_idx = (pos < eff_len) ? idx_row[pos] : -1;
        const bool ok = (g_idx >= 0 && g_idx < seq_kv);
        if (ld_sub == 0) {
            sm.s_valid[stage][ld_row] = ok ? 1 : 0;
        }
        if (ok) {
            const uint8_t* src_row = kv_u8 + static_cast<int64_t>(g_idx) * stride_kv_row;
            if (kv_aligned16) {
                #pragma unroll
                for (int u4 = ld_sub; u4 < 33; u4 += 4) {
                    m5_cp_async_ca_16(&sm.s_kv[stage][ld_row][u4 * 4], src_row + u4 * 16);
                }
            } else {
                const auto* src32 = reinterpret_cast<const uint32_t*>(src_row);
                for (int w = ld_sub; w < 132; w += 4) {
                    sm.s_kv[stage][ld_row][w] = src32[w];
                }
            }
        } else {
            const uint4 z = make_uint4(0U, 0U, 0U, 0U);
            #pragma unroll
            for (int u4 = ld_sub; u4 < 33; u4 += 4) {
                __builtin_memcpy(&sm.s_kv[stage][ld_row][u4 * 4], &z, sizeof(uint4));
            }
        }
        if (kv_aligned16) {
            m5_cp_async_commit();
        }
    };

    const int n_tiles = (eff_len + kSparseMqaPrefillTileN - 1) / kSparseMqaPrefillTileN;
    if (n_tiles > 0) {
        int cur = 0;
        issue_tile(0, 0);
        if (kv_aligned16) {
            m5_cp_async_wait<0>();
        }
        __syncthreads();

        for (int t = 0; t < n_tiles; ++t) {
            const bool has_nxt = (t + 1 < n_tiles);
            if (has_nxt) {
                issue_tile(cur ^ 1, (t + 1) * kSparseMqaPrefillTileN);
            }

            // Phase 1: Q x K^T via K_half [16, 128] x Q_half^T [128, 8] across all 4 warps
            {
                const uint32_t r_base = (warp >> 1) * 16U;
                const uint32_t d_half = warp & 1U;
                const uint32_t r0 = r_base + group;
                const uint32_t r1 = r0 + 8U;

                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if constexpr (!kFp8Qk) {
                    const uint16_t* k0_u16 = reinterpret_cast<const uint16_t*>(&sm.s_kv[cur][r0][d_half * 32U]);
                    const uint16_t* k1_u16 = reinterpret_cast<const uint16_t*>(&sm.s_kv[cur][r1][d_half * 32U]);
                    const uint32_t q_col_base = d_half * 128U;
                    #pragma unroll
                    for (uint32_t ks = 0U; ks < 8U; ++ks) {
                        const uint32_t w16 = ks * 8U;
                        const uint32_t a_frag[4] = {
                            m5_e4m3x2_to_bf16x2(static_cast<uint32_t>(k0_u16[w16 + tig])),
                            m5_e4m3x2_to_bf16x2(static_cast<uint32_t>(k1_u16[w16 + tig])),
                            m5_e4m3x2_to_bf16x2(static_cast<uint32_t>(k0_u16[w16 + 4U + tig])),
                            m5_e4m3x2_to_bf16x2(static_cast<uint32_t>(k1_u16[w16 + 4U + tig])),
                        };
                        const uint32_t qc = q_col_base + ks * 16U;
                        uint32_t b0 = 0U;
                        uint32_t b1 = 0U;
                        __builtin_memcpy(&b0, &sm.s_q[group][qc + 2U * tig], sizeof(uint32_t));
                        __builtin_memcpy(&b1, &sm.s_q[group][qc + 8U + 2U * tig], sizeof(uint32_t));
                        m5_mma_bf16_m16n8k16(d, a_frag, b0, b1);
                    }

                    const float sk_r0 = sm.s_valid[cur][r0] ? __uint_as_float(sm.s_kv[cur][r0][128U + d_half]) : 0.0f;
                    const float sk_r1 = sm.s_valid[cur][r1] ? __uint_as_float(sm.s_kv[cur][r1][128U + d_half]) : 0.0f;
                    const uint32_t h0 = 2U * tig;
                    const uint32_t h1 = h0 + 1U;
                    sm.s_qk_part[d_half][h0][r0] = d[0] * sk_r0;
                    sm.s_qk_part[d_half][h1][r0] = d[1] * sk_r0;
                    sm.s_qk_part[d_half][h0][r1] = d[2] * sk_r1;
                    sm.s_qk_part[d_half][h1][r1] = d[3] * sk_r1;
                } else {
                    const uint32_t* k0_u32 = &sm.s_kv[cur][r0][d_half * 32U];
                    const uint32_t* k1_u32 = &sm.s_kv[cur][r1][d_half * 32U];
                    const uint32_t q_word_base = d_half * 32U;
                    #pragma unroll
                    for (uint32_t ks = 0U; ks < 4U; ++ks) {
                        const uint32_t w32 = ks * 8U;
                        const uint32_t qb_off = q_word_base + w32 + tig;
                        m5_mma_e4m3_m16n8k32(
                            d,
                            k0_u32[w32 + tig],
                            k1_u32[w32 + tig],
                            k0_u32[w32 + 4U + tig],
                            k1_u32[w32 + 4U + tig],
                            sm.s_q_fp8[group][qb_off],
                            sm.s_q_fp8[group][qb_off + 4U]
                        );
                    }

                    const float sk_r0 = sm.s_valid[cur][r0] ? __uint_as_float(sm.s_kv[cur][r0][128U + d_half]) : 0.0f;
                    const float sk_r1 = sm.s_valid[cur][r1] ? __uint_as_float(sm.s_kv[cur][r1][128U + d_half]) : 0.0f;
                    const uint32_t h0 = 2U * tig;
                    const uint32_t h1 = h0 + 1U;
                    const float sq0 = sm.s_q_scale[h0][d_half];
                    const float sq1 = sm.s_q_scale[h1][d_half];
                    sm.s_qk_part[d_half][h0][r0] = (d[0] * sq0) * sk_r0;
                    sm.s_qk_part[d_half][h1][r0] = (d[1] * sq1) * sk_r0;
                    sm.s_qk_part[d_half][h0][r1] = (d[2] * sq0) * sk_r1;
                    sm.s_qk_part[d_half][h1][r1] = (d[3] * sq1) * sk_r1;
                }
            }
            __syncthreads();

            // Phase 2: Base-2 online softmax across 8 heads (16 threads/head x 2 KV columns/thread = 128 threads)
            {
                const uint32_t h = tid >> 4;
                const uint32_t sub = tid & 15U;
                const uint32_t r0 = sub << 1;
                const uint32_t r1 = r0 + 1U;
                const bool v0 = (sm.s_valid[cur][r0] != 0);
                const bool v1 = (sm.s_valid[cur][r1] != 0);
                const float s0 = v0 ? ((sm.s_qk_part[0][h][r0] + sm.s_qk_part[1][h][r0]) * sm_scale_log2) : -INFINITY;
                const float s1 = v1 ? ((sm.s_qk_part[0][h][r1] + sm.s_qk_part[1][h][r1]) * sm_scale_log2) : -INFINITY;

                float t_max = fmaxf(s0, s1);
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    t_max = fmaxf(t_max, __shfl_xor_sync(0xFFFFFFFFU, t_max, off));
                }

                const float old_max = sm.s_emax[h];
                const float old_sum = sm.s_esum[h];
                float n_max = old_max;
                float rs = 1.0f;
                float p0 = 0.0f;
                float p1 = 0.0f;
                float n_sum = old_sum;

                if (t_max > -INFINITY) {
                    n_max = fmaxf(old_max, t_max);
                    rs = (old_max == -INFINITY) ? 0.0f : exp2f(old_max - n_max);
                    p0 = v0 ? exp2f(s0 - n_max) : 0.0f;
                    p1 = v1 ? exp2f(s1 - n_max) : 0.0f;
                    float p_sum = p0 + p1;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        p_sum += __shfl_xor_sync(0xFFFFFFFFU, p_sum, off);
                    }
                    n_sum = fmaf(old_sum, rs, p_sum);
                }

                if (sub == 0U) {
                    sm.s_emax[h] = n_max;
                    sm.s_esum[h] = n_sum;
                    sm.s_rescale[h] = rs;
                }

                const float sv0_0 = v0 ? __uint_as_float(sm.s_kv[cur][r0][130]) : 0.0f;
                const float sv1_0 = v0 ? __uint_as_float(sm.s_kv[cur][r0][131]) : 0.0f;
                const float sv0_1 = v1 ? __uint_as_float(sm.s_kv[cur][r1][130]) : 0.0f;
                const float sv1_1 = v1 ? __uint_as_float(sm.s_kv[cur][r1][131]) : 0.0f;

                sm.s_p0[h][r0] = f32_to_bf16_u16(p0 * sv0_0);
                sm.s_p0[h][r1] = f32_to_bf16_u16(p1 * sv0_1);
                sm.s_p1[h][r0] = f32_to_bf16_u16(p0 * sv1_0);
                sm.s_p1[h][r1] = f32_to_bf16_u16(p1 * sv1_1);
            }
            __syncthreads();

            // Phase 3: Permuted V^T [64, 32] x P^T [32, 8] across all 4 warps (64 D-cols/warp, 8 MMAs/warp)
            {
                const float rs0 = sm.s_rescale[2U * tig];
                const float rs1 = sm.s_rescale[2U * tig + 1U];
                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    o_acc[mt][0] *= rs0;
                    o_acc[mt][1] *= rs1;
                    o_acc[mt][2] *= rs0;
                    o_acc[mt][3] *= rs1;
                }

                const uint32_t v_word_base = 64U + warp * 16U + group * 2U;
                const uint16_t (*s_p_use)[36] = (warp < 2U) ? sm.s_p0 : sm.s_p1;

                #pragma unroll
                for (uint32_t ks = 0U; ks < 2U; ++ks) {
                    const uint32_t r0 = ks * 16U + 2U * tig;
                    const uint32_t r1 = r0 + 8U;
                    uint32_t b0 = 0U;
                    uint32_t b1 = 0U;
                    __builtin_memcpy(&b0, &s_p_use[group][r0], sizeof(uint32_t));
                    __builtin_memcpy(&b1, &s_p_use[group][r1], sizeof(uint32_t));

                    const uint32_t ve0_a = sm.s_kv[cur][r0     ][v_word_base + 0U];
                    const uint32_t vo0_a = sm.s_kv[cur][r0 + 1U][v_word_base + 0U];
                    const uint32_t ve1_a = sm.s_kv[cur][r0     ][v_word_base + 1U];
                    const uint32_t vo1_a = sm.s_kv[cur][r0 + 1U][v_word_base + 1U];
                    const uint32_t ve0_b = sm.s_kv[cur][r1     ][v_word_base + 0U];
                    const uint32_t vo0_b = sm.s_kv[cur][r1 + 1U][v_word_base + 0U];
                    const uint32_t ve1_b = sm.s_kv[cur][r1     ][v_word_base + 1U];
                    const uint32_t vo1_b = sm.s_kv[cur][r1 + 1U][v_word_base + 1U];

                    {
                        const uint32_t af0[4] = {
                            m5_e4m3x2_to_bf16x2(__byte_perm(ve0_a, vo0_a, 0x4040U)),
                            m5_e4m3x2_to_bf16x2(__byte_perm(ve1_a, vo1_a, 0x4040U)),
                            m5_e4m3x2_to_bf16x2(__byte_perm(ve0_b, vo0_b, 0x4040U)),
                            m5_e4m3x2_to_bf16x2(__byte_perm(ve1_b, vo1_b, 0x4040U)),
                        };
                        m5_mma_bf16_m16n8k16(o_acc[0], af0, b0, b1);
                    }
                    {
                        const uint32_t af1[4] = {
                            m5_e4m3x2_to_bf16x2(__byte_perm(ve0_a, vo0_a, 0x5151U)),
                            m5_e4m3x2_to_bf16x2(__byte_perm(ve1_a, vo1_a, 0x5151U)),
                            m5_e4m3x2_to_bf16x2(__byte_perm(ve0_b, vo0_b, 0x5151U)),
                            m5_e4m3x2_to_bf16x2(__byte_perm(ve1_b, vo1_b, 0x5151U)),
                        };
                        m5_mma_bf16_m16n8k16(o_acc[1], af1, b0, b1);
                    }
                    {
                        const uint32_t af2[4] = {
                            m5_e4m3x2_to_bf16x2(__byte_perm(ve0_a, vo0_a, 0x6262U)),
                            m5_e4m3x2_to_bf16x2(__byte_perm(ve1_a, vo1_a, 0x6262U)),
                            m5_e4m3x2_to_bf16x2(__byte_perm(ve0_b, vo0_b, 0x6262U)),
                            m5_e4m3x2_to_bf16x2(__byte_perm(ve1_b, vo1_b, 0x6262U)),
                        };
                        m5_mma_bf16_m16n8k16(o_acc[2], af2, b0, b1);
                    }
                    {
                        const uint32_t af3[4] = {
                            m5_e4m3x2_to_bf16x2(__byte_perm(ve0_a, vo0_a, 0x7373U)),
                            m5_e4m3x2_to_bf16x2(__byte_perm(ve1_a, vo1_a, 0x7373U)),
                            m5_e4m3x2_to_bf16x2(__byte_perm(ve0_b, vo0_b, 0x7373U)),
                            m5_e4m3x2_to_bf16x2(__byte_perm(ve1_b, vo1_b, 0x7373U)),
                        };
                        m5_mma_bf16_m16n8k16(o_acc[3], af3, b0, b1);
                    }
                }
            }

            if (has_nxt) {
                if (kv_aligned16) {
                    m5_cp_async_wait<0>();
                }
                __syncthreads();
                cur ^= 1;
            }
        }
    }

    // Epilogue: unpermute into s_out[8][264] (reusing dead s_kv SMEM) and blast coalesced 16B stores
    __syncthreads();
    uint16_t (*s_out)[264] = reinterpret_cast<uint16_t (*)[264]>(&sm.s_kv[0][0][0]);
    {
        const uint32_t h0 = 2U * tig;
        const uint32_t h1 = h0 + 1U;
        const float inv0 = (sm.s_esum[h0] > 0.0f) ? (1.0f / sm.s_esum[h0]) : 0.0f;
        const float inv1 = (sm.s_esum[h1] > 0.0f) ? (1.0f / sm.s_esum[h1]) : 0.0f;
        const uint32_t d_base = warp * 64U + group * 8U;
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            s_out[h0][d_base + 0U + static_cast<uint32_t>(mt)] = f32_to_bf16_u16(o_acc[mt][0] * inv0);
            s_out[h1][d_base + 0U + static_cast<uint32_t>(mt)] = f32_to_bf16_u16(o_acc[mt][1] * inv1);
            s_out[h0][d_base + 4U + static_cast<uint32_t>(mt)] = f32_to_bf16_u16(o_acc[mt][2] * inv0);
            s_out[h1][d_base + 4U + static_cast<uint32_t>(mt)] = f32_to_bf16_u16(o_acc[mt][3] * inv1);
        }
    }
    __syncthreads();

    uint16_t* out_tok = out_bf16 + tok * stride_o_tok;
    for (uint32_t idx = tid; idx < static_cast<uint32_t>(valid_heads) * 32U; idx += 128U) {
        const int h = static_cast<int>(idx >> 5);
        const uint32_t c8 = (idx & 31U) << 3;
        uint16_t* dst = out_tok + static_cast<int64_t>(head_base + h) * stride_o_head + c8;
        const uint16_t* src = &s_out[h][c8];
        if ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL) {
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = src[i];
        }
    }
}

void sparse_mqa_fp8_prefill_op(
    torch::Tensor q,
    torch::Tensor kv,
    torch::Tensor indices,
    std::optional<torch::Tensor> topk_length,
    torch::Tensor out,
    double sm_scale
) {
    TORCH_CHECK(q.is_cuda() && kv.is_cuda() && indices.is_cuda() && out.is_cuda(), "SparseMQA tensors must be on CUDA");
    TORCH_CHECK(q.dim() == 3 && kv.dim() == 3 && indices.dim() == 3 && out.dim() == 3, "Expected 3D SparseMQA tensors");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16, "q and out must be bfloat16");
    TORCH_CHECK(kv.scalar_type() == torch::kUInt8 && kv.size(1) == 1 && kv.size(2) == kSparseMqaRowBytes, "kv must be [rows, 1, 528] uint8");
    TORCH_CHECK(indices.scalar_type() == torch::kInt32 && indices.size(1) == 1, "indices must be [s_q, 1, K] int32");

    const int64_t s_q = q.size(0);
    const int64_t h_q = q.size(1);
    const int64_t d = q.size(2);
    if (s_q == 0) return;

    TORCH_CHECK(h_q >= 1 && h_q <= kSparseMqaMaxHeads, "sparse_mqa_fp8_prefill supports 1..16 heads, got ", h_q);
    TORCH_CHECK(d == kSparseMqaDim, "Expected head dim 256, got ", d);
    TORCH_CHECK(out.size(0) == s_q && out.size(1) == h_q && out.size(2) == kSparseMqaDim, "out shape mismatch");
    TORCH_CHECK(q.stride(2) == 1 && kv.stride(2) == 1 && indices.stride(2) == 1 && out.stride(2) == 1, "Last dim must be contiguous");

    const int32_t* len_ptr = nullptr;
    if (topk_length.has_value()) {
        TORCH_CHECK(
            topk_length->is_cuda() &&
                topk_length->scalar_type() == torch::kInt32 &&
                topk_length->dim() == 1 &&
                topk_length->size(0) == s_q &&
                topk_length->stride(0) == 1,
            "topk_length must be contiguous 1D int32 CUDA tensor of length s_q"
        );
        len_ptr = topk_length->data_ptr<int32_t>();
    }

    const int dev = q.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();

    const auto* q_ptr = reinterpret_cast<const uint16_t*>(q.data_ptr());
    const auto* kv_ptr = kv.data_ptr<uint8_t>();
    const auto* idx_ptr = indices.data_ptr<int32_t>();
    auto* out_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());

    const int seq_kv = static_cast<int>(kv.size(0));
    const int index_topk = static_cast<int>(indices.size(2));
    const int64_t stride_kv_row = kv.stride(0);
    const bool kv_aligned16 =
        ((reinterpret_cast<uintptr_t>(kv_ptr) & 15ULL) == 0ULL) &&
        ((stride_kv_row & 15LL) == 0LL);

    constexpr float kLog2E = 1.4426950408889634f;
    const float sm_scale_log2 = static_cast<float>(sm_scale) * kLog2E;
    const dim3 grid(
        static_cast<uint32_t>(s_q),
        static_cast<uint32_t>((h_q + 7) / 8),
        1U
    );

    if (sparse_mqa_fp8_qk_enabled()) {
        sm121_sparse_mqa_fp8_tc_prefill_kernel<true><<<grid, 128, 0, st>>>(
            q_ptr, kv_ptr, idx_ptr, len_ptr, out_ptr,
            seq_kv, static_cast<int>(h_q), index_topk,
            q.stride(0), q.stride(1), stride_kv_row, indices.stride(0),
            out.stride(0), out.stride(1),
            sm_scale_log2, kv_aligned16
        );
    } else {
        sm121_sparse_mqa_fp8_tc_prefill_kernel<false><<<grid, 128, 0, st>>>(
            q_ptr, kv_ptr, idx_ptr, len_ptr, out_ptr,
            seq_kv, static_cast<int>(h_q), index_topk,
            q.stride(0), q.stride(1), stride_kv_row, indices.stride(0),
            out.stride(0), out.stride(1),
            sm_scale_log2, kv_aligned16
        );
    }
}

void sparse_mqa_fp8_decode_op(
    torch::Tensor q,
    torch::Tensor kv,
    torch::Tensor indices,
    std::optional<torch::Tensor> topk_length,
    torch::Tensor out,
    double sm_scale
) {
    TORCH_CHECK(q.is_cuda() && kv.is_cuda() && indices.is_cuda() && out.is_cuda(), "SparseMQA tensors must be on CUDA");
    TORCH_CHECK(q.dim() == 3 && kv.dim() == 3 && indices.dim() == 3 && out.dim() == 3, "Expected 3D SparseMQA tensors");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16, "q and out must be bfloat16");
    TORCH_CHECK(kv.scalar_type() == torch::kUInt8 && kv.size(1) == 1 && kv.size(2) == kSparseMqaRowBytes, "kv must be [rows, 1, 528] uint8");
    TORCH_CHECK(indices.scalar_type() == torch::kInt32 && indices.size(1) == 1, "indices must be [s_q, 1, K] int32");

    const int64_t s_q = q.size(0);
    const int64_t h_q = q.size(1);
    const int64_t d = q.size(2);
    if (s_q == 0) return;

    TORCH_CHECK(s_q <= kSparseMqaMaxTokens, "sparse_mqa_fp8_decode supports s_q <= 128, got ", s_q);
    TORCH_CHECK(h_q >= 1 && h_q <= kSparseMqaMaxHeads, "sparse_mqa_fp8_decode supports 1..16 heads, got ", h_q);
    TORCH_CHECK(d == kSparseMqaDim, "Expected head dim 256, got ", d);
    TORCH_CHECK(out.size(0) == s_q && out.size(1) == h_q && out.size(2) == kSparseMqaDim, "out shape mismatch");
    TORCH_CHECK(q.stride(2) == 1 && kv.stride(2) == 1 && indices.stride(2) == 1 && out.stride(2) == 1, "Last dim must be contiguous");

    const int32_t* len_ptr = nullptr;
    if (topk_length.has_value()) {
        TORCH_CHECK(
            topk_length->is_cuda() &&
                topk_length->scalar_type() == torch::kInt32 &&
                topk_length->dim() == 1 &&
                topk_length->size(0) == s_q &&
                topk_length->stride(0) == 1,
            "topk_length must be contiguous 1D int32 CUDA tensor of length s_q"
        );
        len_ptr = topk_length->data_ptr<int32_t>();
    }

    const int dev = q.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    DeviceSparseMqaWorkspace& ws = get_sparse_mqa_workspace(dev, s_q, h_q);

    const auto* q_ptr = reinterpret_cast<const uint16_t*>(q.data_ptr());
    const auto* kv_ptr = kv.data_ptr<uint8_t>();
    const auto* idx_ptr = indices.data_ptr<int32_t>();
    auto* split_ptr = ws.split_buf.data_ptr<float>();
    auto* out_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());

    const int seq_kv = static_cast<int>(kv.size(0));
    const int index_topk = static_cast<int>(indices.size(2));
    const int64_t stride_q_tok = q.stride(0);
    const int64_t stride_q_head = q.stride(1);
    const int64_t stride_kv_row = kv.stride(0);
    const int64_t stride_idx_tok = indices.stride(0);
    const int64_t stride_o_tok = out.stride(0);
    const int64_t stride_o_head = out.stride(1);
    TORCH_CHECK((reinterpret_cast<uintptr_t>(kv_ptr) & 3ULL) == 0ULL && (stride_kv_row & 3LL) == 0LL, "KV rows must be 4-byte aligned");
    const bool kv_aligned16 =
        ((reinterpret_cast<uintptr_t>(kv_ptr) & 15ULL) == 0ULL) && ((stride_kv_row & 15LL) == 0LL);
    const float sc = static_cast<float>(sm_scale);

    auto dispatch_splits = [&](auto warps_tag) {
        constexpr int kW = decltype(warps_tag)::value;
        if (s_q == 1 && index_topk >= 256) {
            launch_sparse_mqa_splitk_pair<kW, 64>(
                q_ptr, kv_ptr, idx_ptr, len_ptr, split_ptr, out_ptr,
                static_cast<int>(s_q), seq_kv, static_cast<int>(h_q), index_topk,
                stride_q_tok, stride_q_head, stride_kv_row, stride_idx_tok,
                stride_o_tok, stride_o_head, sc, kv_aligned16, st
            );
        } else if (s_q == 2 && index_topk >= 256) {
            launch_sparse_mqa_splitk_pair<kW, 48>(
                q_ptr, kv_ptr, idx_ptr, len_ptr, split_ptr, out_ptr,
                static_cast<int>(s_q), seq_kv, static_cast<int>(h_q), index_topk,
                stride_q_tok, stride_q_head, stride_kv_row, stride_idx_tok,
                stride_o_tok, stride_o_head, sc, kv_aligned16, st
            );
        } else if (s_q == 3 && index_topk >= 256) {
            launch_sparse_mqa_splitk_pair<kW, 32>(
                q_ptr, kv_ptr, idx_ptr, len_ptr, split_ptr, out_ptr,
                static_cast<int>(s_q), seq_kv, static_cast<int>(h_q), index_topk,
                stride_q_tok, stride_q_head, stride_kv_row, stride_idx_tok,
                stride_o_tok, stride_o_head, sc, kv_aligned16, st
            );
        } else if (s_q <= 8 && index_topk >= 128) {
            launch_sparse_mqa_splitk_pair<kW, 24>(
                q_ptr, kv_ptr, idx_ptr, len_ptr, split_ptr, out_ptr,
                static_cast<int>(s_q), seq_kv, static_cast<int>(h_q), index_topk,
                stride_q_tok, stride_q_head, stride_kv_row, stride_idx_tok,
                stride_o_tok, stride_o_head, sc, kv_aligned16, st
            );
        } else if (s_q <= 16 && index_topk >= 128) {
            launch_sparse_mqa_splitk_pair<kW, 16>(
                q_ptr, kv_ptr, idx_ptr, len_ptr, split_ptr, out_ptr,
                static_cast<int>(s_q), seq_kv, static_cast<int>(h_q), index_topk,
                stride_q_tok, stride_q_head, stride_kv_row, stride_idx_tok,
                stride_o_tok, stride_o_head, sc, kv_aligned16, st
            );
        } else {
            launch_sparse_mqa_splitk_pair<kW, 8>(
                q_ptr, kv_ptr, idx_ptr, len_ptr, split_ptr, out_ptr,
                static_cast<int>(s_q), seq_kv, static_cast<int>(h_q), index_topk,
                stride_q_tok, stride_q_head, stride_kv_row, stride_idx_tok,
                stride_o_tok, stride_o_head, sc, kv_aligned16, st
            );
        }
    };

    if (h_q <= 8) {
        dispatch_splits(std::integral_constant<int, 8>{});
    } else {
        dispatch_splits(std::integral_constant<int, 16>{});
    }
}


// ============================================================================
// PART 7: Certified Lossless 6-Bit Planar lm_head Exact Upper-Bound Screen
//         (0 bits of target BF16 lm_head altered; guaranteed 0 false rejections)
// ============================================================================

constexpr int kLmScreenMaxRows = 8;
constexpr size_t kSm121DefaultDynSmemMax = 49152ULL;
constexpr int kLmScreenMaxK = 8192;
constexpr int kLmScreenPass2Ctas = 48;

struct LmHeadExactScreenLayout {
    size_t off_hi4 = 0;
    size_t off_lo2 = 0;
    size_t off_scales = 0;
    size_t off_rho_nu = 0;
    size_t off_rho4 = 0;
    size_t total_bytes = 0;

    M5_HD static size_t align256(size_t n) noexcept {
        return (n + 255ULL) & ~static_cast<size_t>(255ULL);
    }

    M5_HD static LmHeadExactScreenLayout compute(size_t V, size_t K) noexcept {
        LmHeadExactScreenLayout L;
        L.off_hi4 = 0;
        L.total_bytes = align256(V * (K >> 1));
        L.off_lo2 = L.total_bytes;
        L.total_bytes += align256(V * (K >> 2));
        L.off_scales = L.total_bytes;
        L.total_bytes += align256(V * (K >> 5) * sizeof(uint16_t));
        L.off_rho_nu = L.total_bytes;
        L.total_bytes += align256(V * (K >> 7) * sizeof(uint32_t));
        L.off_rho4 = L.total_bytes;
        L.total_bytes += align256(V * (K >> 7) * sizeof(uint16_t));
        return L;
    }
};

inline bool lmhead_2stage_screen_enabled() noexcept {
    static int cached = -1;
    if (cached < 0) {
        const char* env = std::getenv("SPARK_M5_LMHEAD_2STAGE_SCREEN");
        cached = (env == nullptr || std::string(env) != "0") ? 1 : 0;
    }
    return cached != 0;
}

M5_DEVICE int32_t m5_dp4a_s8(uint32_t a_pack, uint32_t b_pack, int32_t acc) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    int32_t res;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a_pack), "r"(b_pack), "r"(acc));
    return res;
#else
    for (int i = 0; i < 4; ++i) {
        const int8_t ai = static_cast<int8_t>((a_pack >> (i * 8)) & 0xFFU);
        const int8_t bi = static_cast<int8_t>((b_pack >> (i * 8)) & 0xFFU);
        acc += static_cast<int32_t>(ai) * static_cast<int32_t>(bi);
    }
    return acc;
#endif
}

M5_DEVICE uint16_t m5_f32_to_fp16_u16_rn(float v) noexcept {
    const __half h = __float2half_rn(v);
    uint16_t u = 0U;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

M5_DEVICE float m5_fp16_u16_to_f32(uint16_t u) noexcept {
    __half h;
    std::memcpy(&h, &u, sizeof(h));
    return __half2float(h);
}

// Upward-rounded non-negative FP16: guarantees fp16_to_f32(u) >= v for all finite non-negative v.
M5_DEVICE uint16_t m5_f32_to_fp16_ceil_nonneg(float v) noexcept {
    if (!(v > 0.0f)) return 0U;
    if (v >= 65504.0f) return 0x7C00U;
    uint16_t u = m5_f32_to_fp16_u16_rn(v);
    if (m5_fp16_u16_to_f32(u) < v && u < 0x7C00U) {
        ++u;
    }
    return u;
}

M5_DEVICE float m5_fp8_e4m3_pos_u8_to_f32(uint8_t u) noexcept {
    const uint32_t e4 = (static_cast<uint32_t>(u) >> 3) & 0xFU;
    const uint32_t m3 = static_cast<uint32_t>(u) & 0x7U;
    if (e4 == 0U) {
        return static_cast<float>(m3) * (1.0f / 512.0f);
    }
    return __uint_as_float(((e4 + 120U) << 23) | (m3 << 20));
}

// Planar 4-bit midpoint unpack: maps 4 nibbles h_i in [0..15] to 2 * (4*h_i - 30.5) = 8*h_i - 61 in [-61..+59].
M5_DEVICE uint32_t m5_unpack_hi4_mid_x4_to_s8x4(uint32_t hi4_16) noexcept {
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(
        (static_cast<int32_t>(hi4_16 & 0xFU) << 3) - 61
    )));
    const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(
        (static_cast<int32_t>((hi4_16 >> 4) & 0xFU) << 3) - 61
    )));
    const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(
        (static_cast<int32_t>((hi4_16 >> 8) & 0xFU) << 3) - 61
    )));
    const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(
        (static_cast<int32_t>((hi4_16 >> 12) & 0xFU) << 3) - 61
    )));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Branchless carry-free 2-bit odd unpack: maps 4x 2-bit codes c_i in [0..3] to (2*c_i - 3) in {-3, -1, +1, +3}.
// Notice (8*h_i - 61) + (2*lo2_i - 3) == 2 * ((4*h_i + lo2_i) - 32) == 2 * q6_i identically.
M5_DEVICE uint32_t m5_unpack_q2_x4_to_s8x4(uint32_t q2_8) noexcept {
    const uint32_t bit0_spread =
        ((q2_8 & 0x01U) << 1) |
        ((q2_8 & 0x04U) << 7) |
        ((q2_8 & 0x10U) << 13) |
        ((q2_8 & 0x40U) << 19);
    const uint32_t sign_mask =
        ((q2_8 & 0x02U) >> 1) |
        ((q2_8 & 0x08U) << 5) |
        ((q2_8 & 0x20U) << 11) |
        ((q2_8 & 0x80U) << 17);
    return ((0x01010101U - sign_mask) * 0xFCU) | bit0_spread | 0x01010101U;
}

M5_DEVICE uint32_t m5_unpack_6bit_x4_to_s8x4(uint32_t hi4_16, uint32_t lo2_8) noexcept {
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(
        static_cast<int32_t>(((hi4_16 & 0xFU) << 2) | (lo2_8 & 0x3U)) - 32
    )));
    const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(
        static_cast<int32_t>((((hi4_16 >> 4) & 0xFU) << 2) | ((lo2_8 >> 2) & 0x3U)) - 32
    )));
    const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(
        static_cast<int32_t>((((hi4_16 >> 8) & 0xFU) << 2) | ((lo2_8 >> 4) & 0x3U)) - 32
    )));
    const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(
        static_cast<int32_t>((((hi4_16 >> 12) & 0xFU) << 2) | ((lo2_8 >> 6) & 0x3U)) - 32
    )));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Deterministic 32-lane BF16->FP32 dot product shared identically between seed_kernel and pass2_kernel.
M5_DEVICE float m5_warp_dot_bf16_f32(
    const uint16_t* __restrict__ w_row,
    const uint16_t* __restrict__ x_row,
    int K,
    uint32_t lane,
    bool aligned16
) noexcept {
    float acc = 0.0f;
    const int n_vec8 = K >> 3;
    if (aligned16) {
        const auto* w4 = reinterpret_cast<const uint4*>(w_row);
        const auto* x4 = reinterpret_cast<const uint4*>(x_row);
        for (int v8 = static_cast<int>(lane); v8 < n_vec8; v8 += 32) {
            const uint4 wv = w4[v8];
            const uint4 xv = x4[v8];
            float p = 0.0f;
            p = fmaf(bf16_u16_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFU)), bf16_u16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFU)), p);
            p = fmaf(bf16_u16_to_f32(static_cast<uint16_t>(wv.x >> 16)),     bf16_u16_to_f32(static_cast<uint16_t>(xv.x >> 16)),     p);
            p = fmaf(bf16_u16_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFU)), bf16_u16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFU)), p);
            p = fmaf(bf16_u16_to_f32(static_cast<uint16_t>(wv.y >> 16)),     bf16_u16_to_f32(static_cast<uint16_t>(xv.y >> 16)),     p);
            p = fmaf(bf16_u16_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFU)), bf16_u16_to_f32(static_cast<uint16_t>(xv.z & 0xFFFFU)), p);
            p = fmaf(bf16_u16_to_f32(static_cast<uint16_t>(wv.z >> 16)),     bf16_u16_to_f32(static_cast<uint16_t>(xv.z >> 16)),     p);
            p = fmaf(bf16_u16_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFU)), bf16_u16_to_f32(static_cast<uint16_t>(xv.w & 0xFFFFU)), p);
            p = fmaf(bf16_u16_to_f32(static_cast<uint16_t>(wv.w >> 16)),     bf16_u16_to_f32(static_cast<uint16_t>(xv.w >> 16)),     p);
            acc += p;
        }
    } else {
        for (int v8 = static_cast<int>(lane); v8 < n_vec8; v8 += 32) {
            const int c0 = v8 << 3;
            float p = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                p = fmaf(bf16_u16_to_f32(w_row[c0 + j]), bf16_u16_to_f32(x_row[c0 + j]), p);
            }
            acc += p;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFU, acc, off);
    }
    return acc;
}

// 1 CTA (8 warps = 256 threads) per vocabulary row; 1 warp processes one 128-dim superblock (4 x 32-blocks) at a time.
__global__ void __launch_bounds__(256, 2) sm121_lmhead_build_screen_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint8_t* __restrict__ hi4_base,
    uint8_t* __restrict__ lo2_base,
    uint16_t* __restrict__ sc_base,
    uint32_t* __restrict__ rn_base,
    uint16_t* __restrict__ r4_base,
    int V,
    int K
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= V) return;

    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const int n_groups = K >> 5;
    const int n_super = K >> 7;

    const uint16_t* wr = w_bf16 + static_cast<size_t>(r) * K;
    uint8_t* r_hi4 = hi4_base + static_cast<size_t>(r) * (K >> 1);
    uint8_t* r_lo2 = lo2_base + static_cast<size_t>(r) * (K >> 2);
    uint16_t* r_sc = sc_base + static_cast<size_t>(r) * n_groups;
    uint32_t* r_rn = rn_base + static_cast<size_t>(r) * n_super;
    uint16_t* r_r4 = r4_base + static_cast<size_t>(r) * n_super;

    for (int s = static_cast<int>(wid); s < n_super; s += 8) {
        float err_sq = 0.0f;
        float err4_sq = 0.0f;
        float w_sq = 0.0f;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int b = (s << 2) + sub;
            const float wf = bf16_u16_to_f32(wr[(b << 5) + static_cast<int>(lane)]);
            float amax = fabsf(wf);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, off));
            }
            const uint16_t sc_h = m5_f32_to_fp16_u16_rn(amax * (1.0f / 31.0f));
            const float sw = m5_fp16_u16_to_f32(sc_h);
            const float inv_sw = (sw > 0.0f) ? (1.0f / sw) : 0.0f;
            if (lane == 0U) {
                r_sc[b] = sc_h;
            }

            int q = __float2int_rn(wf * inv_sw);
            if (q > 31) q = 31;
            if (q < -31) q = -31;
            const uint32_t q_u6 = static_cast<uint32_t>(q + 32);
            const float diff = wf - sw * static_cast<float>(q);
            err_sq = fmaf(diff, diff, err_sq);
            w_sq = fmaf(wf, wf, w_sq);

            const uint32_t hi4 = q_u6 >> 2;
            const int32_t q4_x2 = (static_cast<int32_t>(hi4) << 3) - 61;
            const float diff4 = wf - (0.5f * sw) * static_cast<float>(q4_x2);
            err4_sq = fmaf(diff4, diff4, err4_sq);

            const uint32_t hi4_next = __shfl_down_sync(0xFFFFFFFFU, hi4, 1);
            if ((lane & 1U) == 0U) {
                r_hi4[(b << 4) + (lane >> 1)] = static_cast<uint8_t>(hi4 | (hi4_next << 4));
            }

            const uint32_t lo2 = q_u6 & 3U;
            uint32_t lo_pack = lo2 | (__shfl_down_sync(0xFFFFFFFFU, lo2, 1) << 2);
            lo_pack |= (__shfl_down_sync(0xFFFFFFFFU, lo_pack, 2) << 4);
            if ((lane & 3U) == 0U) {
                r_lo2[(b << 3) + (lane >> 2)] = static_cast<uint8_t>(lo_pack);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            err_sq += __shfl_xor_sync(0xFFFFFFFFU, err_sq, off);
            err4_sq += __shfl_xor_sync(0xFFFFFFFFU, err4_sq, off);
            w_sq += __shfl_xor_sync(0xFFFFFFFFU, w_sq, off);
        }
        if (lane == 0U) {
            const uint16_t rho_h = m5_f32_to_fp16_ceil_nonneg(sqrtf(err_sq) * 1.0008f + 1e-7f);
            const uint16_t rho4_h = m5_f32_to_fp16_ceil_nonneg(sqrtf(err4_sq) * 1.0008f + 1e-7f);
            const uint16_t nu_h = m5_f32_to_fp16_ceil_nonneg(sqrtf(w_sq) * 1.0008f + 1e-7f);
            r_rn[s] = static_cast<uint32_t>(rho_h) | (static_cast<uint32_t>(nu_h) << 16);
            r_r4[s] = rho4_h;
        }
    }
}

__global__ void __launch_bounds__(256, 2) sm121_lmhead_screen_quant_x_kernel(
    const uint16_t* __restrict__ x_bf16,
    int64_t stride_x_m,
    uint32_t* __restrict__ x_i8_u32,
    float* __restrict__ x_scale,
    float* __restrict__ xhat_l2,
    float* __restrict__ dx_tot,
    int M,
    int K
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const int n_u32 = K >> 2;
    const int n_groups = K >> 5;
    const int n_super = K >> 7;

    const uint16_t* xm = x_bf16 + static_cast<int64_t>(m) * stride_x_m;
    uint32_t* xm_i8 = x_i8_u32 + static_cast<size_t>(m) * n_u32;
    float* xm_sc = x_scale + static_cast<size_t>(m) * n_groups;
    float* xm_xh = xhat_l2 + static_cast<size_t>(m) * n_super;
    float* xm_dx = dx_tot + static_cast<size_t>(m) * n_super;

    for (int s = static_cast<int>(wid); s < n_super; s += 8) {
        float xh_sq = 0.0f;
        float dx_sq = 0.0f;
        float x_sq = 0.0f;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int b = (s << 2) + sub;
            const float xf = bf16_u16_to_f32(xm[(b << 5) + static_cast<int>(lane)]);
            float amax = fabsf(xf);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, off));
            }
            const float sx = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_sx = (sx > 0.0f) ? (1.0f / sx) : 0.0f;
            if (lane == 0U) {
                xm_sc[b] = sx;
            }
            int q = __float2int_rn(xf * inv_sx);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            const float xh = sx * static_cast<float>(q);
            const float d = xf - xh;
            xh_sq = fmaf(xh, xh, xh_sq);
            dx_sq = fmaf(d, d, dx_sq);
            x_sq = fmaf(xf, xf, x_sq);

            const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
            uint32_t pack4 = qb | (__shfl_down_sync(0xFFFFFFFFU, qb, 1) << 8);
            pack4 |= (__shfl_down_sync(0xFFFFFFFFU, pack4, 2) << 16);
            if ((lane & 3U) == 0U) {
                xm_i8[(b << 3) + (lane >> 2)] = pack4;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            xh_sq += __shfl_xor_sync(0xFFFFFFFFU, xh_sq, off);
            dx_sq += __shfl_xor_sync(0xFFFFFFFFU, dx_sq, off);
            x_sq += __shfl_xor_sync(0xFFFFFFFFU, x_sq, off);
        }
        if (lane == 0U) {
            xm_xh[s] = sqrtf(xh_sq) * 1.0008f;
            xm_dx[s] = (sqrtf(dx_sq) + 1.5e-5f * sqrtf(x_sq)) * 1.0008f;
        }
    }
}

template <int TILE_M>
__global__ void __launch_bounds__(256, 2) sm121_lmhead_screen_pass1_kernel(
    const uint8_t* __restrict__ hi4_base,
    const uint8_t* __restrict__ lo2_base,
    const uint16_t* __restrict__ sc_base,
    const uint32_t* __restrict__ rn_base,
    const uint32_t* __restrict__ x_i8_u32,
    const float* __restrict__ x_scale,
    const float* __restrict__ xhat_l2,
    const float* __restrict__ dx_tot,
    float* __restrict__ ub_buf,
    float* __restrict__ tile_best_val,
    int32_t* __restrict__ tile_best_row,
    int M,
    int V,
    int K,
    int n_tiles
) {
    extern __shared__ uint32_t smem_u32[];
    const int n_u32 = K >> 2;
    const int n_groups = K >> 5;
    const int n_super = K >> 7;

    uint32_t* s_xi8 = smem_u32;
    float* s_xsc = reinterpret_cast<float*>(s_xi8 + TILE_M * n_u32);
    float* s_xhat = s_xsc + TILE_M * n_groups;
    float* s_dx = s_xhat + TILE_M * n_super;
    __shared__ float s_wval[TILE_M][8];
    __shared__ int32_t s_wrow[TILE_M][8];

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;

    const int valid_m = (M < TILE_M) ? M : TILE_M;
    for (int i = static_cast<int>(tid); i < valid_m * n_u32; i += 256) {
        s_xi8[i] = x_i8_u32[i];
    }
    for (int i = static_cast<int>(tid); i < valid_m * n_groups; i += 256) {
        s_xsc[i] = x_scale[i];
    }
    for (int i = static_cast<int>(tid); i < valid_m * n_super; i += 256) {
        s_xhat[i] = xhat_l2[i];
        s_dx[i] = dx_tot[i];
    }
    __syncthreads();

    const int tile = static_cast<int>(blockIdx.x);
    const int r = tile * 8 + static_cast<int>(wid);

    float approx[TILE_M];
    float margin[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        approx[m] = 0.0f;
        margin[m] = 0.0f;
    }

    if (r < V) {
        const auto* r_hi4_u4 = reinterpret_cast<const uint4*>(hi4_base + static_cast<size_t>(r) * (K >> 1));
        const auto* r_lo2_u2 = reinterpret_cast<const uint2*>(lo2_base + static_cast<size_t>(r) * (K >> 2));
        const uint16_t* r_sc = sc_base + static_cast<size_t>(r) * n_groups;
        const uint32_t* r_rn = rn_base + static_cast<size_t>(r) * n_super;

        for (int b = static_cast<int>(lane); b < n_groups; b += 32) {
            const uint4 h4 = moe_ld_u4_cs(r_hi4_u4 + b);
            const uint2 l2 = r_lo2_u2[b];
            const float sw = m5_fp16_u16_to_f32(r_sc[b]);

            const uint32_t w0 = m5_unpack_6bit_x4_to_s8x4(h4.x & 0xFFFFU, l2.x & 0xFFU);
            const uint32_t w1 = m5_unpack_6bit_x4_to_s8x4(h4.x >> 16, (l2.x >> 8) & 0xFFU);
            const uint32_t w2 = m5_unpack_6bit_x4_to_s8x4(h4.y & 0xFFFFU, (l2.x >> 16) & 0xFFU);
            const uint32_t w3 = m5_unpack_6bit_x4_to_s8x4(h4.y >> 16, (l2.x >> 24) & 0xFFU);
            const uint32_t w4 = m5_unpack_6bit_x4_to_s8x4(h4.z & 0xFFFFU, l2.y & 0xFFU);
            const uint32_t w5 = m5_unpack_6bit_x4_to_s8x4(h4.z >> 16, (l2.y >> 8) & 0xFFU);
            const uint32_t w6 = m5_unpack_6bit_x4_to_s8x4(h4.w & 0xFFFFU, (l2.y >> 16) & 0xFFU);
            const uint32_t w7 = m5_unpack_6bit_x4_to_s8x4(h4.w >> 16, (l2.y >> 24) & 0xFFU);

            const int x_off = b << 3;
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                if (m < M) {
                    const uint32_t* xm_i8 = s_xi8 + m * n_u32 + x_off;
                    int32_t acc_i = 0;
                    acc_i = m5_dp4a_s8(w0, xm_i8[0], acc_i);
                    acc_i = m5_dp4a_s8(w1, xm_i8[1], acc_i);
                    acc_i = m5_dp4a_s8(w2, xm_i8[2], acc_i);
                    acc_i = m5_dp4a_s8(w3, xm_i8[3], acc_i);
                    acc_i = m5_dp4a_s8(w4, xm_i8[4], acc_i);
                    acc_i = m5_dp4a_s8(w5, xm_i8[5], acc_i);
                    acc_i = m5_dp4a_s8(w6, xm_i8[6], acc_i);
                    acc_i = m5_dp4a_s8(w7, xm_i8[7], acc_i);
                    approx[m] = fmaf(static_cast<float>(acc_i), sw * s_xsc[m * n_groups + b], approx[m]);
                }
            }
        }

        for (int s = static_cast<int>(lane); s < n_super; s += 32) {
            const uint32_t rn = r_rn[s];
            const float rho = m5_fp16_u16_to_f32(static_cast<uint16_t>(rn & 0xFFFFU));
            const float nu = m5_fp16_u16_to_f32(static_cast<uint16_t>(rn >> 16));
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                if (m < M) {
                    margin[m] = fmaf(rho, s_xhat[m * n_super + s], fmaf(nu, s_dx[m * n_super + s], margin[m]));
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < M) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    approx[m] += __shfl_xor_sync(0xFFFFFFFFU, approx[m], off);
                    margin[m] += __shfl_xor_sync(0xFFFFFFFFU, margin[m], off);
                }
                if (lane == 0U) {
                    const float ub = approx[m] + margin[m] + fabsf(approx[m]) * 1e-5f + 1e-6f;
                    ub_buf[static_cast<size_t>(m) * V + r] = ub;
                    s_wval[m][wid] = approx[m];
                    s_wrow[m][wid] = r;
                }
            }
        }
    } else {
        if (lane == 0U) {
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                s_wval[m][wid] = -INFINITY;
                s_wrow[m][wid] = 0;
            }
        }
    }
    __syncthreads();

    if (wid == 0U && lane < 8U) {
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < M) {
                float v = s_wval[m][lane];
                int32_t idx = s_wrow[m][lane];
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xFFU, v, off);
                    const int32_t oi = __shfl_down_sync(0xFFU, idx, off);
                    if (ov > v || (ov == v && oi < idx)) {
                        v = ov;
                        idx = oi;
                    }
                }
                if (lane == 0U) {
                    tile_best_val[m * n_tiles + tile] = v;
                    tile_best_row[m * n_tiles + tile] = idx;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) sm121_lmhead_screen_seed_kernel(
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ x_bf16,
    int64_t stride_x_m,
    const float* __restrict__ tile_best_val,
    const int32_t* __restrict__ tile_best_row,
    float* __restrict__ seed_max,
    int V,
    int K,
    int n_tiles
) {
    __shared__ float s_bval[32][8];
    __shared__ int32_t s_brow[32][8];
    __shared__ int32_t s_seed_rows[32];
    __shared__ float s_warp_max[8];

    const int m = static_cast<int>(blockIdx.x);
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;

    // 32 stratified buckets (bucket = lane, sub-worker = wid): guaranteed to contain global #1 approximate tile!
    float b_val = -INFINITY;
    int32_t b_row = 0;
    for (int t = static_cast<int>(wid * 32U + lane); t < n_tiles; t += 256) {
        const float tv = tile_best_val[m * n_tiles + t];
        const int32_t tr = tile_best_row[m * n_tiles + t];
        if (tv > b_val || (tv == b_val && tr < b_row)) {
            b_val = tv;
            b_row = tr;
        }
    }
    s_bval[lane][wid] = b_val;
    s_brow[lane][wid] = b_row;
    __syncthreads();

    if (wid == 0U) {
        float best_v = s_bval[lane][0];
        int32_t best_r = s_brow[lane][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float v = s_bval[lane][w];
            const int32_t r = s_brow[lane][w];
            if (v > best_v || (v == best_v && r < best_r)) {
                best_v = v;
                best_r = r;
            }
        }
        s_seed_rows[lane] = (best_r >= 0 && best_r < V) ? best_r : 0;
    }
    __syncthreads();

    const uint16_t* xm = x_bf16 + static_cast<int64_t>(m) * stride_x_m;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(w_bf16) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(xm) & 15ULL) == 0ULL) &&
        ((K & 7) == 0);

    float w_max = -INFINITY;
    for (int idx = static_cast<int>(wid); idx < 32; idx += 8) {
        const int sr = s_seed_rows[idx];
        const float exact = m5_warp_dot_bf16_f32(w_bf16 + static_cast<size_t>(sr) * K, xm, K, lane, aligned16);
        if (exact > w_max) w_max = exact;
    }
    if (lane == 0U) {
        s_warp_max[wid] = w_max;
    }
    __syncthreads();

    if (tid == 0U) {
        float g_max = s_warp_max[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_warp_max[w] > g_max) g_max = s_warp_max[w];
        }
        seed_max[m] = g_max;
    }
}

__global__ void __launch_bounds__(256, 2) sm121_lmhead_screen_pass2_bf16_kernel(
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ x_bf16,
    int64_t stride_x_m,
    const float* __restrict__ ub_buf,
    const float* __restrict__ seed_max,
    float* __restrict__ cta_best_val,
    int32_t* __restrict__ cta_best_row,
    int V,
    int K
) {
    __shared__ float s_val[8];
    __shared__ int32_t s_row[8];

    const int cta_id = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31U;

    const float cutoff = seed_max[m];
    const float* ub_m = ub_buf + static_cast<size_t>(m) * V;
    const uint16_t* xm = x_bf16 + static_cast<int64_t>(m) * stride_x_m;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(w_bf16) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(xm) & 15ULL) == 0ULL) &&
        ((K & 7) == 0);

    float best_v = -INFINITY;
    int32_t best_r = V;
    const int global_warps = kLmScreenPass2Ctas * 8;
    const int warp_start = cta_id * 8 + static_cast<int>(wid);

    for (int r = warp_start; r < V; r += global_warps) {
        if (ub_m[r] >= cutoff) {
            const float val = m5_warp_dot_bf16_f32(w_bf16 + static_cast<size_t>(r) * K, xm, K, lane, aligned16);
            if (val > best_v || (val == best_v && r < best_r)) {
                best_v = val;
                best_r = r;
            }
        }
    }

    if (lane == 0U) {
        s_val[wid] = best_v;
        s_row[wid] = best_r;
    }
    __syncthreads();

    if (wid == 0U && lane < 8U) {
        float v = s_val[lane];
        int32_t r = s_row[lane];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFU, v, off);
            const int32_t orow = __shfl_down_sync(0xFFU, r, off);
            if (ov > v || (ov == v && orow < r)) {
                v = ov;
                r = orow;
            }
        }
        if (lane == 0U) {
            cta_best_val[m * kLmScreenPass2Ctas + cta_id] = v;
            cta_best_row[m * kLmScreenPass2Ctas + cta_id] = r;
        }
    }
}

__global__ void __launch_bounds__(64, 4) sm121_lmhead_screen_reduce_kernel(
    const float* __restrict__ cta_best_val,
    const int32_t* __restrict__ cta_best_row,
    float* __restrict__ out_max_logit,
    int64_t* __restrict__ out_best_id,
    int V,
    int64_t vocab_start
) {
    __shared__ float s_val[2];
    __shared__ int32_t s_row[2];

    const int m = static_cast<int>(blockIdx.x);
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;

    float v = (tid < static_cast<uint32_t>(kLmScreenPass2Ctas))
                  ? cta_best_val[m * kLmScreenPass2Ctas + tid]
                  : -INFINITY;
    int32_t r = (tid < static_cast<uint32_t>(kLmScreenPass2Ctas))
                    ? cta_best_row[m * kLmScreenPass2Ctas + tid]
                    : V;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFU, v, off);
        const int32_t orow = __shfl_down_sync(0xFFFFFFFFU, r, off);
        if (ov > v || (ov == v && orow < r)) {
            v = ov;
            r = orow;
        }
    }
    if (lane == 0U) {
        s_val[wid] = v;
        s_row[wid] = r;
    }
    __syncthreads();

    if (tid == 0U) {
        float fv = s_val[0];
        int32_t fr = s_row[0];
        if (s_val[1] > fv || (s_val[1] == fv && s_row[1] < fr)) {
            fv = s_val[1];
            fr = s_row[1];
        }
        if (fr < 0 || fr >= V) fr = 0;
        out_max_logit[m] = fv;
        out_best_id[m] = vocab_start + static_cast<int64_t>(fr);
    }
}

// Wave 6A: 2-Stage Planar Target Screen Pass 1A (reads only 4-bit hi4 + scales + rho4/nu, skipping 192 MiB lo2)
template <int TILE_M>
__global__ void __launch_bounds__(256, 2) sm121_lmhead_screen_pass1a_hi4_kernel(
    const uint8_t* __restrict__ hi4_base,
    const uint16_t* __restrict__ sc_base,
    const uint32_t* __restrict__ rn_base,
    const uint16_t* __restrict__ r4_base,
    const uint32_t* __restrict__ x_i8_u32,
    const float* __restrict__ x_scale,
    const float* __restrict__ xhat_l2,
    const float* __restrict__ dx_tot,
    float* __restrict__ approx4_buf,
    float* __restrict__ ub4_buf,
    float* __restrict__ tile_best_val,
    int32_t* __restrict__ tile_best_row,
    int M,
    int V,
    int K,
    int n_tiles
) {
    extern __shared__ uint32_t smem_u32[];
    const int n_u32 = K >> 2;
    const int n_groups = K >> 5;
    const int n_super = K >> 7;

    uint32_t* s_xi8 = smem_u32;
    float* s_xsc = reinterpret_cast<float*>(s_xi8 + TILE_M * n_u32);
    float* s_xhat = s_xsc + TILE_M * n_groups;
    float* s_dx = s_xhat + TILE_M * n_super;
    __shared__ float s_wval[TILE_M][8];
    __shared__ int32_t s_wrow[TILE_M][8];

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;

    const int valid_m = (M < TILE_M) ? M : TILE_M;
    for (int i = static_cast<int>(tid); i < valid_m * n_u32; i += 256) {
        s_xi8[i] = x_i8_u32[i];
    }
    for (int i = static_cast<int>(tid); i < valid_m * n_groups; i += 256) {
        s_xsc[i] = x_scale[i];
    }
    for (int i = static_cast<int>(tid); i < valid_m * n_super; i += 256) {
        s_xhat[i] = xhat_l2[i];
        s_dx[i] = dx_tot[i];
    }
    __syncthreads();

    const int tile = static_cast<int>(blockIdx.x);
    const int r = tile * 8 + static_cast<int>(wid);

    float approx[TILE_M];
    float margin[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        approx[m] = 0.0f;
        margin[m] = 0.0f;
    }

    if (r < V) {
        const auto* r_hi4_u4 = reinterpret_cast<const uint4*>(hi4_base + static_cast<size_t>(r) * (K >> 1));
        const uint16_t* r_sc = sc_base + static_cast<size_t>(r) * n_groups;
        const uint32_t* r_rn = rn_base + static_cast<size_t>(r) * n_super;
        const uint16_t* r_r4 = r4_base + static_cast<size_t>(r) * n_super;

        for (int b = static_cast<int>(lane); b < n_groups; b += 32) {
            const uint4 h4 = moe_ld_u4_cs(r_hi4_u4 + b);
            const float sw_half = 0.5f * m5_fp16_u16_to_f32(r_sc[b]);

            const uint32_t w0 = m5_unpack_hi4_mid_x4_to_s8x4(h4.x & 0xFFFFU);
            const uint32_t w1 = m5_unpack_hi4_mid_x4_to_s8x4(h4.x >> 16);
            const uint32_t w2 = m5_unpack_hi4_mid_x4_to_s8x4(h4.y & 0xFFFFU);
            const uint32_t w3 = m5_unpack_hi4_mid_x4_to_s8x4(h4.y >> 16);
            const uint32_t w4 = m5_unpack_hi4_mid_x4_to_s8x4(h4.z & 0xFFFFU);
            const uint32_t w5 = m5_unpack_hi4_mid_x4_to_s8x4(h4.z >> 16);
            const uint32_t w6 = m5_unpack_hi4_mid_x4_to_s8x4(h4.w & 0xFFFFU);
            const uint32_t w7 = m5_unpack_hi4_mid_x4_to_s8x4(h4.w >> 16);

            const int x_off = b << 3;
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                if (m < M) {
                    const uint32_t* xm_i8 = s_xi8 + m * n_u32 + x_off;
                    int32_t acc_i = 0;
                    acc_i = m5_dp4a_s8(w0, xm_i8[0], acc_i);
                    acc_i = m5_dp4a_s8(w1, xm_i8[1], acc_i);
                    acc_i = m5_dp4a_s8(w2, xm_i8[2], acc_i);
                    acc_i = m5_dp4a_s8(w3, xm_i8[3], acc_i);
                    acc_i = m5_dp4a_s8(w4, xm_i8[4], acc_i);
                    acc_i = m5_dp4a_s8(w5, xm_i8[5], acc_i);
                    acc_i = m5_dp4a_s8(w6, xm_i8[6], acc_i);
                    acc_i = m5_dp4a_s8(w7, xm_i8[7], acc_i);
                    approx[m] = fmaf(static_cast<float>(acc_i), sw_half * s_xsc[m * n_groups + b], approx[m]);
                }
            }
        }

        for (int s = static_cast<int>(lane); s < n_super; s += 32) {
            const float rho4 = m5_fp16_u16_to_f32(r_r4[s]);
            const float nu = m5_fp16_u16_to_f32(static_cast<uint16_t>(r_rn[s] >> 16));
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                if (m < M) {
                    margin[m] = fmaf(rho4, s_xhat[m * n_super + s], fmaf(nu, s_dx[m * n_super + s], margin[m]));
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < M) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    approx[m] += __shfl_xor_sync(0xFFFFFFFFU, approx[m], off);
                    margin[m] += __shfl_xor_sync(0xFFFFFFFFU, margin[m], off);
                }
                if (lane == 0U) {
                    const float ub4 = approx[m] + margin[m] + fabsf(approx[m]) * 1e-5f + 1e-6f;
                    const size_t idx = static_cast<size_t>(m) * V + r;
                    approx4_buf[idx] = approx[m];
                    ub4_buf[idx] = ub4;
                    s_wval[m][wid] = approx[m];
                    s_wrow[m][wid] = r;
                }
            }
        }
    } else {
        if (lane == 0U) {
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                s_wval[m][wid] = -INFINITY;
                s_wrow[m][wid] = 0;
            }
        }
    }
    __syncthreads();

    if (wid == 0U && lane < 8U) {
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < M) {
                float v = s_wval[m][lane];
                int32_t idx = s_wrow[m][lane];
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xFFU, v, off);
                    const int32_t oi = __shfl_down_sync(0xFFU, idx, off);
                    if (ov > v || (ov == v && oi < idx)) {
                        v = ov;
                        idx = oi;
                    }
                }
                if (lane == 0U) {
                    tile_best_val[m * n_tiles + tile] = v;
                    tile_best_row[m * n_tiles + tile] = idx;
                }
            }
        }
    }
}

// Wave 6A: Fused Pass 1B (2-bit lo2 refinement on ub4 survivors) + Pass 2 (exact BF16 on ub6 survivors)
__global__ void __launch_bounds__(256, 2) sm121_lmhead_screen_pass2_planar_bf16_kernel(
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ x_bf16,
    int64_t stride_x_m,
    const uint8_t* __restrict__ lo2_base,
    const uint16_t* __restrict__ sc_base,
    const uint32_t* __restrict__ rn_base,
    const uint32_t* __restrict__ x_i8_u32,
    const float* __restrict__ x_scale,
    const float* __restrict__ xhat_l2,
    const float* __restrict__ dx_tot,
    const float* __restrict__ approx4_buf,
    const float* __restrict__ ub4_buf,
    const float* __restrict__ seed_max,
    float* __restrict__ cta_best_val,
    int32_t* __restrict__ cta_best_row,
    int V,
    int K
) {
    extern __shared__ uint32_t smem_p2[];
    __shared__ float s_val[8];
    __shared__ int32_t s_row[8];

    const int cta_id = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;

    const int n_u32 = K >> 2;
    const int n_groups = K >> 5;
    const int n_super = K >> 7;

    uint32_t* s_xi8 = smem_p2;
    float* s_xsc = reinterpret_cast<float*>(s_xi8 + n_u32);
    float* s_xhat = s_xsc + n_groups;
    float* s_dx = s_xhat + n_super;

    const uint32_t* gm_xi8 = x_i8_u32 + static_cast<size_t>(m) * n_u32;
    const float* gm_xsc = x_scale + static_cast<size_t>(m) * n_groups;
    const float* gm_xhat = xhat_l2 + static_cast<size_t>(m) * n_super;
    const float* gm_dx = dx_tot + static_cast<size_t>(m) * n_super;

    for (int i = static_cast<int>(tid); i < n_u32; i += 256) s_xi8[i] = gm_xi8[i];
    for (int i = static_cast<int>(tid); i < n_groups; i += 256) s_xsc[i] = gm_xsc[i];
    for (int i = static_cast<int>(tid); i < n_super; i += 256) {
        s_xhat[i] = gm_xhat[i];
        s_dx[i] = gm_dx[i];
    }
    __syncthreads();

    const float cutoff = seed_max[m];
    const float* ap4_m = approx4_buf + static_cast<size_t>(m) * V;
    const float* ub4_m = ub4_buf + static_cast<size_t>(m) * V;
    const uint16_t* xm = x_bf16 + static_cast<int64_t>(m) * stride_x_m;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(w_bf16) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(xm) & 15ULL) == 0ULL) &&
        ((K & 7) == 0);

    float best_v = -INFINITY;
    int32_t best_r = V;
    const int global_warps = kLmScreenPass2Ctas * 8;
    const int warp_start = cta_id * 8 + static_cast<int>(wid);

    for (int r = warp_start; r < V; r += global_warps) {
        const float prune_thr = fmaxf(cutoff, best_v);
        if (ub4_m[r] >= prune_thr) {
            const auto* r_lo2_u2 = reinterpret_cast<const uint2*>(lo2_base + static_cast<size_t>(r) * (K >> 2));
            const uint16_t* r_sc = sc_base + static_cast<size_t>(r) * n_groups;
            const uint32_t* r_rn = rn_base + static_cast<size_t>(r) * n_super;

            float d_lo2 = 0.0f;
            for (int b = static_cast<int>(lane); b < n_groups; b += 32) {
                const uint2 l2 = r_lo2_u2[b];
                const float sw_half = 0.5f * m5_fp16_u16_to_f32(r_sc[b]);
                const uint32_t* xm_i8 = s_xi8 + (b << 3);
                int32_t acc_i = 0;
                acc_i = m5_dp4a_s8(m5_unpack_q2_x4_to_s8x4(l2.x & 0xFFU), xm_i8[0], acc_i);
                acc_i = m5_dp4a_s8(m5_unpack_q2_x4_to_s8x4((l2.x >> 8) & 0xFFU), xm_i8[1], acc_i);
                acc_i = m5_dp4a_s8(m5_unpack_q2_x4_to_s8x4((l2.x >> 16) & 0xFFU), xm_i8[2], acc_i);
                acc_i = m5_dp4a_s8(m5_unpack_q2_x4_to_s8x4(l2.x >> 24), xm_i8[3], acc_i);
                acc_i = m5_dp4a_s8(m5_unpack_q2_x4_to_s8x4(l2.y & 0xFFU), xm_i8[4], acc_i);
                acc_i = m5_dp4a_s8(m5_unpack_q2_x4_to_s8x4((l2.y >> 8) & 0xFFU), xm_i8[5], acc_i);
                acc_i = m5_dp4a_s8(m5_unpack_q2_x4_to_s8x4((l2.y >> 16) & 0xFFU), xm_i8[6], acc_i);
                acc_i = m5_dp4a_s8(m5_unpack_q2_x4_to_s8x4(l2.y >> 24), xm_i8[7], acc_i);
                d_lo2 = fmaf(static_cast<float>(acc_i), sw_half * s_xsc[b], d_lo2);
            }

            float m6 = 0.0f;
            for (int s = static_cast<int>(lane); s < n_super; s += 32) {
                const uint32_t rn = r_rn[s];
                const float rho6 = m5_fp16_u16_to_f32(static_cast<uint16_t>(rn & 0xFFFFU));
                const float nu = m5_fp16_u16_to_f32(static_cast<uint16_t>(rn >> 16));
                m6 = fmaf(rho6, s_xhat[s], fmaf(nu, s_dx[s], m6));
            }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d_lo2 += __shfl_xor_sync(0xFFFFFFFFU, d_lo2, off);
                m6 += __shfl_xor_sync(0xFFFFFFFFU, m6, off);
            }

            const float a6 = ap4_m[r] + d_lo2;
            const float ub6 = a6 + m6 + fabsf(a6) * 2e-5f + 2e-6f;
            if (ub6 >= prune_thr) {
                const float val = m5_warp_dot_bf16_f32(w_bf16 + static_cast<size_t>(r) * K, xm, K, lane, aligned16);
                if (val > best_v || (val == best_v && r < best_r)) {
                    best_v = val;
                    best_r = r;
                }
            }
        }
    }

    if (lane == 0U) {
        s_val[wid] = best_v;
        s_row[wid] = best_r;
    }
    __syncthreads();

    if (wid == 0U && lane < 8U) {
        float v = s_val[lane];
        int32_t r = s_row[lane];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFU, v, off);
            const int32_t orow = __shfl_down_sync(0xFFU, r, off);
            if (ov > v || (ov == v && orow < r)) {
                v = ov;
                r = orow;
            }
        }
        if (lane == 0U) {
            cta_best_val[m * kLmScreenPass2Ctas + cta_id] = v;
            cta_best_row[m * kLmScreenPass2Ctas + cta_id] = r;
        }
    }
}

struct DeviceLmHeadScreenWorkspace {
    int device_idx = -1;
    int64_t cap_vocab = 0;
    torch::Tensor x_i8_u32;
    torch::Tensor x_scale;
    torch::Tensor xhat_l2;
    torch::Tensor dx_tot;
    torch::Tensor approx4_buf;
    torch::Tensor ub_buf;
    torch::Tensor tile_best_val;
    torch::Tensor tile_best_row;
    torch::Tensor seed_max;
    torch::Tensor cta_best_val;
    torch::Tensor cta_best_row;

    void ensure(int dev, int64_t local_vocab) {
        const int64_t req_v = std::max<int64_t>(local_vocab, 131072);
        if (device_idx == dev && req_v <= cap_vocab && ub_buf.defined() && approx4_buf.defined()) {
            return;
        }
        cudaStream_t cur_st = c10::cuda::getCurrentCUDAStream(dev).stream();
        TORCH_CHECK(
            !is_stream_capturing(cur_st),
            "lm_head screen workspace must be reserved before CUDA Graph capture"
        );
        const auto i32_opts = torch::TensorOptions().device(torch::kCUDA, dev).dtype(torch::kInt32);
        const auto f32_opts = torch::TensorOptions().device(torch::kCUDA, dev).dtype(torch::kFloat32);
        const int64_t n_tiles = (req_v + 7) / 8;

        x_i8_u32 = torch::empty({kLmScreenMaxRows * (kLmScreenMaxK / 4)}, i32_opts);
        x_scale = torch::empty({kLmScreenMaxRows * (kLmScreenMaxK / 32)}, f32_opts);
        xhat_l2 = torch::empty({kLmScreenMaxRows * (kLmScreenMaxK / 128)}, f32_opts);
        dx_tot = torch::empty({kLmScreenMaxRows * (kLmScreenMaxK / 128)}, f32_opts);
        approx4_buf = torch::empty({kLmScreenMaxRows * req_v}, f32_opts);
        ub_buf = torch::empty({kLmScreenMaxRows * req_v}, f32_opts);
        tile_best_val = torch::empty({kLmScreenMaxRows * n_tiles}, f32_opts);
        tile_best_row = torch::empty({kLmScreenMaxRows * n_tiles}, i32_opts);
        seed_max = torch::empty({kLmScreenMaxRows}, f32_opts);
        cta_best_val = torch::empty({kLmScreenMaxRows * kLmScreenPass2Ctas}, f32_opts);
        cta_best_row = torch::empty({kLmScreenMaxRows * kLmScreenPass2Ctas}, i32_opts);

        device_idx = dev;
        cap_vocab = req_v;
    }
};

DeviceLmHeadScreenWorkspace& get_lmhead_screen_workspace(int dev, int64_t local_vocab) {
    static std::mutex mu;
    static DeviceLmHeadScreenWorkspace workspaces[16];
    TORCH_CHECK(dev >= 0 && dev < 16, "Unsupported CUDA device index: ", dev);
    DeviceLmHeadScreenWorkspace& ws = workspaces[dev];
    if (ws.device_idx != dev || local_vocab > ws.cap_vocab || !ws.ub_buf.defined()) {
        std::lock_guard<std::mutex> lock(mu);
        ws.ensure(dev, local_vocab);
    }
    return ws;
}

void lm_head_reserve_screen_workspace_op(int64_t max_rows, int64_t local_vocab, c10::Device device) {
    TORCH_CHECK(max_rows >= 1 && max_rows <= kLmScreenMaxRows, "max_rows must be in 1..8");
    const int dev = device.has_index() ? device.index() : c10::cuda::current_device();
    c10::cuda::CUDAGuard guard(dev);
    (void)get_lmhead_screen_workspace(dev, local_vocab);
}

torch::Tensor lm_head_build_exact_screen_op(torch::Tensor weight_bf16) {
    TORCH_CHECK(weight_bf16.is_cuda() && weight_bf16.scalar_type() == torch::kBFloat16, "weight_bf16 must be CUDA bfloat16");
    TORCH_CHECK(weight_bf16.dim() == 2 && weight_bf16.is_contiguous(), "weight_bf16 must be contiguous 2D [V, K]");
    const int64_t V = weight_bf16.size(0);
    const int64_t K = weight_bf16.size(1);
    TORCH_CHECK(V > 0 && K >= 128 && K <= kLmScreenMaxK && (K % 128) == 0, "Unsupported lm_head shape [", V, ", ", K, "]");

    const int dev = weight_bf16.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    TORCH_CHECK(!is_stream_capturing(st), "lm_head_build_exact_screen must run outside CUDA Graph capture");

    const auto L = LmHeadExactScreenLayout::compute(static_cast<size_t>(V), static_cast<size_t>(K));
    torch::Tensor screen = torch::empty(
        {static_cast<int64_t>(L.total_bytes)},
        torch::TensorOptions().device(torch::kCUDA, dev).dtype(torch::kUInt8)
    );
    uint8_t* base = screen.data_ptr<uint8_t>();
    sm121_lmhead_build_screen_kernel<<<static_cast<uint32_t>(V), 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(weight_bf16.data_ptr()),
        base + L.off_hi4,
        base + L.off_lo2,
        reinterpret_cast<uint16_t*>(base + L.off_scales),
        reinterpret_cast<uint32_t*>(base + L.off_rho_nu),
        reinterpret_cast<uint16_t*>(base + L.off_rho4),
        static_cast<int>(V),
        static_cast<int>(K)
    );
    (void)get_lmhead_screen_workspace(dev, V);
    return screen;
}

void lm_head_exact_screen_argmax_op(
    torch::Tensor x_bf16,
    torch::Tensor weight_bf16,
    torch::Tensor screen_buf,
    int64_t vocab_start,
    torch::Tensor out_max_logit,
    torch::Tensor out_best_id
) {
    TORCH_CHECK(x_bf16.is_cuda() && weight_bf16.is_cuda() && screen_buf.is_cuda(), "lm_head screen tensors must be on CUDA");
    TORCH_CHECK(x_bf16.scalar_type() == torch::kBFloat16 && weight_bf16.scalar_type() == torch::kBFloat16, "x and weight must be bfloat16");
    TORCH_CHECK(screen_buf.scalar_type() == torch::kUInt8 && screen_buf.is_contiguous(), "screen_buf must be contiguous uint8");
    TORCH_CHECK(out_max_logit.is_cuda() && out_max_logit.scalar_type() == torch::kFloat32 && out_max_logit.is_contiguous(), "out_max_logit must be contiguous float32");
    TORCH_CHECK(out_best_id.is_cuda() && out_best_id.scalar_type() == torch::kInt64 && out_best_id.is_contiguous(), "out_best_id must be contiguous int64");
    TORCH_CHECK(x_bf16.dim() == 2 && weight_bf16.dim() == 2 && weight_bf16.is_contiguous(), "Expected 2D x and contiguous 2D weight");

    const int64_t M = x_bf16.size(0);
    const int64_t K = x_bf16.size(1);
    const int64_t V = weight_bf16.size(0);
    if (M == 0) return;
    TORCH_CHECK(M >= 1 && M <= kLmScreenMaxRows, "lm_head_exact_screen_argmax supports M in 1..8, got ", M);
    TORCH_CHECK(weight_bf16.size(1) == K && K >= 128 && K <= kLmScreenMaxK && (K % 128) == 0, "Invalid K=", K);
    TORCH_CHECK(x_bf16.stride(1) == 1, "x_bf16 last dim must be contiguous");
    TORCH_CHECK(out_max_logit.numel() >= M && out_best_id.numel() >= M, "output buffers too small");

    const auto L = LmHeadExactScreenLayout::compute(static_cast<size_t>(V), static_cast<size_t>(K));
    TORCH_CHECK(static_cast<size_t>(screen_buf.numel()) >= L.total_bytes, "screen_buf size mismatch");

    const int dev = x_bf16.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    DeviceLmHeadScreenWorkspace& ws = get_lmhead_screen_workspace(dev, V);

    const auto* x_ptr = reinterpret_cast<const uint16_t*>(x_bf16.data_ptr());
    const auto* w_ptr = reinterpret_cast<const uint16_t*>(weight_bf16.data_ptr());
    const uint8_t* s_base = screen_buf.data_ptr<uint8_t>();
    auto* xi8_ptr = reinterpret_cast<uint32_t*>(ws.x_i8_u32.data_ptr<int32_t>());
    auto* xsc_ptr = ws.x_scale.data_ptr<float>();
    auto* xh_ptr = ws.xhat_l2.data_ptr<float>();
    auto* dx_ptr = ws.dx_tot.data_ptr<float>();
    auto* ap4_ptr = ws.approx4_buf.data_ptr<float>();
    auto* ub_ptr = ws.ub_buf.data_ptr<float>();
    auto* tval_ptr = ws.tile_best_val.data_ptr<float>();
    auto* trow_ptr = ws.tile_best_row.data_ptr<int32_t>();
    auto* smax_ptr = ws.seed_max.data_ptr<float>();
    auto* cval_ptr = ws.cta_best_val.data_ptr<float>();
    auto* crow_ptr = ws.cta_best_row.data_ptr<int32_t>();

    const int64_t stride_x_m = x_bf16.stride(0);
    const int n_tiles = static_cast<int>((V + 7) / 8);
    const bool use_2stage = lmhead_2stage_screen_enabled();

    sm121_lmhead_screen_quant_x_kernel<<<static_cast<uint32_t>(M), 256, 0, st>>>(
        x_ptr, stride_x_m, xi8_ptr, xsc_ptr, xh_ptr, dx_ptr, static_cast<int>(M), static_cast<int>(K)
    );

    const size_t n_u32 = static_cast<size_t>(K >> 2);
    const size_t n_groups_sz = static_cast<size_t>(K >> 5);
    const size_t n_super_sz = static_cast<size_t>(K >> 7);
    const size_t pass1_row_smem =
        n_u32 * sizeof(uint32_t) + n_groups_sz * sizeof(float) + 2ULL * n_super_sz * sizeof(float);

    auto launch_pass1_slice = [&](auto tm_tag, int64_t m_off, int64_t m_cnt) {
        constexpr int kTM = decltype(tm_tag)::value;
        const size_t smem_bytes = static_cast<size_t>(kTM) * pass1_row_smem;
        const size_t u_off = static_cast<size_t>(m_off);
        if (use_2stage) {
            sm121_lmhead_screen_pass1a_hi4_kernel<kTM><<<static_cast<uint32_t>(n_tiles), 256, smem_bytes, st>>>(
                s_base + L.off_hi4,
                reinterpret_cast<const uint16_t*>(s_base + L.off_scales),
                reinterpret_cast<const uint32_t*>(s_base + L.off_rho_nu),
                reinterpret_cast<const uint16_t*>(s_base + L.off_rho4),
                xi8_ptr + u_off * n_u32,
                xsc_ptr + u_off * n_groups_sz,
                xh_ptr + u_off * n_super_sz,
                dx_ptr + u_off * n_super_sz,
                ap4_ptr + u_off * static_cast<size_t>(V),
                ub_ptr + u_off * static_cast<size_t>(V),
                tval_ptr + u_off * static_cast<size_t>(n_tiles),
                trow_ptr + u_off * static_cast<size_t>(n_tiles),
                static_cast<int>(m_cnt), static_cast<int>(V), static_cast<int>(K), n_tiles
            );
        } else {
            sm121_lmhead_screen_pass1_kernel<kTM><<<static_cast<uint32_t>(n_tiles), 256, smem_bytes, st>>>(
                s_base + L.off_hi4,
                s_base + L.off_lo2,
                reinterpret_cast<const uint16_t*>(s_base + L.off_scales),
                reinterpret_cast<const uint32_t*>(s_base + L.off_rho_nu),
                xi8_ptr + u_off * n_u32,
                xsc_ptr + u_off * n_groups_sz,
                xh_ptr + u_off * n_super_sz,
                dx_ptr + u_off * n_super_sz,
                ub_ptr + u_off * static_cast<size_t>(V),
                tval_ptr + u_off * static_cast<size_t>(n_tiles),
                trow_ptr + u_off * static_cast<size_t>(n_tiles),
                static_cast<int>(m_cnt), static_cast<int>(V), static_cast<int>(K), n_tiles
            );
        }
    };

    if (M == 1) {
        launch_pass1_slice(std::integral_constant<int, 1>{}, 0, 1);
    } else if (M == 2) {
        launch_pass1_slice(std::integral_constant<int, 2>{}, 0, 2);
    } else if (M <= 4) {
        launch_pass1_slice(std::integral_constant<int, 4>{}, 0, M);
    } else if (M <= 6 && 6ULL * pass1_row_smem <= kSm121DefaultDynSmemMax) {
        launch_pass1_slice(std::integral_constant<int, 6>{}, 0, M);
    } else if (8ULL * pass1_row_smem <= kSm121DefaultDynSmemMax) {
        launch_pass1_slice(std::integral_constant<int, 8>{}, 0, M);
    } else {
        // K > 4096 fallback: stay within standard 48 KiB dynamic SMEM without cudaFuncSetAttribute.
        launch_pass1_slice(std::integral_constant<int, 4>{}, 0, 4);
        launch_pass1_slice(std::integral_constant<int, 4>{}, 4, M - 4);
    }

    sm121_lmhead_screen_seed_kernel<<<static_cast<uint32_t>(M), 256, 0, st>>>(
        w_ptr, x_ptr, stride_x_m, tval_ptr, trow_ptr, smax_ptr,
        static_cast<int>(V), static_cast<int>(K), n_tiles
    );

    const dim3 pass2_grid(static_cast<uint32_t>(kLmScreenPass2Ctas), static_cast<uint32_t>(M), 1U);
    if (use_2stage) {
        sm121_lmhead_screen_pass2_planar_bf16_kernel<<<pass2_grid, 256, pass1_row_smem, st>>>(
            w_ptr, x_ptr, stride_x_m,
            s_base + L.off_lo2,
            reinterpret_cast<const uint16_t*>(s_base + L.off_scales),
            reinterpret_cast<const uint32_t*>(s_base + L.off_rho_nu),
            xi8_ptr, xsc_ptr, xh_ptr, dx_ptr,
            ap4_ptr, ub_ptr, smax_ptr, cval_ptr, crow_ptr,
            static_cast<int>(V), static_cast<int>(K)
        );
    } else {
        sm121_lmhead_screen_pass2_bf16_kernel<<<pass2_grid, 256, 0, st>>>(
            w_ptr, x_ptr, stride_x_m, ub_ptr, smax_ptr, cval_ptr, crow_ptr,
            static_cast<int>(V), static_cast<int>(K)
        );
    }

    sm121_lmhead_screen_reduce_kernel<<<static_cast<uint32_t>(M), 64, 0, st>>>(
        cval_ptr, crow_ptr,
        out_max_logit.data_ptr<float>(),
        out_best_id.data_ptr<int64_t>(),
        static_cast<int>(V),
        vocab_start
    );
}

// ============================================================================
// PART 8: SM121 M <= 8 Launch-Free Inline-Quant & Swizzled-QA MXFP8 GEMV
// ============================================================================

constexpr int kMxfp8SmallMMax = 8;
constexpr int kMxfp8SmallKMax = 8192;

M5_DEVICE size_t m5_f8_128x4_offset(uint32_t row, uint32_t group, uint32_t num_gt) noexcept {
    return static_cast<size_t>(group & 3U) +
           ((static_cast<size_t>(row >> 7) * num_gt + static_cast<size_t>(group >> 2)) << 9) +
           (static_cast<size_t>(row & 31U) << 4) +
           (static_cast<size_t>((row >> 5) & 3U) << 2);
}

M5_DEVICE uint32_t m5_fetch_f8_128x4_u32(const uint8_t* scale_swiz, uint32_t row, uint32_t gt, uint32_t num_gt) noexcept {
    const size_t off =
        ((static_cast<size_t>(row >> 7) * num_gt + static_cast<size_t>(gt)) << 9) +
        (static_cast<size_t>(row & 31U) << 4) +
        (static_cast<size_t>((row >> 5) & 3U) << 2);
    return *reinterpret_cast<const uint32_t*>(scale_swiz + off);
}

template <int TILE_M, bool kPreQuant>
__global__ void __launch_bounds__(256, (TILE_M <= 4 ? 3 : 2)) sm121_mxfp8_small_m_gemv_kernel(
    const uint16_t* __restrict__ x_bf16,
    int64_t stride_x_m,
    const uint8_t* __restrict__ q_fp8,
    const uint8_t* __restrict__ q_scale_swiz,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_scale_swiz,
    const uint16_t* __restrict__ bias_bf16,
    uint16_t* __restrict__ out_bf16,
    int64_t stride_out_m,
    int M,
    int N,
    int K,
    int row_offset
) {
    extern __shared__ uint4 smem_u4[];
    const uint32_t n_u4 = static_cast<uint32_t>(K >> 4);
    const uint32_t n_u32 = static_cast<uint32_t>(K >> 2);
    const uint32_t n_groups = static_cast<uint32_t>(K >> 5);
    const uint32_t num_gt = static_cast<uint32_t>(K >> 7);

    uint4* s_x_u4 = smem_u4;
    uint32_t* s_x_u32 = reinterpret_cast<uint32_t*>(s_x_u4);
    float* s_xs = reinterpret_cast<float*>(s_x_u4 + TILE_M * n_u4);

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;
    const int row_n = static_cast<int>(blockIdx.x * 8U + wid);

    // Stage/quantize M <= 8 activation rows into SMEM once per CTA
    const int valid_m = (M < TILE_M) ? M : TILE_M;
    if constexpr (kPreQuant) {
        const auto* q_u4 = reinterpret_cast<const uint4*>(q_fp8 + static_cast<size_t>(row_offset) * static_cast<size_t>(K));
        const uint32_t total_u4 = static_cast<uint32_t>(valid_m) * n_u4;
        for (uint32_t idx = tid; idx < total_u4; idx += 256U) {
            s_x_u4[idx] = q_u4[idx];
        }
        const uint32_t total_g = static_cast<uint32_t>(valid_m) * n_groups;
        const uint32_t row_off_u32 = static_cast<uint32_t>(row_offset);
        for (uint32_t idx = tid; idx < total_g; idx += 256U) {
            const uint32_t m = idx / n_groups;
            const uint32_t g = idx - m * n_groups;
            s_xs[idx] = m5_ue8m0_to_f32(q_scale_swiz[m5_f8_128x4_offset(row_off_u32 + m, g, num_gt)]);
        }
    } else {
        // 4 threads (1 sub-quad) quantize 1 MXFP8 block of 32 BF16 values (8 BF16s per thread)
        const uint32_t total_vec8 = static_cast<uint32_t>(valid_m) * (static_cast<uint32_t>(K) >> 3);
        const uint32_t vecs_per_row = static_cast<uint32_t>(K) >> 3;
        for (uint32_t idx = tid; idx < total_vec8; idx += 256U) {
            const uint32_t m = idx / vecs_per_row;
            const uint32_t v8 = idx - m * vecs_per_row;
            const uint16_t* x_ptr = x_bf16 + static_cast<int64_t>(row_offset + static_cast<int>(m)) * stride_x_m + (v8 << 3);
            float yf[8];
            if ((reinterpret_cast<uintptr_t>(x_ptr) & 15ULL) == 0ULL) {
                const uint4 xv = *reinterpret_cast<const uint4*>(x_ptr);
                wide_unpack_bf16x8(xv, yf);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    yf[i] = bf16_u16_to_f32(x_ptr[i]);
                }
            }
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                amax = fmaxf(amax, fabsf(yf[i]));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));

            const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
            const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFFU);
            const uint32_t mantissa = bits & 0x7FFFFFU;
            const int32_t round_up =
                ((mantissa != 0U) && ((exponent != 0) || (mantissa > 0x400000U))) ? 1 : 0;
            const int32_t e8m0 = (exponent + round_up < 254) ? (exponent + round_up) : 254;
            const float inv_scale =
                (e8m0 == 0) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254 - e8m0) << 23);

            const uint2 qv = wide_pack_f32x8_to_fp8_e4m3(yf, inv_scale);
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(s_x_u4) + static_cast<size_t>(m) * K + (v8 << 3)) = qv;
            if ((v8 & 3U) == 0U) {
                s_xs[m * n_groups + (v8 >> 2)] = m5_ue8m0_to_f32(static_cast<uint8_t>(e8m0));
            }
        }
    }
    __syncthreads();

    if (row_n >= N) return;

    const uint8_t* w_row = w_fp8 + static_cast<size_t>(row_n) * K;
    const auto* w_row_u4 = reinterpret_cast<const uint4*>(w_row);
    const auto* w_row_u32 = reinterpret_cast<const uint32_t*>(w_row);

    float acc[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        acc[m] = 0.0f;
    }

    const uint32_t n_chunks512 = static_cast<uint32_t>(K >> 9);
    const uint32_t g_local = lane >> 1;      // 0..15
    const uint32_t g_word = g_local >> 2;    // 0..3
    const uint32_t g_shift = (g_local & 3U) << 3;

    for (uint32_t c512 = 0U; c512 < n_chunks512; ++c512) {
        const uint4 wv = moe_ld_u4_cs(w_row_u4 + (c512 << 5) + lane);
        uint32_t ws_lane = 0U;
        if (lane < 4U) {
            ws_lane = m5_fetch_f8_128x4_u32(w_scale_swiz, static_cast<uint32_t>(row_n), (c512 << 2) + lane, num_gt);
        }
        const uint32_t ws_pack = __shfl_sync(0xFFFFFFFFU, ws_lane, g_word);
        const float sw = m5_ue8m0_to_f32(static_cast<uint8_t>((ws_pack >> g_shift) & 0xFFU));

        const float4 wf0 = m5_e4m3x4_to_f4(wv.x);
        const float4 wf1 = m5_e4m3x4_to_f4(wv.y);
        const float4 wf2 = m5_e4m3x4_to_f4(wv.z);
        const float4 wf3 = m5_e4m3x4_to_f4(wv.w);

        const uint32_t u4_off = (c512 << 5) + lane;
        const uint32_t g_idx = (c512 << 4) + g_local;

        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < M) {
                const uint4 xv = s_x_u4[static_cast<uint32_t>(m) * n_u4 + u4_off];
                float p = 0.0f;
                {
                    const float4 xf0 = m5_e4m3x4_to_f4(xv.x);
                    p = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf0.z, xf0.z, fmaf(wf0.w, xf0.w, p))));
                }
                {
                    const float4 xf1 = m5_e4m3x4_to_f4(xv.y);
                    p = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, fmaf(wf1.z, xf1.z, fmaf(wf1.w, xf1.w, p))));
                }
                {
                    const float4 xf2 = m5_e4m3x4_to_f4(xv.z);
                    p = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, fmaf(wf2.z, xf2.z, fmaf(wf2.w, xf2.w, p))));
                }
                {
                    const float4 xf3 = m5_e4m3x4_to_f4(xv.w);
                    p = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, fmaf(wf3.z, xf3.z, fmaf(wf3.w, xf3.w, p))));
                }
                acc[m] = fmaf(p, sw * s_xs[static_cast<uint32_t>(m) * n_groups + g_idx], acc[m]);
            }
        }
    }

    // 128-byte superblock tail for K % 512 != 0 (with K % 128 == 0, e.g. K = 768)
    const uint32_t sub_g = lane >> 3; // 0..3
    const uint32_t sub_shift = sub_g << 3;
    for (uint32_t gt = (n_chunks512 << 2); gt < num_gt; ++gt) {
        const uint32_t w32 = __ldcs(w_row_u32 + (gt << 5) + lane);
        uint32_t ws4 = 0U;
        if (lane == 0U) {
            ws4 = m5_fetch_f8_128x4_u32(w_scale_swiz, static_cast<uint32_t>(row_n), gt, num_gt);
        }
        ws4 = __shfl_sync(0xFFFFFFFFU, ws4, 0);
        const float sw = m5_ue8m0_to_f32(static_cast<uint8_t>((ws4 >> sub_shift) & 0xFFU));
        const float4 wf = m5_e4m3x4_to_f4(w32);
        const uint32_t u32_off = (gt << 5) + lane;
        const uint32_t g_idx = (gt << 2) + sub_g;

        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < M) {
                const float4 xf = m5_e4m3x4_to_f4(s_x_u32[static_cast<uint32_t>(m) * n_u32 + u32_off]);
                const float p = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, fmaf(wf.z, xf.z, wf.w * xf.w)));
                acc[m] = fmaf(p, sw * s_xs[static_cast<uint32_t>(m) * n_groups + g_idx], acc[m]);
            }
        }
    }

    const float bias_val = (bias_bf16 != nullptr) ? bf16_u16_to_f32(bias_bf16[row_n]) : 0.0f;
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        if (m < M) {
            float sum = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum += __shfl_down_sync(0xFFFFFFFFU, sum, off);
            }
            if (lane == 0U) {
                out_bf16[static_cast<size_t>(row_offset + m) * static_cast<size_t>(stride_out_m) + static_cast<size_t>(row_n)] =
                    f32_to_bf16_u16(sum + bias_val);
            }
        }
    }
}

void mxfp8_small_m_gemv_op(
    std::optional<torch::Tensor> x_bf16,
    std::optional<torch::Tensor> q_fp8,
    std::optional<torch::Tensor> q_scale,
    torch::Tensor weight,
    torch::Tensor weight_scale,
    std::optional<torch::Tensor> bias,
    torch::Tensor output
) {
    TORCH_CHECK(weight.is_cuda() && weight_scale.is_cuda() && output.is_cuda(), "mxfp8_small_m_gemv tensors must be on CUDA");
    TORCH_CHECK(weight.dim() == 2 && weight.is_contiguous(), "weight must be contiguous 2D [N, K]");
    TORCH_CHECK(weight_scale.is_contiguous() && weight_scale.scalar_type() == torch::kUInt8, "weight_scale must be contiguous uint8");
    TORCH_CHECK(
        output.dim() == 2 && output.stride(1) == 1 && output.stride(0) >= output.size(1) &&
            output.scalar_type() == torch::kBFloat16,
        "output must be 2D bfloat16 with stride(1) == 1 and stride(0) >= N"
    );

    const int64_t N = weight.size(0);
    const int64_t K = weight.size(1);
    const int64_t M = output.size(0);
    if (M == 0 || N == 0) return;

    TORCH_CHECK(M >= 1 && M <= kMxfp8SmallMMax, "mxfp8_small_m_gemv supports M in 1..8, got ", M);
    TORCH_CHECK(K >= 128 && K <= kMxfp8SmallKMax && (K % 128) == 0, "mxfp8_small_m_gemv requires 128 <= K <= 8192 and K % 128 == 0, got ", K);
    TORCH_CHECK(output.size(1) == N, "output shape mismatch");

    const int64_t pad_n = ((N + 127) / 128) * 128;
    const int64_t n_groups = K / 32;
    TORCH_CHECK(weight_scale.numel() == pad_n * n_groups, "weight_scale swizzled numel mismatch");

    const bool use_prequant = q_fp8.has_value();
    const uint16_t* x_ptr = nullptr;
    int64_t stride_x_m = 0;
    const uint8_t* q_ptr = nullptr;
    const uint8_t* qs_ptr = nullptr;

    if (use_prequant) {
        TORCH_CHECK(q_scale.has_value(), "q_scale required when q_fp8 is provided");
        TORCH_CHECK(q_fp8->is_cuda() && q_fp8->is_contiguous() && q_fp8->size(0) == M && q_fp8->size(1) == K, "q_fp8 shape/contiguity mismatch");
        const int64_t pad_m = ((M + 127) / 128) * 128;
        TORCH_CHECK(
            q_scale->is_cuda() && q_scale->is_contiguous() &&
                q_scale->scalar_type() == torch::kUInt8 && q_scale->numel() >= pad_m * n_groups,
            "q_scale swizzled buffer mismatch"
        );
        q_ptr = reinterpret_cast<const uint8_t*>(q_fp8->data_ptr());
        qs_ptr = q_scale->data_ptr<uint8_t>();
    } else {
        TORCH_CHECK(x_bf16.has_value(), "Either x_bf16 or (q_fp8, q_scale) must be provided");
        TORCH_CHECK(
            x_bf16->is_cuda() && x_bf16->scalar_type() == torch::kBFloat16 &&
                x_bf16->dim() == 2 && x_bf16->size(0) == M && x_bf16->size(1) == K && x_bf16->stride(1) == 1,
            "x_bf16 must be [M, K] CUDA bfloat16 with stride(1) == 1"
        );
        x_ptr = reinterpret_cast<const uint16_t*>(x_bf16->data_ptr());
        stride_x_m = x_bf16->stride(0);
    }

    const uint16_t* b_ptr = nullptr;
    if (bias.has_value()) {
        TORCH_CHECK(
            bias->is_cuda() && bias->is_contiguous() &&
                bias->scalar_type() == torch::kBFloat16 && bias->numel() == N,
            "bias must be contiguous CUDA bfloat16[N]"
        );
        b_ptr = reinterpret_cast<const uint16_t*>(bias->data_ptr());
    }

    const int dev = weight.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    const uint32_t grid_n = static_cast<uint32_t>((N + 7) / 8);

    const size_t row_smem = static_cast<size_t>(K) + static_cast<size_t>(n_groups) * sizeof(float);

    auto launch_slice = [&](auto tm_tag, auto pq_tag, int64_t m_off, int64_t m_cnt) {
        constexpr int kTM = decltype(tm_tag)::value;
        constexpr bool kPQ = decltype(pq_tag)::value;
        const size_t smem_bytes = static_cast<size_t>(kTM) * row_smem;
        sm121_mxfp8_small_m_gemv_kernel<kTM, kPQ><<<grid_n, 256, smem_bytes, st>>>(
            x_ptr,
            stride_x_m,
            q_ptr,
            qs_ptr,
            reinterpret_cast<const uint8_t*>(weight.data_ptr()),
            weight_scale.data_ptr<uint8_t>(),
            b_ptr,
            reinterpret_cast<uint16_t*>(output.data_ptr()),
            output.stride(0),
            static_cast<int>(m_cnt),
            static_cast<int>(N),
            static_cast<int>(K),
            static_cast<int>(m_off)
        );
    };

    auto dispatch_m = [&](auto pq_tag) {
        if (M == 1) {
            launch_slice(std::integral_constant<int, 1>{}, pq_tag, 0, 1);
        } else if (M == 2) {
            launch_slice(std::integral_constant<int, 2>{}, pq_tag, 0, 2);
        } else if (M <= 4) {
            launch_slice(std::integral_constant<int, 4>{}, pq_tag, 0, M);
        } else if (M <= 6 && 6ULL * row_smem <= kSm121DefaultDynSmemMax) {
            launch_slice(std::integral_constant<int, 6>{}, pq_tag, 0, M);
        } else if (8ULL * row_smem <= kSm121DefaultDynSmemMax) {
            launch_slice(std::integral_constant<int, 8>{}, pq_tag, 0, M);
        } else {
            // K > 5120 fallback: stay within standard 48 KiB dynamic SMEM without cudaFuncSetAttribute.
            launch_slice(std::integral_constant<int, 4>{}, pq_tag, 0, 4);
            launch_slice(std::integral_constant<int, 4>{}, pq_tag, 4, M - 4);
        }
    };

    if (use_prequant) {
        dispatch_m(std::true_type{});
    } else {
        dispatch_m(std::false_type{});
    }
}


// ============================================================================
// Part 9: SM121 Native 4-Head Tensor-Core DSA Indexer Scoring & Static Buffer
//   - Eliminates 4 -> 32 head zero-padding waste (8x fewer Tensor Core MMAs)
//   - Reuses a single per-device static FP32 score buffer (default 36 MiB)
//     across query sub-chunks (256 @ <=32K, 128 @ 64K, 64 @ 128K, 32 @ 256K),
//     removing dynamic [M, N_kv] logits allocations on 123.18 GiB GB10 UMA
//   - Early-exits [16 x 32] tiles completely outside [min_ks, max_ke)
//   - Named scalar registers only (STACK = 0, LOCAL = 0 under build_ops.py)
// ============================================================================

constexpr int kDsaIdxHeads = 4;
constexpr int kDsaIdxDim = 128;
constexpr int64_t kDefaultDsaScoreBudgetBytes = 36LL * 1024LL * 1024LL;

struct DeviceDsaIndexerWorkspace {
    int device_idx = -1;
    int64_t cap_floats = 0;
    torch::Tensor scores_buf;

    void ensure(int dev, int64_t req_floats) {
        if (device_idx == dev && req_floats <= cap_floats) {
            return;
        }
        const int64_t min_floats = kDefaultDsaScoreBudgetBytes / static_cast<int64_t>(sizeof(float));
        const int64_t alloc_floats = std::max<int64_t>(req_floats, min_floats);
        scores_buf = torch::empty(
            {alloc_floats},
            torch::TensorOptions().device(torch::kCUDA, dev).dtype(torch::kFloat32)
        );
        device_idx = dev;
        cap_floats = alloc_floats;
    }
};

DeviceDsaIndexerWorkspace& get_dsa_indexer_workspace(int dev, int64_t score_budget_bytes) {
    static std::mutex mu;
    static DeviceDsaIndexerWorkspace workspaces[16];
    TORCH_CHECK(dev >= 0 && dev < 16, "Unsupported CUDA device index: ", dev);
    const int64_t req_floats = std::max<int64_t>(
        1,
        (score_budget_bytes + static_cast<int64_t>(sizeof(float)) - 1) /
            static_cast<int64_t>(sizeof(float))
    );
    DeviceDsaIndexerWorkspace& ws = workspaces[dev];
    if (ws.device_idx != dev || req_floats > ws.cap_floats) {
        std::lock_guard<std::mutex> lock(mu);
        ws.ensure(dev, req_floats);
    }
    return ws;
}

void dsa_indexer_reserve_workspace_op(int64_t score_budget_bytes, c10::Device device) {
    const int dev = device.has_index() ? device.index() : c10::cuda::current_device();
    c10::cuda::CUDAGuard guard(dev);
    const int64_t budget = (score_budget_bytes > 0) ? score_budget_bytes : kDefaultDsaScoreBudgetBytes;
    (void)get_dsa_indexer_workspace(dev, budget);
}

M5_DEVICE void mma_e4m3_m16n8k32_4s(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1
) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0;
    (void)d1;
    (void)d2;
    (void)d3;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
#endif
}

template <bool kQAligned16, bool kKAligned16>
__global__ void __launch_bounds__(128, 4) sm121_dsa_indexer_score_tc_4h_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ w_eff,
    const uint8_t* __restrict__ k_quant,
    const float* __restrict__ k_scale,
    const int32_t* __restrict__ cu_seqlen_ks,
    const int32_t* __restrict__ cu_seqlen_ke,
    float* __restrict__ scores_out,
    int sub_m,
    int n_kv,
    int64_t stride_q_m,
    int64_t stride_w_m
) {
    __shared__ __align__(16) uint32_t s_q[16][kDsaIdxHeads][32];
    __shared__ float s_w[16][kDsaIdxHeads];
    __shared__ int32_t s_ks[16];
    __shared__ int32_t s_ke[16];
    __shared__ int32_t s_bounds[2];
    __shared__ __align__(16) uint32_t s_k[32][36];
    __shared__ float s_kscale[32];

    const int k_base = static_cast<int>(blockIdx.x) * 32;
    const int t_base = static_cast<int>(blockIdx.y) * 16;
    if (k_base >= n_kv || t_base >= sub_m) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int valid_t = (sub_m - t_base < 16) ? (sub_m - t_base) : 16;

    if (tid < 32) {
        int32_t ks_v = INT32_MAX;
        int32_t ke_v = 0;
        if (tid < valid_t) {
            ks_v = __ldg(cu_seqlen_ks + t_base + tid);
            ke_v = __ldg(cu_seqlen_ke + t_base + tid);
        }
        if (tid < 16) {
            s_ks[tid] = (tid < valid_t) ? ks_v : 0;
            s_ke[tid] = (tid < valid_t) ? ke_v : 0;
        }
        #pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
            const int32_t o_ks = __shfl_xor_sync(0xFFFFFFFFU, ks_v, offset);
            const int32_t o_ke = __shfl_xor_sync(0xFFFFFFFFU, ke_v, offset);
            ks_v = (o_ks < ks_v) ? o_ks : ks_v;
            ke_v = (o_ke > ke_v) ? o_ke : ke_v;
        }
        if (tid == 0) {
            s_bounds[0] = ks_v;
            s_bounds[1] = ke_v;
        }
    }
    __syncthreads();

    if (k_base >= s_bounds[1] || (k_base + 32) <= s_bounds[0]) {
        return;
    }

    for (int t = warp; t < valid_t; t += 4) {
        const uint8_t* q_row =
            q_fp8 + static_cast<size_t>(t_base + t) * static_cast<size_t>(stride_q_m);
        if constexpr (kQAligned16) {
            reinterpret_cast<uint4*>(s_q[t])[lane] =
                __ldg(reinterpret_cast<const uint4*>(q_row) + lane);
        } else {
            uint32_t* q_dst32 = &s_q[t][0][0];
            const uint32_t* q_src32 = reinterpret_cast<const uint32_t*>(q_row);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                q_dst32[lane * 4 + u] = __ldg(q_src32 + lane * 4 + u);
            }
        }
        if (lane < kDsaIdxHeads) {
            s_w[t][lane] = __ldg(
                w_eff + static_cast<size_t>(t_base + t) * static_cast<size_t>(stride_w_m) + lane
            );
        }
    }

    const int valid_k = (n_kv - k_base < 32) ? (n_kv - k_base) : 32;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = pass * 128 + tid;
        const int k = idx >> 3;
        const int u4 = idx & 7;
        if (k < valid_k) {
            const uint8_t* k_row =
                k_quant + static_cast<size_t>(k_base + k) * static_cast<size_t>(kDsaIdxDim);
            if constexpr (kKAligned16) {
                reinterpret_cast<uint4*>(s_k[k])[u4] =
                    moe_ld_u4_cs(reinterpret_cast<const uint4*>(k_row) + u4);
            } else {
                const uint32_t* k_src32 = reinterpret_cast<const uint32_t*>(k_row) + u4 * 4;
                s_k[k][u4 * 4 + 0] = __ldg(k_src32 + 0);
                s_k[k][u4 * 4 + 1] = __ldg(k_src32 + 1);
                s_k[k][u4 * 4 + 2] = __ldg(k_src32 + 2);
                s_k[k][u4 * 4 + 3] = __ldg(k_src32 + 3);
            }
        } else {
            reinterpret_cast<uint4*>(s_k[k])[u4] = make_uint4(0U, 0U, 0U, 0U);
        }
    }
    if (tid < 32) {
        s_kscale[tid] = (tid < valid_k) ? __ldg(k_scale + k_base + tid) : 0.0f;
    }
    __syncthreads();

    const int group = lane >> 2;
    const int tig = lane & 3;
    const int wk = warp * 8;
    const int my_k = wk + group;
    const bool my_k_ok = (my_k < valid_k);
    const uint32_t* kr = s_k[my_k];

    const bool r0_ok = (group < valid_t);
    const bool r1_ok = ((group + 8) < valid_t);

    float tot0 = 0.0f;
    float tot1 = 0.0f;
    float tot2 = 0.0f;
    float tot3 = 0.0f;

    #pragma unroll
    for (int h = 0; h < kDsaIdxHeads; ++h) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        const uint32_t* ql = s_q[group][h];
        const uint32_t* qh = s_q[group + 8][h];

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t a0 = r0_ok ? ql[ks * 8 + tig] : 0U;
            const uint32_t a1 = r1_ok ? qh[ks * 8 + tig] : 0U;
            const uint32_t a2 = r0_ok ? ql[ks * 8 + 4 + tig] : 0U;
            const uint32_t a3 = r1_ok ? qh[ks * 8 + 4 + tig] : 0U;
            const uint32_t b0 = my_k_ok ? kr[ks * 8 + tig] : 0U;
            const uint32_t b1 = my_k_ok ? kr[ks * 8 + 4 + tig] : 0U;
            mma_e4m3_m16n8k32_4s(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
        }

        const float w0 = r0_ok ? s_w[group][h] : 0.0f;
        const float w1 = r1_ok ? s_w[group + 8][h] : 0.0f;
        if (acc0 > 0.0f) tot0 = fmaf(w0, acc0, tot0);
        if (acc1 > 0.0f) tot1 = fmaf(w0, acc1, tot1);
        if (acc2 > 0.0f) tot2 = fmaf(w1, acc2, tot2);
        if (acc3 > 0.0f) tot3 = fmaf(w1, acc3, tot3);
    }

    const int local_c0 = wk + tig * 2;
    const int local_c1 = local_c0 + 1;
    const int j0 = k_base + local_c0;
    const int j1 = j0 + 1;
    const float ks0 = (local_c0 < valid_k) ? s_kscale[local_c0] : 0.0f;
    const float ks1 = (local_c1 < valid_k) ? s_kscale[local_c1] : 0.0f;

    if (r0_ok) {
        const int32_t row_ks = s_ks[group];
        const int32_t row_ke = s_ke[group];
        float* dst = scores_out + static_cast<size_t>(t_base + group) * static_cast<size_t>(n_kv);
        if (j0 < n_kv) {
            dst[j0] = (j0 >= row_ks && j0 < row_ke) ? (tot0 * ks0) : -INFINITY;
        }
        if (j1 < n_kv) {
            dst[j1] = (j1 >= row_ks && j1 < row_ke) ? (tot1 * ks1) : -INFINITY;
        }
    }
    if (r1_ok) {
        const int32_t row_ks = s_ks[group + 8];
        const int32_t row_ke = s_ke[group + 8];
        float* dst =
            scores_out + static_cast<size_t>(t_base + group + 8) * static_cast<size_t>(n_kv);
        if (j0 < n_kv) {
            dst[j0] = (j0 >= row_ks && j0 < row_ke) ? (tot2 * ks0) : -INFINITY;
        }
        if (j1 < n_kv) {
            dst[j1] = (j1 >= row_ks && j1 < row_ke) ? (tot3 * ks1) : -INFINITY;
        }
    }
}

// Wave 4D-3: BM=64 x BN=32 4-Head FP8 Tensor Core DSA Indexer Score Kernel.
//   - Reuses each 32-row k_quant + k_scale tile across 4x (64 vs 16) query rows in
//     38.16 KiB static SMEM (__launch_bounds__(128, 2), 2 CTAs/SM = 76.3 KiB <= 99 KiB),
//     skipping out-of-window 64-row CTAs and individual 16-row causal subtiles with
//     100.000% 0-ULP bitwise parity to BM=16.
template <bool kQAligned16, bool kKAligned16>
__global__ void __launch_bounds__(128, 2) sm121_dsa_indexer_score_tc_4h_bm64_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ w_eff,
    const uint8_t* __restrict__ k_quant,
    const float* __restrict__ k_scale,
    const int32_t* __restrict__ cu_seqlen_ks,
    const int32_t* __restrict__ cu_seqlen_ke,
    float* __restrict__ scores_out,
    int sub_m,
    int n_kv,
    int64_t stride_q_m,
    int64_t stride_w_m
) {
    __shared__ __align__(16) uint32_t s_q[64][kDsaIdxHeads][32];
    __shared__ float s_w[64][kDsaIdxHeads];
    __shared__ int32_t s_ks[64];
    __shared__ int32_t s_ke[64];
    __shared__ int32_t s_sub_ks[4];
    __shared__ int32_t s_sub_ke[4];
    __shared__ __align__(16) uint32_t s_k[32][36];
    __shared__ float s_kscale[32];

    const int k_base = static_cast<int>(blockIdx.x) * 32;
    const int t_base = static_cast<int>(blockIdx.y) * 64;
    if (k_base >= n_kv || t_base >= sub_m) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int valid_t = (sub_m - t_base < 64) ? (sub_m - t_base) : 64;

    // Each warp `qt = warp` (0..3) reduces one 16-row subtile `[qt*16 .. qt*16+15]`.
    {
        const int r_loc = warp * 16 + lane;
        const bool in_sub = (lane < 16) && (r_loc < valid_t);
        int32_t ks_v = in_sub ? __ldg(cu_seqlen_ks + t_base + r_loc) : INT32_MAX;
        int32_t ke_v = in_sub ? __ldg(cu_seqlen_ke + t_base + r_loc) : 0;
        if (lane < 16) {
            s_ks[r_loc] = in_sub ? ks_v : 0;
            s_ke[r_loc] = in_sub ? ke_v : 0;
        }
        #pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
            const int32_t o_ks = __shfl_xor_sync(0xFFFFFFFFU, ks_v, offset);
            const int32_t o_ke = __shfl_xor_sync(0xFFFFFFFFU, ke_v, offset);
            ks_v = (o_ks < ks_v) ? o_ks : ks_v;
            ke_v = (o_ke > ke_v) ? o_ke : ke_v;
        }
        if (lane == 0) {
            s_sub_ks[warp] = ks_v;
            s_sub_ke[warp] = ke_v;
        }
    }
    __syncthreads();

    int32_t g_ks = (s_sub_ks[0] < s_sub_ks[1]) ? s_sub_ks[0] : s_sub_ks[1];
    const int32_t g_ks23 = (s_sub_ks[2] < s_sub_ks[3]) ? s_sub_ks[2] : s_sub_ks[3];
    g_ks = (g_ks < g_ks23) ? g_ks : g_ks23;

    int32_t g_ke = (s_sub_ke[0] > s_sub_ke[1]) ? s_sub_ke[0] : s_sub_ke[1];
    const int32_t g_ke23 = (s_sub_ke[2] > s_sub_ke[3]) ? s_sub_ke[2] : s_sub_ke[3];
    g_ke = (g_ke > g_ke23) ? g_ke : g_ke23;

    if (k_base >= g_ke || (k_base + 32) <= g_ks) {
        return;
    }

    // Load active 16-row query subtiles and single shared 32-row KV tile.
    for (int qt = 0; qt < 4; ++qt) {
        const int q_off = qt * 16;
        if (q_off >= valid_t) break;
        if (k_base >= s_sub_ke[qt] || (k_base + 32) <= s_sub_ks[qt]) continue;
        const int sub_valid = (valid_t - q_off < 16) ? (valid_t - q_off) : 16;
        for (int t = warp; t < sub_valid; t += 4) {
            const int r = q_off + t;
            const uint8_t* q_row =
                q_fp8 + static_cast<size_t>(t_base + r) * static_cast<size_t>(stride_q_m);
            if constexpr (kQAligned16) {
                reinterpret_cast<uint4*>(s_q[r])[lane] =
                    __ldg(reinterpret_cast<const uint4*>(q_row) + lane);
            } else {
                uint32_t* q_dst32 = &s_q[r][0][0];
                const uint32_t* q_src32 = reinterpret_cast<const uint32_t*>(q_row);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    q_dst32[lane * 4 + u] = __ldg(q_src32 + lane * 4 + u);
                }
            }
            if (lane < kDsaIdxHeads) {
                s_w[r][lane] = __ldg(
                    w_eff + static_cast<size_t>(t_base + r) * static_cast<size_t>(stride_w_m) + lane
                );
            }
        }
    }

    const int valid_k = (n_kv - k_base < 32) ? (n_kv - k_base) : 32;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = pass * 128 + tid;
        const int k = idx >> 3;
        const int u4 = idx & 7;
        if (k < valid_k) {
            const uint8_t* k_row =
                k_quant + static_cast<size_t>(k_base + k) * static_cast<size_t>(kDsaIdxDim);
            if constexpr (kKAligned16) {
                reinterpret_cast<uint4*>(s_k[k])[u4] =
                    moe_ld_u4_cs(reinterpret_cast<const uint4*>(k_row) + u4);
            } else {
                const uint32_t* k_src32 = reinterpret_cast<const uint32_t*>(k_row) + u4 * 4;
                s_k[k][u4 * 4 + 0] = __ldg(k_src32 + 0);
                s_k[k][u4 * 4 + 1] = __ldg(k_src32 + 1);
                s_k[k][u4 * 4 + 2] = __ldg(k_src32 + 2);
                s_k[k][u4 * 4 + 3] = __ldg(k_src32 + 3);
            }
        } else {
            reinterpret_cast<uint4*>(s_k[k])[u4] = make_uint4(0U, 0U, 0U, 0U);
        }
    }
    if (tid < 32) {
        s_kscale[tid] = (tid < valid_k) ? __ldg(k_scale + k_base + tid) : 0.0f;
    }
    __syncthreads();

    const int group = lane >> 2;
    const int tig = lane & 3;
    const int wk = warp * 8;
    const int my_k = wk + group;
    const bool my_k_ok = (my_k < valid_k);
    const uint32_t* kr = s_k[my_k];

    const int local_c0 = wk + tig * 2;
    const int local_c1 = local_c0 + 1;
    const int j0 = k_base + local_c0;
    const int j1 = j0 + 1;
    const float ks0 = (local_c0 < valid_k) ? s_kscale[local_c0] : 0.0f;
    const float ks1 = (local_c1 < valid_k) ? s_kscale[local_c1] : 0.0f;

    // Preload all 8 (b0, b1) FP8x4 K fragments for this thread into registers once!
    uint32_t kb0[4];
    uint32_t kb1[4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        kb0[ks] = my_k_ok ? kr[ks * 8 + tig] : 0U;
        kb1[ks] = my_k_ok ? kr[ks * 8 + 4 + tig] : 0U;
    }

    for (int qt = 0; qt < 4; ++qt) {
        const int q_off = qt * 16;
        if (q_off >= valid_t) break;
        if (k_base >= s_sub_ke[qt] || (k_base + 32) <= s_sub_ks[qt]) continue;

        const int r0 = q_off + group;
        const int r1 = r0 + 8;
        const bool r0_ok = (r0 < valid_t);
        const bool r1_ok = (r1 < valid_t);

        float tot0 = 0.0f;
        float tot1 = 0.0f;
        float tot2 = 0.0f;
        float tot3 = 0.0f;

        #pragma unroll
        for (int h = 0; h < kDsaIdxHeads; ++h) {
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;
            const uint32_t* ql = s_q[r0][h];
            const uint32_t* qh = s_q[r1][h];

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t a0 = r0_ok ? ql[ks * 8 + tig] : 0U;
                const uint32_t a1 = r1_ok ? qh[ks * 8 + tig] : 0U;
                const uint32_t a2 = r0_ok ? ql[ks * 8 + 4 + tig] : 0U;
                const uint32_t a3 = r1_ok ? qh[ks * 8 + 4 + tig] : 0U;
                mma_e4m3_m16n8k32_4s(
                    acc0, acc1, acc2, acc3, a0, a1, a2, a3, kb0[ks], kb1[ks]
                );
            }

            const float w0 = r0_ok ? s_w[r0][h] : 0.0f;
            const float w1 = r1_ok ? s_w[r1][h] : 0.0f;
            if (acc0 > 0.0f) tot0 = fmaf(w0, acc0, tot0);
            if (acc1 > 0.0f) tot1 = fmaf(w0, acc1, tot1);
            if (acc2 > 0.0f) tot2 = fmaf(w1, acc2, tot2);
            if (acc3 > 0.0f) tot3 = fmaf(w1, acc3, tot3);
        }

        if (r0_ok) {
            const int32_t row_ks = s_ks[r0];
            const int32_t row_ke = s_ke[r0];
            float* dst = scores_out + static_cast<size_t>(t_base + r0) * static_cast<size_t>(n_kv);
            if (j0 < n_kv) {
                dst[j0] = (j0 >= row_ks && j0 < row_ke) ? (tot0 * ks0) : -INFINITY;
            }
            if (j1 < n_kv) {
                dst[j1] = (j1 >= row_ks && j1 < row_ke) ? (tot1 * ks1) : -INFINITY;
            }
        }
        if (r1_ok) {
            const int32_t row_ks = s_ks[r1];
            const int32_t row_ke = s_ke[r1];
            float* dst = scores_out + static_cast<size_t>(t_base + r1) * static_cast<size_t>(n_kv);
            if (j0 < n_kv) {
                dst[j0] = (j0 >= row_ks && j0 < row_ke) ? (tot2 * ks0) : -INFINITY;
            }
            if (j1 < n_kv) {
                dst[j1] = (j1 >= row_ks && j1 < row_ke) ? (tot3 * ks1) : -INFINITY;
            }
        }
    }
}

torch::Tensor dsa_indexer_score_4h_prefill_op(
    const torch::Tensor& q_fp8,
    const torch::Tensor& weights,
    const torch::Tensor& k_quant,
    const torch::Tensor& k_scale,
    const torch::Tensor& cu_seqlen_ks,
    const torch::Tensor& cu_seqlen_ke
) {
    TORCH_CHECK(q_fp8.is_cuda(), "q_fp8 must be a CUDA tensor");
    TORCH_CHECK(
        q_fp8.dim() == 3 && q_fp8.size(1) >= kDsaIdxHeads && q_fp8.size(2) == kDsaIdxDim &&
            q_fp8.stride(1) == kDsaIdxDim && q_fp8.stride(2) == 1 && q_fp8.element_size() == 1,
        "q_fp8 must have shape [M, >=4, 128] with contiguous headxdim bytes"
    );
    const int64_t sub_m = q_fp8.size(0);
    TORCH_CHECK(
        weights.is_cuda() && weights.scalar_type() == torch::kFloat32 && weights.dim() == 2 &&
            weights.size(0) == sub_m && weights.size(1) >= kDsaIdxHeads && weights.stride(1) == 1,
        "weights must be CUDA float32 [M, >=4] with stride(1) == 1"
    );
    TORCH_CHECK(
        k_quant.is_cuda() && k_quant.is_contiguous() && k_quant.dim() == 2 &&
            k_quant.size(1) == kDsaIdxDim && k_quant.element_size() == 1,
        "k_quant must be contiguous CUDA 1-byte [N_kv, 128]"
    );
    const int64_t n_kv = k_quant.size(0);
    const bool scale_is_f32_1d =
        (k_scale.scalar_type() == torch::kFloat32 && k_scale.dim() == 1 && k_scale.size(0) == n_kv);
    const bool scale_is_u8_4 =
        (k_scale.scalar_type() == torch::kUInt8 && k_scale.dim() == 2 &&
         k_scale.size(0) == n_kv && k_scale.size(1) == 4);
    TORCH_CHECK(
        k_scale.is_cuda() && k_scale.is_contiguous() && (scale_is_f32_1d || scale_is_u8_4),
        "k_scale must be contiguous CUDA float32[N_kv] or uint8[N_kv, 4]"
    );
    TORCH_CHECK(
        (reinterpret_cast<uintptr_t>(k_scale.data_ptr()) & 3ULL) == 0ULL,
        "k_scale base pointer must be 4-byte aligned"
    );
    TORCH_CHECK(
        cu_seqlen_ks.is_cuda() && cu_seqlen_ks.is_contiguous() &&
            cu_seqlen_ks.scalar_type() == torch::kInt32 && cu_seqlen_ks.dim() == 1 &&
            cu_seqlen_ks.size(0) == sub_m,
        "cu_seqlen_ks must be contiguous CUDA int32[M]"
    );
    TORCH_CHECK(
        cu_seqlen_ke.is_cuda() && cu_seqlen_ke.is_contiguous() &&
            cu_seqlen_ke.scalar_type() == torch::kInt32 && cu_seqlen_ke.dim() == 1 &&
            cu_seqlen_ke.size(0) == sub_m,
        "cu_seqlen_ke must be contiguous CUDA int32[M]"
    );

    const int dev = q_fp8.get_device();
    c10::cuda::CUDAGuard guard(dev);
    if (sub_m == 0 || n_kv == 0) {
        return torch::empty(
            {sub_m, n_kv},
            torch::TensorOptions().device(torch::kCUDA, dev).dtype(torch::kFloat32)
        );
    }

    const int64_t req_bytes = sub_m * n_kv * static_cast<int64_t>(sizeof(float));
    DeviceDsaIndexerWorkspace& ws = get_dsa_indexer_workspace(dev, req_bytes);
    torch::Tensor scores_view = ws.scores_buf.as_strided({sub_m, n_kv}, {n_kv, 1});

    const uint8_t* q_ptr = reinterpret_cast<const uint8_t*>(q_fp8.data_ptr());
    const float* w_ptr = weights.data_ptr<float>();
    const uint8_t* k_ptr = reinterpret_cast<const uint8_t*>(k_quant.data_ptr());
    const float* ks_ptr = reinterpret_cast<const float*>(k_scale.data_ptr());
    const int64_t stride_q_m = q_fp8.stride(0);
    const int64_t stride_w_m = weights.stride(0);

    const bool q_aligned16 =
        ((reinterpret_cast<uintptr_t>(q_ptr) & 15ULL) == 0ULL) && ((stride_q_m & 15LL) == 0LL);
    const bool k_aligned16 = ((reinterpret_cast<uintptr_t>(k_ptr) & 15ULL) == 0ULL);
    if (!q_aligned16) {
        TORCH_CHECK(
            ((reinterpret_cast<uintptr_t>(q_ptr) & 3ULL) == 0ULL) && ((stride_q_m & 3LL) == 0LL),
            "q_fp8 pointer/stride must be at least 4-byte aligned"
        );
    }
    if (!k_aligned16) {
        TORCH_CHECK(
            (reinterpret_cast<uintptr_t>(k_ptr) & 3ULL) == 0ULL,
            "k_quant pointer must be at least 4-byte aligned"
        );
    }

    const uint32_t grid_x = static_cast<uint32_t>((n_kv + 31) / 32);
    const bool use_bm64 = (sub_m >= 32) && dsa_indexer_4h_bm64_enabled();
    const uint32_t grid_y = use_bm64
                                ? static_cast<uint32_t>((sub_m + 63) / 64)
                                : static_cast<uint32_t>((sub_m + 15) / 16);
    TORCH_CHECK(grid_y <= 65535U, "sub_m exceeds CUDA gridDim.y limit: ", sub_m);

    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    dim3 grid(grid_x, grid_y, 1U);
    if (use_bm64) {
        if (q_aligned16 && k_aligned16) {
            sm121_dsa_indexer_score_tc_4h_bm64_kernel<true, true><<<grid, 128, 0, st>>>(
                q_ptr,
                w_ptr,
                k_ptr,
                ks_ptr,
                cu_seqlen_ks.data_ptr<int32_t>(),
                cu_seqlen_ke.data_ptr<int32_t>(),
                scores_view.data_ptr<float>(),
                static_cast<int>(sub_m),
                static_cast<int>(n_kv),
                stride_q_m,
                stride_w_m
            );
        } else {
            sm121_dsa_indexer_score_tc_4h_bm64_kernel<false, false><<<grid, 128, 0, st>>>(
                q_ptr,
                w_ptr,
                k_ptr,
                ks_ptr,
                cu_seqlen_ks.data_ptr<int32_t>(),
                cu_seqlen_ke.data_ptr<int32_t>(),
                scores_view.data_ptr<float>(),
                static_cast<int>(sub_m),
                static_cast<int>(n_kv),
                stride_q_m,
                stride_w_m
            );
        }
    } else if (q_aligned16 && k_aligned16) {
        sm121_dsa_indexer_score_tc_4h_kernel<true, true><<<grid, 128, 0, st>>>(
            q_ptr,
            w_ptr,
            k_ptr,
            ks_ptr,
            cu_seqlen_ks.data_ptr<int32_t>(),
            cu_seqlen_ke.data_ptr<int32_t>(),
            scores_view.data_ptr<float>(),
            static_cast<int>(sub_m),
            static_cast<int>(n_kv),
            stride_q_m,
            stride_w_m
        );
    } else {
        sm121_dsa_indexer_score_tc_4h_kernel<false, false><<<grid, 128, 0, st>>>(
            q_ptr,
            w_ptr,
            k_ptr,
            ks_ptr,
            cu_seqlen_ks.data_ptr<int32_t>(),
            cu_seqlen_ke.data_ptr<int32_t>(),
            scores_view.data_ptr<float>(),
            static_cast<int>(sub_m),
            static_cast<int>(n_kv),
            stride_q_m,
            stride_w_m
        );
    }
    return scores_view;
}

M5_DEVICE uint32_t m5_dsa_score_to_ordered_u32(float v) noexcept {
    if (!(v == v)) {
        return 0U;
    }
    if (v == 0.0f) {
        return 0x80000000U;
    }
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000U) ? (~u) : (u | 0x80000000U);
}

// Wave 6E: 1024-Thread (32-Warp, 4x Active Threads at 128K) Vectorized float4 Zero-Bypass 4096-Bin
//          + 2-Scan Direct-SMEM-Emit DSA Top-K Prefill Kernel (0/2048 index diffs, STACK=0, LOCAL=0).
//   - Launches 1,024 threads/CTA (32,768 active threads across 32 SMs at 128K m_sub=32 vs 8,192).
//   - Eliminates the 3rd 131K L2 scan whenever above_12 + nz_in_zero_bin <= 4,096 (>99.9% of rows):
//     Scan #2 compacts (u, rel) in strictly ascending rel order at 4,096 elems/step (1 barrier/step),
//     resolves lower-20-bit ties in SMEM, and emits all 2,048 indices directly from SMEM in 1 step!
__global__ void __launch_bounds__(1024, 1) sm121_dsa_indexer_topk_prefill_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ cu_seqlen_ks,
    const int32_t* __restrict__ cu_seqlen_ke,
    int32_t* __restrict__ out_indices,
    int num_rows,
    int n_kv,
    int64_t stride_s0,
    int64_t stride_out0,
    int topk
) {
    __shared__ uint32_t s_hist[4096];
    __shared__ int32_t s_cand_rel[4096];
    __shared__ uint32_t s_sub_hist[256];
    __shared__ uint32_t s_w_sum[32];
    __shared__ int32_t s_w_eq[32];
    __shared__ int32_t s_w_take[32];
    __shared__ uint32_t s_total_zeros;
    __shared__ uint32_t s_chosen_b12;
    __shared__ uint32_t s_bucket_cnt;
    __shared__ uint32_t s_above_12;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int32_t s_rem_k;

    const int row = static_cast<int>(blockIdx.x);
    if (row >= num_rows || topk <= 0) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5U;
    const uint32_t lane = tid & 31U;

    int32_t ks = __ldg(cu_seqlen_ks + row);
    int32_t ke = __ldg(cu_seqlen_ke + row);
    if (ks < 0) ks = 0;
    if (ke > n_kv) ke = n_kv;
    const int32_t row_len = (ke > ks) ? (ke - ks) : 0;

    int32_t* out_row = out_indices + static_cast<int64_t>(row) * stride_out0;
    if (row_len <= topk) {
        for (int i = static_cast<int>(tid); i < topk; i += 1024) {
            out_row[i] = (i < row_len) ? i : -1;
        }
        return;
    }

    reinterpret_cast<uint4*>(s_hist)[tid] = make_uint4(0U, 0U, 0U, 0U);
    __syncthreads();

    const float* row_scores = scores + static_cast<int64_t>(row) * stride_s0 + ks;
    const uintptr_t byte_addr = reinterpret_cast<uintptr_t>(row_scores);
    int32_t head_end = 0;
    int32_t vec4_cnt = 0;
    if ((byte_addr & 3ULL) == 0ULL) {
        const uint32_t mis = static_cast<uint32_t>((byte_addr >> 2U) & 3ULL);
        head_end = (mis == 0U) ? 0 : min(row_len, static_cast<int32_t>(4U - mis));
        vec4_cnt = (row_len - head_end) >> 2;
    }
    const int32_t tail_start = head_end + (vec4_cnt << 2);
    const float4* row_v4 = reinterpret_cast<const float4*>(row_scores + head_end);

    // Scan #1: 1024-thread 16B-aligned float4 12-bit histogram with register zero-counter bypass.
    uint32_t local_zeros = 0U;
    if (static_cast<int32_t>(tid) < head_end) {
        const uint32_t u = m5_dsa_score_to_ordered_u32(__ldg(row_scores + tid));
        if (u == 0x80000000U) {
            ++local_zeros;
        } else {
            atomicAdd(&s_hist[u >> 20U], 1U);
        }
    }
    for (int32_t v = static_cast<int32_t>(tid); v < vec4_cnt; v += 1024) {
        const float4 f4 = __ldg(row_v4 + v);
        const uint32_t u0 = m5_dsa_score_to_ordered_u32(f4.x);
        const uint32_t u1 = m5_dsa_score_to_ordered_u32(f4.y);
        const uint32_t u2 = m5_dsa_score_to_ordered_u32(f4.z);
        const uint32_t u3 = m5_dsa_score_to_ordered_u32(f4.w);
        if (u0 == 0x80000000U) ++local_zeros; else atomicAdd(&s_hist[u0 >> 20U], 1U);
        if (u1 == 0x80000000U) ++local_zeros; else atomicAdd(&s_hist[u1 >> 20U], 1U);
        if (u2 == 0x80000000U) ++local_zeros; else atomicAdd(&s_hist[u2 >> 20U], 1U);
        if (u3 == 0x80000000U) ++local_zeros; else atomicAdd(&s_hist[u3 >> 20U], 1U);
    }
    for (int32_t r = tail_start + static_cast<int32_t>(tid); r < row_len; r += 1024) {
        const uint32_t u = m5_dsa_score_to_ordered_u32(__ldg(row_scores + r));
        if (u == 0x80000000U) {
            ++local_zeros;
        } else {
            atomicAdd(&s_hist[u >> 20U], 1U);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_zeros += __shfl_down_sync(0xFFFFFFFFU, local_zeros, offset);
    }
    if (lane == 0U) {
        s_w_sum[wid] = local_zeros;
    }
    __syncthreads();

    if (wid == 0U) {
        uint32_t tot_z = s_w_sum[lane];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            tot_z += __shfl_down_sync(0xFFFFFFFFU, tot_z, offset);
        }
        if (lane == 0U) {
            s_total_zeros = tot_z;
            s_hist[0x800U] += tot_z;
        }
        __syncwarp();

        int32_t above = 0;
        for (int blk = 127; blk >= 0; --blk) {
            const uint32_t b = (static_cast<uint32_t>(blk) << 5U) + (31U - lane);
            const uint32_t c = s_hist[b];
            uint32_t inc = c;
            #pragma unroll
            for (uint32_t d = 1U; d < 32U; d <<= 1U) {
                const uint32_t n = __shfl_up_sync(0xFFFFFFFFU, inc, d);
                if (lane >= d) inc += n;
            }
            const uint32_t blk_tot = __shfl_sync(0xFFFFFFFFU, inc, 31);
            if (above + static_cast<int32_t>(blk_tot) >= topk) {
                const uint32_t hit_mask = __ballot_sync(0xFFFFFFFFU, (above + static_cast<int32_t>(inc)) >= topk);
                const uint32_t win_lane = static_cast<uint32_t>(__ffs(static_cast<int>(hit_mask)) - 1);
                const uint32_t win_inc = __shfl_sync(0xFFFFFFFFU, inc, static_cast<int>(win_lane));
                const uint32_t win_cnt = __shfl_sync(0xFFFFFFFFU, c, static_cast<int>(win_lane));
                const int32_t strict_above = above + static_cast<int32_t>(win_inc - win_cnt);
                if (lane == 0U) {
                    s_chosen_b12 = (static_cast<uint32_t>(blk) << 5U) + (31U - win_lane);
                    s_bucket_cnt = win_cnt;
                    s_above_12 = static_cast<uint32_t>(strict_above);
                    s_rem_k = topk - strict_above;
                }
                break;
            }
            above += static_cast<int32_t>(blk_tot);
        }
    }
    __syncthreads();

    const uint32_t chosen_b12 = s_chosen_b12;
    const uint32_t bucket_cnt = s_bucket_cnt;
    const uint32_t above_12 = s_above_12;
    const uint32_t total_zeros = s_total_zeros;
    const bool is_zero_bin = (chosen_b12 == 0x800U);
    const uint32_t nz_in_zero_bin = is_zero_bin ? (bucket_cnt - total_zeros) : bucket_cnt;
    const uint32_t total_cands_ge = above_12 + nz_in_zero_bin;
    const bool row_aligned_16 = ((byte_addr & 15ULL) == 0ULL);

    // Helper: 32-warp prefix sum in 7 warp-shuffle instructions (1 conflict-free SMEM load/lane).
    auto scan32_warps = [&](const int32_t* s_arr, int32_t& warp_off, int32_t& blk_tot) {
        const int32_t my_w = s_arr[lane];
        int32_t ws = my_w;
        #pragma unroll
        for (uint32_t d = 1U; d < 32U; d <<= 1U) {
            const int32_t n = __shfl_up_sync(0xFFFFFFFFU, ws, d);
            if (lane >= d) ws += n;
        }
        blk_tot = __shfl_sync(0xFFFFFFFFU, ws, 31);
        const int32_t w_inc = __shfl_sync(0xFFFFFFFFU, ws, static_cast<int>(wid));
        const int32_t w_cnt = __shfl_sync(0xFFFFFFFFU, my_w, static_cast<int>(wid));
        warp_off = w_inc - w_cnt;
    };

    // Fast 2-Scan Direct-SMEM-Emit Path (>99.9% of rows with >= topk positive scores):
    //   Scan #2 compacts all <= 4,096 candidates >= (chosen_b12 << 20) (excluding 0.0f when is_zero_bin)
    //   in strictly ascending relative-index order at 4,096 elems/step (1 barrier/step), resolves the
    //   lower 20 bits in SMEM, and emits all topk indices directly from SMEM with zero 3rd L2 scan!
    if (!(is_zero_bin && s_rem_k > static_cast<int32_t>(nz_in_zero_bin)) &&
        total_cands_ge <= 4096U &&
        topk <= 4096) {
        const uint32_t floor_u32 = (chosen_b12 << 20U);
        int32_t cand_pos = 0;
        uint32_t step = 0U;
        for (int32_t base = 0; base < row_len && cand_pos < static_cast<int32_t>(total_cands_ge); base += 4096, ++step) {
            int32_t* s_w_cur = ((step & 1U) != 0U) ? s_w_eq : s_w_take;
            const int32_t r0 = base + static_cast<int32_t>(tid) * 4;
            uint32_t u0 = 0U;
            uint32_t u1 = 0U;
            uint32_t u2 = 0U;
            uint32_t u3 = 0U;
            uint32_t mm = 0U;
            int32_t my_cnt = 0;

            if (row_aligned_16 && (r0 + 3 < row_len)) {
                const float4 f4 = __ldg(reinterpret_cast<const float4*>(row_scores + r0));
                u0 = m5_dsa_score_to_ordered_u32(f4.x);
                u1 = m5_dsa_score_to_ordered_u32(f4.y);
                u2 = m5_dsa_score_to_ordered_u32(f4.z);
                u3 = m5_dsa_score_to_ordered_u32(f4.w);
                if (u0 >= floor_u32 && (!is_zero_bin || u0 != 0x80000000U)) { mm |= 1U; ++my_cnt; }
                if (u1 >= floor_u32 && (!is_zero_bin || u1 != 0x80000000U)) { mm |= 2U; ++my_cnt; }
                if (u2 >= floor_u32 && (!is_zero_bin || u2 != 0x80000000U)) { mm |= 4U; ++my_cnt; }
                if (u3 >= floor_u32 && (!is_zero_bin || u3 != 0x80000000U)) { mm |= 8U; ++my_cnt; }
            } else {
                if (r0 + 0 < row_len) {
                    u0 = m5_dsa_score_to_ordered_u32(__ldg(row_scores + r0 + 0));
                    if (u0 >= floor_u32 && (!is_zero_bin || u0 != 0x80000000U)) { mm |= 1U; ++my_cnt; }
                }
                if (r0 + 1 < row_len) {
                    u1 = m5_dsa_score_to_ordered_u32(__ldg(row_scores + r0 + 1));
                    if (u1 >= floor_u32 && (!is_zero_bin || u1 != 0x80000000U)) { mm |= 2U; ++my_cnt; }
                }
                if (r0 + 2 < row_len) {
                    u2 = m5_dsa_score_to_ordered_u32(__ldg(row_scores + r0 + 2));
                    if (u2 >= floor_u32 && (!is_zero_bin || u2 != 0x80000000U)) { mm |= 4U; ++my_cnt; }
                }
                if (r0 + 3 < row_len) {
                    u3 = m5_dsa_score_to_ordered_u32(__ldg(row_scores + r0 + 3));
                    if (u3 >= floor_u32 && (!is_zero_bin || u3 != 0x80000000U)) { mm |= 8U; ++my_cnt; }
                }
            }

            int32_t c_inc = my_cnt;
            #pragma unroll
            for (uint32_t d = 1U; d < 32U; d <<= 1U) {
                const int32_t n = __shfl_up_sync(0xFFFFFFFFU, c_inc, d);
                if (lane >= d) c_inc += n;
            }
            const int32_t lane_off = c_inc - my_cnt;
            if (lane == 31U) {
                s_w_cur[wid] = c_inc;
            }
            __syncthreads();

            int32_t warp_off = 0;
            int32_t blk_tot = 0;
            scan32_warps(s_w_cur, warp_off, blk_tot);
            if (blk_tot > 0) {
                int32_t dst = cand_pos + warp_off + lane_off;
                if ((mm & 1U) != 0U) { s_hist[dst] = u0; s_cand_rel[dst] = r0 + 0; ++dst; }
                if ((mm & 2U) != 0U) { s_hist[dst] = u1; s_cand_rel[dst] = r0 + 1; ++dst; }
                if ((mm & 4U) != 0U) { s_hist[dst] = u2; s_cand_rel[dst] = r0 + 2; ++dst; }
                if ((mm & 8U) != 0U) { s_hist[dst] = u3; s_cand_rel[dst] = r0 + 3; ++dst; }
                cand_pos += blk_tot;
            }
        }
        __syncthreads();

        if (static_cast<uint32_t>(s_rem_k) == nz_in_zero_bin) {
            for (int i = static_cast<int>(tid); i < topk; i += 1024) {
                out_row[i] = s_cand_rel[i];
            }
            return;
        }

        if (tid == 0U) {
            s_prefix = floor_u32;
            s_mask = 0xFFF00000U;
        }
        __syncthreads();

        const uint32_t shifts[3] = {12U, 4U, 0U};
        const uint32_t wmasks[3] = {0xFFU, 0xFFU, 0xFU};
        #pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            if (tid < 256U) {
                s_sub_hist[tid] = 0U;
            }
            __syncthreads();
            const uint32_t sh = shifts[pass];
            const uint32_t wm = wmasks[pass];
            const uint32_t cur_p = s_prefix;
            const uint32_t cur_m = s_mask;
            for (int32_t i = static_cast<int32_t>(tid); i < cand_pos; i += 1024) {
                const uint32_t u = s_hist[i];
                if ((u & cur_m) == cur_p) {
                    atomicAdd(&s_sub_hist[(u >> sh) & wm], 1U);
                }
            }
            __syncthreads();
            if (tid == 0U) {
                const int32_t target = s_rem_k;
                int32_t above = 0;
                uint32_t cb = 0U;
                for (int b = static_cast<int>(wm); b >= 0; --b) {
                    const int32_t cnt = static_cast<int32_t>(s_sub_hist[b]);
                    if (above + cnt >= target) {
                        cb = static_cast<uint32_t>(b);
                        break;
                    }
                    above += cnt;
                }
                s_rem_k = target - above;
                s_prefix = cur_p | (cb << sh);
                s_mask = cur_m | (wm << sh);
            }
            __syncthreads();
        }

        // Single-step 1024-thread (4 items/thread <= 4,096) direct SMEM ascending emit!
        const uint32_t thresh_sm = s_prefix;
        const int32_t rem_sm = s_rem_k;
        const int32_t i0 = static_cast<int32_t>(tid) * 4;
        uint32_t gm = 0U;
        uint32_t em = 0U;
        int32_t my_eq = 0;
        #pragma unroll
        for (uint32_t j = 0U; j < 4U; ++j) {
            const int32_t idx = i0 + static_cast<int32_t>(j);
            if (idx < cand_pos) {
                const uint32_t u = s_hist[idx];
                if (u > thresh_sm) {
                    gm |= (1U << j);
                } else if (u == thresh_sm) {
                    em |= (1U << j);
                    ++my_eq;
                }
            }
        }

        int32_t eq_inc = my_eq;
        #pragma unroll
        for (uint32_t d = 1U; d < 32U; d <<= 1U) {
            const int32_t n = __shfl_up_sync(0xFFFFFFFFU, eq_inc, d);
            if (lane >= d) eq_inc += n;
        }
        const int32_t lane_eq_off = eq_inc - my_eq;
        if (lane == 31U) {
            s_w_eq[wid] = eq_inc;
        }
        __syncthreads();

        int32_t warp_eq_off = 0;
        int32_t blk_eq_tot = 0;
        scan32_warps(s_w_eq, warp_eq_off, blk_eq_tot);
        int32_t eq_rank = warp_eq_off + lane_eq_off;
        uint32_t tm = 0U;
        int32_t my_take = 0;
        #pragma unroll
        for (uint32_t j = 0U; j < 4U; ++j) {
            const bool is_gt = ((gm >> j) & 1U) != 0U;
            const bool is_eq = ((em >> j) & 1U) != 0U;
            const bool tk = is_gt || (is_eq && (eq_rank < rem_sm));
            if (is_eq) ++eq_rank;
            if (tk) {
                tm |= (1U << j);
                ++my_take;
            }
        }

        int32_t take_inc = my_take;
        #pragma unroll
        for (uint32_t d = 1U; d < 32U; d <<= 1U) {
            const int32_t n = __shfl_up_sync(0xFFFFFFFFU, take_inc, d);
            if (lane >= d) take_inc += n;
        }
        const int32_t lane_take_off = take_inc - my_take;
        if (lane == 31U) {
            s_w_take[wid] = take_inc;
        }
        __syncthreads();

        int32_t warp_take_off = 0;
        int32_t blk_take_tot = 0;
        scan32_warps(s_w_take, warp_take_off, blk_take_tot);
        int32_t dst = warp_take_off + lane_take_off;
        #pragma unroll
        for (uint32_t j = 0U; j < 4U; ++j) {
            if (((tm >> j) & 1U) != 0U) {
                if (dst < topk) {
                    out_row[dst] = s_cand_rel[i0 + static_cast<int32_t>(j)];
                }
                ++dst;
            }
        }
        return;
    }

    // Fallback (0.0f plateau shortcut OR > 4,096 positive tie): 4,096-elem/step deterministic emit.
    if (static_cast<uint32_t>(s_rem_k) == bucket_cnt) {
        if (tid == 0U) {
            s_prefix = (chosen_b12 << 20U);
        }
        __syncthreads();
    } else if (is_zero_bin && s_rem_k > static_cast<int32_t>(nz_in_zero_bin)) {
        if (tid == 0U) {
            s_prefix = 0x80000000U;
            s_rem_k -= static_cast<int32_t>(nz_in_zero_bin);
        }
        __syncthreads();
    } else {
        if (tid == 0U) {
            s_prefix = (chosen_b12 << 20U);
            s_mask = 0xFFF00000U;
        }
        __syncthreads();
        const uint32_t shifts[3] = {12U, 4U, 0U};
        const uint32_t wmasks[3] = {0xFFU, 0xFFU, 0xFU};
        #pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            if (tid < 256U) {
                s_sub_hist[tid] = 0U;
            }
            __syncthreads();
            const uint32_t sh = shifts[pass];
            const uint32_t wm = wmasks[pass];
            const uint32_t cur_p = s_prefix;
            const uint32_t cur_m = s_mask;
            auto accum_one = [&](float vf) {
                const uint32_t u = m5_dsa_score_to_ordered_u32(vf);
                if ((u & cur_m) == cur_p && (!is_zero_bin || u != 0x80000000U)) {
                    atomicAdd(&s_sub_hist[(u >> sh) & wm], 1U);
                }
            };
            if (static_cast<int32_t>(tid) < head_end) {
                accum_one(__ldg(row_scores + tid));
            }
            for (int32_t v = static_cast<int32_t>(tid); v < vec4_cnt; v += 1024) {
                const float4 f4 = __ldg(row_v4 + v);
                accum_one(f4.x);
                accum_one(f4.y);
                accum_one(f4.z);
                accum_one(f4.w);
            }
            for (int32_t r = tail_start + static_cast<int32_t>(tid); r < row_len; r += 1024) {
                accum_one(__ldg(row_scores + r));
            }
            __syncthreads();
            if (tid == 0U) {
                const int32_t target = s_rem_k;
                int32_t above = 0;
                uint32_t cb = 0U;
                for (int b = static_cast<int>(wm); b >= 0; --b) {
                    const int32_t cnt = static_cast<int32_t>(s_sub_hist[b]);
                    if (above + cnt >= target) {
                        cb = static_cast<uint32_t>(b);
                        break;
                    }
                    above += cnt;
                }
                s_rem_k = target - above;
                s_prefix = cur_p | (cb << sh);
                s_mask = cur_m | (wm << sh);
            }
            __syncthreads();
        }
    }

    const uint32_t thresh_u32 = s_prefix;
    int32_t cur_out_pos = 0;
    int32_t cur_rem_k = s_rem_k;

    for (int32_t base = 0; base < row_len && cur_out_pos < topk; base += 4096) {
        const int32_t r0 = base + static_cast<int32_t>(tid) * 4;
        uint32_t gm = 0U;
        uint32_t em = 0U;
        int32_t my_eq = 0;

        if (row_aligned_16 && (r0 + 3 < row_len)) {
            const float4 f4 = __ldg(reinterpret_cast<const float4*>(row_scores + r0));
            const uint32_t u0 = m5_dsa_score_to_ordered_u32(f4.x);
            const uint32_t u1 = m5_dsa_score_to_ordered_u32(f4.y);
            const uint32_t u2 = m5_dsa_score_to_ordered_u32(f4.z);
            const uint32_t u3 = m5_dsa_score_to_ordered_u32(f4.w);
            if (u0 > thresh_u32) gm |= 1U; else if (u0 == thresh_u32) { em |= 1U; ++my_eq; }
            if (u1 > thresh_u32) gm |= 2U; else if (u1 == thresh_u32) { em |= 2U; ++my_eq; }
            if (u2 > thresh_u32) gm |= 4U; else if (u2 == thresh_u32) { em |= 4U; ++my_eq; }
            if (u3 > thresh_u32) gm |= 8U; else if (u3 == thresh_u32) { em |= 8U; ++my_eq; }
        } else {
            #pragma unroll
            for (uint32_t j = 0U; j < 4U; ++j) {
                const int32_t rel = r0 + static_cast<int32_t>(j);
                if (rel < row_len) {
                    const uint32_t u = m5_dsa_score_to_ordered_u32(__ldg(row_scores + rel));
                    if (u > thresh_u32) {
                        gm |= (1U << j);
                    } else if (u == thresh_u32) {
                        em |= (1U << j);
                        ++my_eq;
                    }
                }
            }
        }

        int32_t eq_inc = my_eq;
        #pragma unroll
        for (uint32_t d = 1U; d < 32U; d <<= 1U) {
            const int32_t n = __shfl_up_sync(0xFFFFFFFFU, eq_inc, d);
            if (lane >= d) eq_inc += n;
        }
        const int32_t lane_eq_off = eq_inc - my_eq;
        if (lane == 31U) {
            s_w_eq[wid] = eq_inc;
        }
        __syncthreads();

        int32_t warp_eq_off = 0;
        int32_t blk_eq_tot = 0;
        scan32_warps(s_w_eq, warp_eq_off, blk_eq_tot);

        int32_t eq_rank = warp_eq_off + lane_eq_off;
        uint32_t tm = 0U;
        int32_t my_take = 0;
        #pragma unroll
        for (uint32_t j = 0U; j < 4U; ++j) {
            const bool is_gt = ((gm >> j) & 1U) != 0U;
            const bool is_eq = ((em >> j) & 1U) != 0U;
            const bool tk = is_gt || (is_eq && (eq_rank < cur_rem_k));
            if (is_eq) ++eq_rank;
            if (tk) {
                tm |= (1U << j);
                ++my_take;
            }
        }

        int32_t take_inc = my_take;
        #pragma unroll
        for (uint32_t d = 1U; d < 32U; d <<= 1U) {
            const int32_t n = __shfl_up_sync(0xFFFFFFFFU, take_inc, d);
            if (lane >= d) take_inc += n;
        }
        const int32_t lane_take_off = take_inc - my_take;
        if (lane == 31U) {
            s_w_take[wid] = take_inc;
        }
        __syncthreads();

        int32_t warp_take_off = 0;
        int32_t blk_take_tot = 0;
        scan32_warps(s_w_take, warp_take_off, blk_take_tot);

        int32_t dst = cur_out_pos + warp_take_off + lane_take_off;
        #pragma unroll
        for (uint32_t j = 0U; j < 4U; ++j) {
            if (((tm >> j) & 1U) != 0U) {
                if (dst < topk) {
                    out_row[dst] = r0 + static_cast<int32_t>(j);
                }
                ++dst;
            }
        }

        cur_out_pos += blk_take_tot;
        const int32_t used_ties = (blk_eq_tot < cur_rem_k) ? blk_eq_tot : cur_rem_k;
        cur_rem_k -= used_ties;
    }
}

void dsa_indexer_topk_prefill_op(
    const torch::Tensor& scores,
    const torch::Tensor& cu_seqlen_ks,
    const torch::Tensor& cu_seqlen_ke,
    torch::Tensor out_indices,
    int64_t topk_tokens
) {
    TORCH_CHECK(
        scores.is_cuda() && cu_seqlen_ks.is_cuda() && cu_seqlen_ke.is_cuda() && out_indices.is_cuda(),
        "dsa_indexer_topk_prefill tensors must be on CUDA"
    );
    TORCH_CHECK(
        scores.scalar_type() == torch::kFloat32 && scores.dim() == 2 && scores.stride(1) == 1,
        "scores must be 2D row-contiguous float32 [M, N_kv]"
    );
    const int64_t num_rows = scores.size(0);
    const int64_t n_kv = scores.size(1);
    TORCH_CHECK(
        cu_seqlen_ks.is_contiguous() && cu_seqlen_ks.scalar_type() == torch::kInt32 &&
            cu_seqlen_ks.dim() == 1 && cu_seqlen_ks.size(0) == num_rows &&
            cu_seqlen_ke.is_contiguous() && cu_seqlen_ke.scalar_type() == torch::kInt32 &&
            cu_seqlen_ke.dim() == 1 && cu_seqlen_ke.size(0) == num_rows,
        "cu_seqlen_ks and cu_seqlen_ke must be contiguous int32[M]"
    );
    TORCH_CHECK(
        out_indices.scalar_type() == torch::kInt32 && out_indices.dim() == 2 &&
            out_indices.size(0) == num_rows && out_indices.size(1) >= topk_tokens &&
            out_indices.stride(1) == 1 && topk_tokens > 0,
        "out_indices must be 2D row-contiguous int32 [M, >=topk_tokens]"
    );
    if (num_rows == 0) {
        return;
    }

    const int dev = scores.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    sm121_dsa_indexer_topk_prefill_kernel<<<static_cast<uint32_t>(num_rows), 1024, 0, st>>>(
        scores.data_ptr<float>(),
        cu_seqlen_ks.data_ptr<int32_t>(),
        cu_seqlen_ke.data_ptr<int32_t>(),
        out_indices.data_ptr<int32_t>(),
        static_cast<int>(num_rows),
        static_cast<int>(n_kv),
        scores.stride(0),
        out_indices.stride(0),
        static_cast<int>(topk_tokens)
    );
}

// ============================================================================
// Part 10: SM121 Native BF16 Small-M (M <= 8) Streaming GEMV & Fused Dual/Norm
//   - Eliminates generic cuBLAS skinny-M dispatch & split-K workspace overhead
//     on the unquantized BF16 trunk (wqkv_gate, w_decay_beta, o_proj, gate,
//     routed_expert_down_proj, routed_expert_up_proj)
//   - Supports strided x (stride(1) == 1) directly from packed [M, 4096] RoCE
//     AllReduce slices with zero .contiguous() copy
//   - Optional inline full-row RMSNorm (kNormMode == 1) and grouped SiLU-gated
//     RMSNorm (kNormMode == 2, group_size in {64, 128})
//   - Fused single-launch bf16_dual_gemv for (gate [FP32], down_proj [BF16])
//   - Named scalar / scoped float4 registers only (STACK = 0, LOCAL = 0)
// ============================================================================

constexpr int kBf16SmallMMax = 16;
constexpr int kBf16SmallKMax = 8192;
constexpr size_t kSm121Bf16OptInDynSmemMax = 101376ULL;  // 99 KiB max dynamic SMEM per CTA on SM121

M5_DEVICE float4 m5_bf16x4_u64_to_f4(uint32_t lo, uint32_t hi) noexcept {
    return make_float4(
        bf16_u16_to_f32(static_cast<uint16_t>(lo & 0xFFFFU)),
        bf16_u16_to_f32(static_cast<uint16_t>(lo >> 16)),
        bf16_u16_to_f32(static_cast<uint16_t>(hi & 0xFFFFU)),
        bf16_u16_to_f32(static_cast<uint16_t>(hi >> 16))
    );
}

M5_DEVICE uint32_t m5_pack_f2_to_bf16x2_u32(float a, float b) noexcept {
    const uint32_t lo = static_cast<uint32_t>(f32_to_bf16_u16(a));
    const uint32_t hi = static_cast<uint32_t>(f32_to_bf16_u16(b));
    return lo | (hi << 16);
}

M5_DEVICE uint4 m5_load_bf16x8_safe(const uint16_t* ptr) noexcept {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15ULL) == 0ULL) {
        return *reinterpret_cast<const uint4*>(ptr);
    }
    const uint32_t w0 = static_cast<uint32_t>(ptr[0]) | (static_cast<uint32_t>(ptr[1]) << 16);
    const uint32_t w1 = static_cast<uint32_t>(ptr[2]) | (static_cast<uint32_t>(ptr[3]) << 16);
    const uint32_t w2 = static_cast<uint32_t>(ptr[4]) | (static_cast<uint32_t>(ptr[5]) << 16);
    const uint32_t w3 = static_cast<uint32_t>(ptr[6]) | (static_cast<uint32_t>(ptr[7]) << 16);
    return make_uint4(w0, w1, w2, w3);
}

M5_DEVICE float m5_silu_f32(float x) noexcept {
    return __fdiv_rn(x, 1.0f + expf(-x));
}

template <int TILE_M, int kNormMode>
__global__ void __launch_bounds__(256, (TILE_M <= 4 ? 3 : (TILE_M <= 8 ? 2 : 1))) sm121_bf16_small_m_gemv_kernel(
    const uint16_t* __restrict__ x_bf16,
    int64_t stride_x_m,
    const uint16_t* __restrict__ gate_bf16,
    int64_t stride_gate_m,
    const uint16_t* __restrict__ norm_w_bf16,
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ bias_bf16,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int64_t stride_out_m,
    int M,
    int N,
    int K,
    int row_offset,
    float eps,
    int group_size,
    bool norm_before_gate
) {
    extern __shared__ uint4 smem_bf16_u4[];
    const uint32_t n_u4 = static_cast<uint32_t>(K >> 3);
    uint4* s_x_u4 = smem_bf16_u4;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;
    const int row_n = static_cast<int>(blockIdx.x * 8U + wid);
    const int valid_m = (M < TILE_M) ? M : TILE_M;

    if constexpr (kNormMode == 0) {
        const uint32_t total_u4 = static_cast<uint32_t>(valid_m) * n_u4;
        for (uint32_t idx = tid; idx < total_u4; idx += 256U) {
            const uint32_t m = idx / n_u4;
            const uint32_t col_u4 = idx - m * n_u4;
            const uint16_t* x_ptr =
                x_bf16 + static_cast<int64_t>(row_offset + static_cast<int>(m)) * stride_x_m + (col_u4 << 3);
            s_x_u4[idx] = m5_load_bf16x8_safe(x_ptr);
        }
    } else if constexpr (kNormMode == 1) {
        float* s_red = reinterpret_cast<float*>(s_x_u4 + static_cast<size_t>(TILE_M) * n_u4);
        const float inv_k = 1.0f / static_cast<float>(K);
        for (int m = 0; m < valid_m; ++m) {
            const uint16_t* x_row =
                x_bf16 + static_cast<int64_t>(row_offset + m) * stride_x_m;
            float sq = 0.0f;
            for (uint32_t c = tid; c < n_u4; c += 256U) {
                const uint4 xv = m5_load_bf16x8_safe(x_row + (c << 3));
                const float4 f0 = m5_bf16x4_u64_to_f4(xv.x, xv.y);
                const float4 f1 = m5_bf16x4_u64_to_f4(xv.z, xv.w);
                sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f0.z, f0.z, fmaf(f0.w, f0.w, sq))));
                sq = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, fmaf(f1.z, f1.z, fmaf(f1.w, f1.w, sq))));
            }
            sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 16);
            sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 8);
            sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 4);
            sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 2);
            sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 1);
            if (lane == 0U) {
                s_red[wid] = sq;
            }
            __syncthreads();
            if (wid == 0U) {
                float v = (lane < 8U) ? s_red[lane] : 0.0f;
                v += __shfl_xor_sync(0xFFFFFFFFU, v, 4);
                v += __shfl_xor_sync(0xFFFFFFFFU, v, 2);
                v += __shfl_xor_sync(0xFFFFFFFFU, v, 1);
                if (lane == 0U) {
                    s_red[0] = rsqrtf(v * inv_k + eps);
                }
            }
            __syncthreads();
            const float rstd = s_red[0];
            uint4* dst_row = s_x_u4 + static_cast<uint32_t>(m) * n_u4;
            for (uint32_t c = tid; c < n_u4; c += 256U) {
                const uint4 xv = m5_load_bf16x8_safe(x_row + (c << 3));
                const uint4 nw = m5_load_bf16x8_safe(norm_w_bf16 + (c << 3));
                const float4 xf0 = m5_bf16x4_u64_to_f4(xv.x, xv.y);
                const float4 xf1 = m5_bf16x4_u64_to_f4(xv.z, xv.w);
                const float4 wf0 = m5_bf16x4_u64_to_f4(nw.x, nw.y);
                const float4 wf1 = m5_bf16x4_u64_to_f4(nw.z, nw.w);
                dst_row[c] = make_uint4(
                    m5_pack_f2_to_bf16x2_u32(xf0.x * rstd * wf0.x, xf0.y * rstd * wf0.y),
                    m5_pack_f2_to_bf16x2_u32(xf0.z * rstd * wf0.z, xf0.w * rstd * wf0.w),
                    m5_pack_f2_to_bf16x2_u32(xf1.x * rstd * wf1.x, xf1.y * rstd * wf1.y),
                    m5_pack_f2_to_bf16x2_u32(xf1.z * rstd * wf1.z, xf1.w * rstd * wf1.w)
                );
            }
            __syncthreads();
        }
    } else {
        // kNormMode == 2: Grouped SiLU-gated RMSNorm (group_size == 64 -> 8 lanes, or 128 -> 16 lanes)
        const uint32_t total_u4 = static_cast<uint32_t>(valid_m) * n_u4;
        const float inv_gs = 1.0f / static_cast<float>(group_size);
        const bool gs128 = (group_size == 128);
        for (uint32_t base = 0U; base < total_u4; base += 256U) {
            const uint32_t idx = base + tid;
            const bool active = (idx < total_u4);
            float4 xf0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 xf1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 gf0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 gf1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t col_u4 = 0U;
            if (active) {
                const uint32_t m = idx / n_u4;
                col_u4 = idx - m * n_u4;
                const int64_t r_idx = static_cast<int64_t>(row_offset + static_cast<int>(m));
                const uint4 xv = m5_load_bf16x8_safe(x_bf16 + r_idx * stride_x_m + (col_u4 << 3));
                const uint4 gv = m5_load_bf16x8_safe(gate_bf16 + r_idx * stride_gate_m + (col_u4 << 3));
                xf0 = m5_bf16x4_u64_to_f4(xv.x, xv.y);
                xf1 = m5_bf16x4_u64_to_f4(xv.z, xv.w);
                gf0 = make_float4(
                    m5_silu_f32(bf16_u16_to_f32(static_cast<uint16_t>(gv.x & 0xFFFFU))),
                    m5_silu_f32(bf16_u16_to_f32(static_cast<uint16_t>(gv.x >> 16))),
                    m5_silu_f32(bf16_u16_to_f32(static_cast<uint16_t>(gv.y & 0xFFFFU))),
                    m5_silu_f32(bf16_u16_to_f32(static_cast<uint16_t>(gv.y >> 16)))
                );
                gf1 = make_float4(
                    m5_silu_f32(bf16_u16_to_f32(static_cast<uint16_t>(gv.z & 0xFFFFU))),
                    m5_silu_f32(bf16_u16_to_f32(static_cast<uint16_t>(gv.z >> 16))),
                    m5_silu_f32(bf16_u16_to_f32(static_cast<uint16_t>(gv.w & 0xFFFFU))),
                    m5_silu_f32(bf16_u16_to_f32(static_cast<uint16_t>(gv.w >> 16)))
                );
                if (!norm_before_gate) {
                    xf0 = make_float4(xf0.x * gf0.x, xf0.y * gf0.y, xf0.z * gf0.z, xf0.w * gf0.w);
                    xf1 = make_float4(xf1.x * gf1.x, xf1.y * gf1.y, xf1.z * gf1.z, xf1.w * gf1.w);
                }
            }
            float sq = fmaf(xf0.x, xf0.x, fmaf(xf0.y, xf0.y, fmaf(xf0.z, xf0.z, xf0.w * xf0.w)));
            sq = fmaf(xf1.x, xf1.x, fmaf(xf1.y, xf1.y, fmaf(xf1.z, xf1.z, fmaf(xf1.w, xf1.w, sq))));
            if (gs128) {
                sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 8);
            }
            sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 4);
            sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 2);
            sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 1);
            const float rstd = rsqrtf(sq * inv_gs + eps);
            if (active) {
                const uint4 nw = m5_load_bf16x8_safe(norm_w_bf16 + (col_u4 << 3));
                float4 wf0 = m5_bf16x4_u64_to_f4(nw.x, nw.y);
                float4 wf1 = m5_bf16x4_u64_to_f4(nw.z, nw.w);
                if (norm_before_gate) {
                    wf0 = make_float4(wf0.x * gf0.x, wf0.y * gf0.y, wf0.z * gf0.z, wf0.w * gf0.w);
                    wf1 = make_float4(wf1.x * gf1.x, wf1.y * gf1.y, wf1.z * gf1.z, wf1.w * gf1.w);
                }
                s_x_u4[idx] = make_uint4(
                    m5_pack_f2_to_bf16x2_u32(xf0.x * rstd * wf0.x, xf0.y * rstd * wf0.y),
                    m5_pack_f2_to_bf16x2_u32(xf0.z * rstd * wf0.z, xf0.w * rstd * wf0.w),
                    m5_pack_f2_to_bf16x2_u32(xf1.x * rstd * wf1.x, xf1.y * rstd * wf1.y),
                    m5_pack_f2_to_bf16x2_u32(xf1.z * rstd * wf1.z, xf1.w * rstd * wf1.w)
                );
            }
        }
    }
    __syncthreads();

    if (row_n >= N) return;

    const auto* w_row_u4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row_n) * K);

    float acc[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        acc[m] = 0.0f;
    }

    for (uint32_t u4_idx = lane; u4_idx < n_u4; u4_idx += 32U) {
        const uint4 wv = moe_ld_u4_cs(w_row_u4 + u4_idx);
        const float4 wf0 = m5_bf16x4_u64_to_f4(wv.x, wv.y);
        const float4 wf1 = m5_bf16x4_u64_to_f4(wv.z, wv.w);

        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < valid_m) {
                const uint4 xv = s_x_u4[static_cast<uint32_t>(m) * n_u4 + u4_idx];
                {
                    const float4 xf0 = m5_bf16x4_u64_to_f4(xv.x, xv.y);
                    acc[m] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf0.z, xf0.z, fmaf(wf0.w, xf0.w, acc[m]))));
                }
                {
                    const float4 xf1 = m5_bf16x4_u64_to_f4(xv.z, xv.w);
                    acc[m] = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, fmaf(wf1.z, xf1.z, fmaf(wf1.w, xf1.w, acc[m]))));
                }
            }
        }
    }

    const float bias_val = (bias_bf16 != nullptr) ? bf16_u16_to_f32(bias_bf16[row_n]) : 0.0f;
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        if (m < valid_m) {
            float sum = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum += __shfl_down_sync(0xFFFFFFFFU, sum, off);
            }
            if (lane == 0U) {
                const size_t out_idx =
                    static_cast<size_t>(row_offset + m) * static_cast<size_t>(stride_out_m) + static_cast<size_t>(row_n);
                const float final_val = sum + bias_val;
                if (out_fp32 != nullptr) {
                    out_fp32[out_idx] = final_val;
                } else {
                    out_bf16[out_idx] = f32_to_bf16_u16(final_val);
                }
            }
        }
    }
}

template <int TILE_M>
__global__ void __launch_bounds__(256, (TILE_M <= 4 ? 3 : (TILE_M <= 8 ? 2 : 1))) sm121_bf16_dual_gemv_kernel(
    const uint16_t* __restrict__ x_bf16,
    int64_t stride_x_m,
    const uint16_t* __restrict__ w0_bf16,
    const uint16_t* __restrict__ w1_bf16,
    uint16_t* __restrict__ out0_bf16,
    float* __restrict__ out0_fp32,
    uint16_t* __restrict__ out1_bf16,
    int M,
    int N0,
    int N1,
    int K,
    int row_offset,
    uint32_t grid0
) {
    extern __shared__ uint4 smem_dual_u4[];
    const uint32_t n_u4 = static_cast<uint32_t>(K >> 3);
    uint4* s_x_u4 = smem_dual_u4;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;
    const int valid_m = (M < TILE_M) ? M : TILE_M;

    const uint32_t total_u4 = static_cast<uint32_t>(valid_m) * n_u4;
    for (uint32_t idx = tid; idx < total_u4; idx += 256U) {
        const uint32_t m = idx / n_u4;
        const uint32_t col_u4 = idx - m * n_u4;
        const uint16_t* x_ptr =
            x_bf16 + static_cast<int64_t>(row_offset + static_cast<int>(m)) * stride_x_m + (col_u4 << 3);
        s_x_u4[idx] = m5_load_bf16x8_safe(x_ptr);
    }
    __syncthreads();

    const bool is_mat0 = (blockIdx.x < grid0);
    const int row_n = is_mat0
        ? static_cast<int>(blockIdx.x * 8U + wid)
        : static_cast<int>((blockIdx.x - grid0) * 8U + wid);
    const int cur_N = is_mat0 ? N0 : N1;
    if (row_n >= cur_N) return;

    const uint16_t* w_base = is_mat0 ? w0_bf16 : w1_bf16;
    const auto* w_row_u4 = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row_n) * K);

    float acc[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        acc[m] = 0.0f;
    }

    for (uint32_t u4_idx = lane; u4_idx < n_u4; u4_idx += 32U) {
        const uint4 wv = moe_ld_u4_cs(w_row_u4 + u4_idx);
        const float4 wf0 = m5_bf16x4_u64_to_f4(wv.x, wv.y);
        const float4 wf1 = m5_bf16x4_u64_to_f4(wv.z, wv.w);

        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < valid_m) {
                const uint4 xv = s_x_u4[static_cast<uint32_t>(m) * n_u4 + u4_idx];
                {
                    const float4 xf0 = m5_bf16x4_u64_to_f4(xv.x, xv.y);
                    acc[m] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf0.z, xf0.z, fmaf(wf0.w, xf0.w, acc[m]))));
                }
                {
                    const float4 xf1 = m5_bf16x4_u64_to_f4(xv.z, xv.w);
                    acc[m] = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, fmaf(wf1.z, xf1.z, fmaf(wf1.w, xf1.w, acc[m]))));
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        if (m < valid_m) {
            float sum = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum += __shfl_down_sync(0xFFFFFFFFU, sum, off);
            }
            if (lane == 0U) {
                const size_t out_idx =
                    static_cast<size_t>(row_offset + m) * static_cast<size_t>(cur_N) + static_cast<size_t>(row_n);
                if (is_mat0) {
                    if (out0_fp32 != nullptr) {
                        out0_fp32[out_idx] = sum;
                    } else {
                        out0_bf16[out_idx] = f32_to_bf16_u16(sum);
                    }
                } else {
                    out1_bf16[out_idx] = f32_to_bf16_u16(sum);
                }
            }
        }
    }
}

size_t ensure_bf16_gemv_99k_smem(int dev, cudaStream_t st) {
    static int optin_env = -1;
    if (optin_env < 0) {
        const char* raw = std::getenv("SPARK_M5_BF16_OPTIN_99K_SMEM");
        optin_env = (raw == nullptr || std::string(raw) != "0") ? 1 : 0;
    }
    if (optin_env == 0 || dev < 0 || dev >= 16) {
        return kSm121DefaultDynSmemMax;
    }
    static bool initialized[16] = {};
    if (!initialized[dev]) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap == cudaStreamCaptureStatusNone) {
            constexpr int kMaxBytes = static_cast<int>(kSm121Bf16OptInDynSmemMax);
            (void)cudaFuncSetAttribute(sm121_bf16_small_m_gemv_kernel<8, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxBytes);
            (void)cudaFuncSetAttribute(sm121_bf16_small_m_gemv_kernel<8, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxBytes);
            (void)cudaFuncSetAttribute(sm121_bf16_small_m_gemv_kernel<8, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxBytes);
            (void)cudaFuncSetAttribute(sm121_bf16_small_m_gemv_kernel<12, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxBytes);
            (void)cudaFuncSetAttribute(sm121_bf16_small_m_gemv_kernel<12, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxBytes);
            (void)cudaFuncSetAttribute(sm121_bf16_small_m_gemv_kernel<12, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxBytes);
            (void)cudaFuncSetAttribute(sm121_bf16_small_m_gemv_kernel<16, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxBytes);
            (void)cudaFuncSetAttribute(sm121_bf16_small_m_gemv_kernel<16, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxBytes);
            (void)cudaFuncSetAttribute(sm121_bf16_small_m_gemv_kernel<16, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxBytes);
            (void)cudaFuncSetAttribute(sm121_bf16_dual_gemv_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxBytes);
            (void)cudaFuncSetAttribute(sm121_bf16_dual_gemv_kernel<12>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxBytes);
            (void)cudaFuncSetAttribute(sm121_bf16_dual_gemv_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxBytes);
            (void)cudaGetLastError();
            initialized[dev] = true;
        }
    }
    return initialized[dev] ? kSm121Bf16OptInDynSmemMax : kSm121DefaultDynSmemMax;
}

void bf16_small_m_gemv_op(
    torch::Tensor x_bf16,
    torch::Tensor weight,
    std::optional<torch::Tensor> bias,
    std::optional<torch::Tensor> norm_weight,
    std::optional<torch::Tensor> gate,
    double eps,
    int64_t group_size,
    int64_t norm_mode,
    torch::Tensor output
) {
    TORCH_CHECK(x_bf16.is_cuda() && weight.is_cuda() && output.is_cuda(), "bf16_small_m_gemv tensors must be on CUDA");
    TORCH_CHECK(x_bf16.dim() == 2 && x_bf16.scalar_type() == torch::kBFloat16 && x_bf16.stride(1) == 1,
                "x_bf16 must be [M, K] CUDA bfloat16 with stride(1) == 1");
    TORCH_CHECK(weight.dim() == 2 && weight.is_contiguous() && weight.scalar_type() == torch::kBFloat16,
                "weight must be contiguous [N, K] CUDA bfloat16");
    TORCH_CHECK(output.dim() == 2 && output.stride(1) == 1 && output.stride(0) >= output.size(1) &&
                (output.scalar_type() == torch::kBFloat16 || output.scalar_type() == torch::kFloat32),
                "output must be 2D [M, N] CUDA bfloat16 or float32 with stride(1) == 1");

    const int64_t M = x_bf16.size(0);
    const int64_t K = x_bf16.size(1);
    const int64_t N = weight.size(0);
    if (M == 0 || N == 0) return;

    TORCH_CHECK(weight.size(1) == K && output.size(0) == M && output.size(1) == N, "bf16_small_m_gemv shape mismatch");
    TORCH_CHECK(M >= 1 && M <= kBf16SmallMMax, "bf16_small_m_gemv supports M in 1..16, got ", M);
    TORCH_CHECK(K >= 128 && K <= kBf16SmallKMax && (K % 128) == 0,
                "bf16_small_m_gemv requires 128 <= K <= 8192 and K % 128 == 0, got ", K);

    const uint16_t* b_ptr = nullptr;
    if (bias.has_value()) {
        TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                    bias->scalar_type() == torch::kBFloat16 && bias->numel() == N,
                    "bias must be contiguous CUDA bfloat16[N]");
        b_ptr = reinterpret_cast<const uint16_t*>(bias->data_ptr());
    }

    const uint16_t* nw_ptr = nullptr;
    const uint16_t* g_ptr = nullptr;
    int64_t stride_g_m = 0;
    bool norm_before_gate = false;
    if (norm_mode != 0) {
        TORCH_CHECK(norm_weight.has_value() && norm_weight->is_cuda() && norm_weight->is_contiguous() &&
                    norm_weight->scalar_type() == torch::kBFloat16 && norm_weight->numel() == K,
                    "norm_weight must be contiguous CUDA bfloat16[K]");
        nw_ptr = reinterpret_cast<const uint16_t*>(norm_weight->data_ptr());
        if (norm_mode == 2 || norm_mode == 3) {
            TORCH_CHECK(gate.has_value() && gate->is_cuda() && gate->dim() == 2 &&
                        gate->scalar_type() == torch::kBFloat16 && gate->size(0) == M &&
                        gate->size(1) == K && gate->stride(1) == 1,
                        "gate must be [M, K] CUDA bfloat16 with stride(1) == 1");
            TORCH_CHECK(group_size == 64 || group_size == 128, "grouped gated RMSNorm supports group_size in {64, 128}");
            g_ptr = reinterpret_cast<const uint16_t*>(gate->data_ptr());
            stride_g_m = gate->stride(0);
            norm_before_gate = (norm_mode == 2);
        } else {
            TORCH_CHECK(norm_mode == 1, "norm_mode must be 0, 1, 2, or 3");
        }
    }

    const bool out_is_f32 = (output.scalar_type() == torch::kFloat32);
    uint16_t* out_bf16_ptr = out_is_f32 ? nullptr : reinterpret_cast<uint16_t*>(output.data_ptr());
    float* out_fp32_ptr = out_is_f32 ? output.data_ptr<float>() : nullptr;

    const int dev = weight.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    const uint32_t grid_n = static_cast<uint32_t>((N + 7) / 8);
    const size_t row_smem = static_cast<size_t>(K) * sizeof(uint16_t);
    const size_t extra_smem = (norm_mode == 1) ? 64ULL : 0ULL;
    const size_t max_dyn_smem = (M > 4 && static_cast<size_t>(M) * row_smem + extra_smem > kSm121DefaultDynSmemMax)
        ? ensure_bf16_gemv_99k_smem(dev, st)
        : kSm121DefaultDynSmemMax;

    auto launch_slice = [&](auto tm_tag, auto nm_tag, int64_t m_off, int64_t m_cnt) {
        constexpr int kTM = decltype(tm_tag)::value;
        constexpr int kNM = decltype(nm_tag)::value;
        const size_t smem_bytes = static_cast<size_t>(kTM) * row_smem + extra_smem;
        sm121_bf16_small_m_gemv_kernel<kTM, kNM><<<grid_n, 256, smem_bytes, st>>>(
            reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()),
            x_bf16.stride(0),
            g_ptr,
            stride_g_m,
            nw_ptr,
            reinterpret_cast<const uint16_t*>(weight.data_ptr()),
            b_ptr,
            out_bf16_ptr,
            out_fp32_ptr,
            output.stride(0),
            static_cast<int>(m_cnt),
            static_cast<int>(N),
            static_cast<int>(K),
            static_cast<int>(m_off),
            static_cast<float>(eps),
            static_cast<int>(group_size),
            norm_before_gate
        );
    };

    auto dispatch_m = [&](auto nm_tag, bool allow_tm6) {
        if (M == 1) {
            launch_slice(std::integral_constant<int, 1>{}, nm_tag, 0, 1);
        } else if (M == 2 && 2ULL * row_smem + extra_smem <= kSm121DefaultDynSmemMax) {
            launch_slice(std::integral_constant<int, 2>{}, nm_tag, 0, 2);
        } else if (M <= 4 && 4ULL * row_smem + extra_smem <= kSm121DefaultDynSmemMax) {
            launch_slice(std::integral_constant<int, 4>{}, nm_tag, 0, M);
        } else if (allow_tm6 && M <= 6 && 6ULL * row_smem + extra_smem <= kSm121DefaultDynSmemMax) {
            launch_slice(std::integral_constant<int, 6>{}, nm_tag, 0, M);
        } else if (M <= 8 && 8ULL * row_smem + extra_smem <= max_dyn_smem) {
            launch_slice(std::integral_constant<int, 8>{}, nm_tag, 0, M);
        } else if (M <= 12 && 12ULL * row_smem + extra_smem <= max_dyn_smem) {
            launch_slice(std::integral_constant<int, 12>{}, nm_tag, 0, M);
        } else if (M <= 16 && 16ULL * row_smem + extra_smem <= max_dyn_smem) {
            launch_slice(std::integral_constant<int, 16>{}, nm_tag, 0, M);
        } else if (8ULL * row_smem + extra_smem <= max_dyn_smem) {
            for (int64_t off = 0; off < M; off += 8) {
                launch_slice(std::integral_constant<int, 8>{}, nm_tag, off, std::min<int64_t>(8, M - off));
            }
        } else if (4ULL * row_smem + extra_smem <= kSm121DefaultDynSmemMax) {
            for (int64_t off = 0; off < M; off += 4) {
                launch_slice(std::integral_constant<int, 4>{}, nm_tag, off, std::min<int64_t>(4, M - off));
            }
        } else if (2ULL * row_smem + extra_smem <= kSm121DefaultDynSmemMax) {
            for (int64_t off = 0; off < M; off += 2) {
                launch_slice(std::integral_constant<int, 2>{}, nm_tag, off, std::min<int64_t>(2, M - off));
            }
        } else {
            for (int64_t off = 0; off < M; ++off) {
                launch_slice(std::integral_constant<int, 1>{}, nm_tag, off, 1);
            }
        }
    };

    if (norm_mode == 0) {
        dispatch_m(std::integral_constant<int, 0>{}, true);
    } else if (norm_mode == 1) {
        dispatch_m(std::integral_constant<int, 1>{}, false);
    } else {
        dispatch_m(std::integral_constant<int, 2>{}, false);
    }
}

void bf16_dual_gemv_op(
    torch::Tensor x_bf16,
    torch::Tensor w0,
    torch::Tensor w1,
    torch::Tensor out0,
    torch::Tensor out1
) {
    TORCH_CHECK(x_bf16.is_cuda() && w0.is_cuda() && w1.is_cuda() && out0.is_cuda() && out1.is_cuda(),
                "bf16_dual_gemv tensors must be on CUDA");
    TORCH_CHECK(x_bf16.dim() == 2 && x_bf16.scalar_type() == torch::kBFloat16 && x_bf16.stride(1) == 1,
                "x_bf16 must be [M, K] CUDA bfloat16 with stride(1) == 1");
    TORCH_CHECK(w0.dim() == 2 && w0.is_contiguous() && w0.scalar_type() == torch::kBFloat16 &&
                w1.dim() == 2 && w1.is_contiguous() && w1.scalar_type() == torch::kBFloat16,
                "w0 and w1 must be contiguous 2D CUDA bfloat16");
    TORCH_CHECK(out0.dim() == 2 && out0.is_contiguous() &&
                (out0.scalar_type() == torch::kBFloat16 || out0.scalar_type() == torch::kFloat32),
                "out0 must be contiguous 2D CUDA bfloat16 or float32");
    TORCH_CHECK(out1.dim() == 2 && out1.is_contiguous() && out1.scalar_type() == torch::kBFloat16,
                "out1 must be contiguous 2D CUDA bfloat16");

    const int64_t M = x_bf16.size(0);
    const int64_t K = x_bf16.size(1);
    const int64_t N0 = w0.size(0);
    const int64_t N1 = w1.size(0);
    if (M == 0 || (N0 == 0 && N1 == 0)) return;

    TORCH_CHECK(w0.size(1) == K && w1.size(1) == K &&
                out0.size(0) == M && out0.size(1) == N0 &&
                out1.size(0) == M && out1.size(1) == N1,
                "bf16_dual_gemv shape mismatch");
    TORCH_CHECK(M >= 1 && M <= kBf16SmallMMax, "bf16_dual_gemv supports M in 1..16, got ", M);
    TORCH_CHECK(K >= 128 && K <= kBf16SmallKMax && (K % 128) == 0,
                "bf16_dual_gemv requires 128 <= K <= 8192 and K % 128 == 0, got ", K);

    const bool out0_is_f32 = (out0.scalar_type() == torch::kFloat32);
    uint16_t* out0_bf16_ptr = out0_is_f32 ? nullptr : reinterpret_cast<uint16_t*>(out0.data_ptr());
    float* out0_fp32_ptr = out0_is_f32 ? out0.data_ptr<float>() : nullptr;

    const int dev = w0.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    const uint32_t grid0 = static_cast<uint32_t>((N0 + 7) / 8);
    const uint32_t grid1 = static_cast<uint32_t>((N1 + 7) / 8);
    const uint32_t grid_total = grid0 + grid1;
    const size_t row_smem = static_cast<size_t>(K) * sizeof(uint16_t);
    const size_t max_dyn_smem = (M > 4 && static_cast<size_t>(M) * row_smem > kSm121DefaultDynSmemMax)
        ? ensure_bf16_gemv_99k_smem(dev, st)
        : kSm121DefaultDynSmemMax;

    auto launch_slice = [&](auto tm_tag, int64_t m_off, int64_t m_cnt) {
        constexpr int kTM = decltype(tm_tag)::value;
        const size_t smem_bytes = static_cast<size_t>(kTM) * row_smem;
        sm121_bf16_dual_gemv_kernel<kTM><<<grid_total, 256, smem_bytes, st>>>(
            reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()),
            x_bf16.stride(0),
            reinterpret_cast<const uint16_t*>(w0.data_ptr()),
            reinterpret_cast<const uint16_t*>(w1.data_ptr()),
            out0_bf16_ptr,
            out0_fp32_ptr,
            reinterpret_cast<uint16_t*>(out1.data_ptr()),
            static_cast<int>(m_cnt),
            static_cast<int>(N0),
            static_cast<int>(N1),
            static_cast<int>(K),
            static_cast<int>(m_off),
            grid0
        );
    };

    if (M == 1) {
        launch_slice(std::integral_constant<int, 1>{}, 0, 1);
    } else if (M == 2 && 2ULL * row_smem <= kSm121DefaultDynSmemMax) {
        launch_slice(std::integral_constant<int, 2>{}, 0, 2);
    } else if (M <= 4 && 4ULL * row_smem <= kSm121DefaultDynSmemMax) {
        launch_slice(std::integral_constant<int, 4>{}, 0, M);
    } else if (M <= 6 && 6ULL * row_smem <= kSm121DefaultDynSmemMax) {
        launch_slice(std::integral_constant<int, 6>{}, 0, M);
    } else if (M <= 8 && 8ULL * row_smem <= max_dyn_smem) {
        launch_slice(std::integral_constant<int, 8>{}, 0, M);
    } else if (M <= 12 && 12ULL * row_smem <= max_dyn_smem) {
        launch_slice(std::integral_constant<int, 12>{}, 0, M);
    } else if (M <= 16 && 16ULL * row_smem <= max_dyn_smem) {
        launch_slice(std::integral_constant<int, 16>{}, 0, M);
    } else if (8ULL * row_smem <= max_dyn_smem) {
        for (int64_t off = 0; off < M; off += 8) {
            launch_slice(std::integral_constant<int, 8>{}, off, std::min<int64_t>(8, M - off));
        }
    } else if (4ULL * row_smem <= kSm121DefaultDynSmemMax) {
        for (int64_t off = 0; off < M; off += 4) {
            launch_slice(std::integral_constant<int, 4>{}, off, std::min<int64_t>(4, M - off));
        }
    } else if (2ULL * row_smem <= kSm121DefaultDynSmemMax) {
        for (int64_t off = 0; off < M; off += 2) {
            launch_slice(std::integral_constant<int, 2>{}, off, std::min<int64_t>(2, M - off));
        }
    } else {
        for (int64_t off = 0; off < M; ++off) {
            launch_slice(std::integral_constant<int, 1>{}, off, 1);
        }
    }
}

// ============================================================================
// Wave 4E-4: Zero-Copy Strided BF16 RMSNorm & Fused Add + RMSNorm
//   - Consumes strided [M, D] BF16 slices (e.g. packed_reduced[:, :3072] or
//     packed_reduced[:, 3072:]) directly without intermediate .contiguous()
//   - Matches torch.ops._C.rms_norm and fused_add_rms_norm BF16 rounding (0-ULP)
//   - Named scalar / scoped float4 registers only (STACK = 0, LOCAL = 0)
// ============================================================================

template <bool kHasResidual>
__global__ void __launch_bounds__(256, 4) sm121_strided_rmsnorm_bf16_kernel(
    uint16_t* __restrict__ out_bf16,
    int64_t stride_out_m,
    const uint16_t* __restrict__ x_bf16,
    int64_t stride_x_m,
    uint16_t* __restrict__ residual_bf16,
    int64_t stride_res_m,
    const uint16_t* __restrict__ weight_bf16,
    int D,
    float eps
) {
    __shared__ float s_red[8];
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;

    const uint16_t* x_row = x_bf16 + static_cast<int64_t>(row) * stride_x_m;
    uint16_t* out_row = out_bf16 + static_cast<int64_t>(row) * stride_out_m;
    uint16_t* res_row = kHasResidual ? (residual_bf16 + static_cast<int64_t>(row) * stride_res_m) : nullptr;

    float sq = 0.0f;
    if ((D & 7) == 0) {
        const uint32_t n_u4 = static_cast<uint32_t>(D >> 3);
        for (uint32_t c = tid; c < n_u4; c += 256U) {
            const uint32_t col = c << 3;
            const uint4 xv = m5_load_bf16x8_safe(x_row + col);
            float4 xf0 = m5_bf16x4_u64_to_f4(xv.x, xv.y);
            float4 xf1 = m5_bf16x4_u64_to_f4(xv.z, xv.w);
            if constexpr (kHasResidual) {
                const uint4 rv = m5_load_bf16x8_safe(res_row + col);
                const float4 rf0 = m5_bf16x4_u64_to_f4(rv.x, rv.y);
                const float4 rf1 = m5_bf16x4_u64_to_f4(rv.z, rv.w);
                const uint32_t z0 = m5_pack_f2_to_bf16x2_u32(xf0.x + rf0.x, xf0.y + rf0.y);
                const uint32_t z1 = m5_pack_f2_to_bf16x2_u32(xf0.z + rf0.z, xf0.w + rf0.w);
                const uint32_t z2 = m5_pack_f2_to_bf16x2_u32(xf1.x + rf1.x, xf1.y + rf1.y);
                const uint32_t z3 = m5_pack_f2_to_bf16x2_u32(xf1.z + rf1.z, xf1.w + rf1.w);
                if ((reinterpret_cast<uintptr_t>(res_row + col) & 15ULL) == 0ULL) {
                    *reinterpret_cast<uint4*>(res_row + col) = make_uint4(z0, z1, z2, z3);
                } else {
                    res_row[col + 0U] = static_cast<uint16_t>(z0 & 0xFFFFU);
                    res_row[col + 1U] = static_cast<uint16_t>(z0 >> 16);
                    res_row[col + 2U] = static_cast<uint16_t>(z1 & 0xFFFFU);
                    res_row[col + 3U] = static_cast<uint16_t>(z1 >> 16);
                    res_row[col + 4U] = static_cast<uint16_t>(z2 & 0xFFFFU);
                    res_row[col + 5U] = static_cast<uint16_t>(z2 >> 16);
                    res_row[col + 6U] = static_cast<uint16_t>(z3 & 0xFFFFU);
                    res_row[col + 7U] = static_cast<uint16_t>(z3 >> 16);
                }
                xf0 = m5_bf16x4_u64_to_f4(z0, z1);
                xf1 = m5_bf16x4_u64_to_f4(z2, z3);
            }
            sq = fmaf(xf0.x, xf0.x, fmaf(xf0.y, xf0.y, fmaf(xf0.z, xf0.z, fmaf(xf0.w, xf0.w, sq))));
            sq = fmaf(xf1.x, xf1.x, fmaf(xf1.y, xf1.y, fmaf(xf1.z, xf1.z, fmaf(xf1.w, xf1.w, sq))));
        }
    } else {
        for (uint32_t col = tid; col < static_cast<uint32_t>(D); col += 256U) {
            float v = bf16_u16_to_f32(x_row[col]);
            if constexpr (kHasResidual) {
                const uint16_t zb = f32_to_bf16_u16(v + bf16_u16_to_f32(res_row[col]));
                res_row[col] = zb;
                v = bf16_u16_to_f32(zb);
            }
            sq = fmaf(v, v, sq);
        }
    }

    sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 16);
    sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 8);
    sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 4);
    sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 2);
    sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 1);
    if (lane == 0U) {
        s_red[wid] = sq;
    }
    __syncthreads();
    if (wid == 0U) {
        float v = (lane < 8U) ? s_red[lane] : 0.0f;
        v += __shfl_xor_sync(0xFFFFFFFFU, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFU, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFU, v, 1);
        if (lane == 0U) {
            s_red[0] = rsqrtf(v / static_cast<float>(D) + eps);
        }
    }
    __syncthreads();

    const float rstd = s_red[0];
    const uint16_t* src_row = kHasResidual ? res_row : x_row;
    if ((D & 7) == 0) {
        const uint32_t n_u4 = static_cast<uint32_t>(D >> 3);
        for (uint32_t c = tid; c < n_u4; c += 256U) {
            const uint32_t col = c << 3;
            const uint4 sv = m5_load_bf16x8_safe(src_row + col);
            const uint4 wv = m5_load_bf16x8_safe(weight_bf16 + col);
            const float4 sf0 = m5_bf16x4_u64_to_f4(sv.x, sv.y);
            const float4 sf1 = m5_bf16x4_u64_to_f4(sv.z, sv.w);
            const float4 wf0 = m5_bf16x4_u64_to_f4(wv.x, wv.y);
            const float4 wf1 = m5_bf16x4_u64_to_f4(wv.z, wv.w);
            const uint4 packed = make_uint4(
                m5_pack_f2_to_bf16x2_u32((sf0.x * rstd) * wf0.x, (sf0.y * rstd) * wf0.y),
                m5_pack_f2_to_bf16x2_u32((sf0.z * rstd) * wf0.z, (sf0.w * rstd) * wf0.w),
                m5_pack_f2_to_bf16x2_u32((sf1.x * rstd) * wf1.x, (sf1.y * rstd) * wf1.y),
                m5_pack_f2_to_bf16x2_u32((sf1.z * rstd) * wf1.z, (sf1.w * rstd) * wf1.w)
            );
            if ((reinterpret_cast<uintptr_t>(out_row + col) & 15ULL) == 0ULL) {
                *reinterpret_cast<uint4*>(out_row + col) = packed;
            } else {
                out_row[col + 0U] = static_cast<uint16_t>(packed.x & 0xFFFFU);
                out_row[col + 1U] = static_cast<uint16_t>(packed.x >> 16);
                out_row[col + 2U] = static_cast<uint16_t>(packed.y & 0xFFFFU);
                out_row[col + 3U] = static_cast<uint16_t>(packed.y >> 16);
                out_row[col + 4U] = static_cast<uint16_t>(packed.z & 0xFFFFU);
                out_row[col + 5U] = static_cast<uint16_t>(packed.z >> 16);
                out_row[col + 6U] = static_cast<uint16_t>(packed.w & 0xFFFFU);
                out_row[col + 7U] = static_cast<uint16_t>(packed.w >> 16);
            }
        }
    } else {
        for (uint32_t col = tid; col < static_cast<uint32_t>(D); col += 256U) {
            const float v = bf16_u16_to_f32(src_row[col]);
            const float w = bf16_u16_to_f32(weight_bf16[col]);
            out_row[col] = f32_to_bf16_u16((v * rstd) * w);
        }
    }
}

void strided_rmsnorm_bf16_op(
    torch::Tensor out,
    torch::Tensor input,
    torch::Tensor weight,
    double eps
) {
    TORCH_CHECK(out.is_cuda() && input.is_cuda() && weight.is_cuda(),
                "strided_rmsnorm_bf16 tensors must be on CUDA");
    TORCH_CHECK(out.dim() == 2 && input.dim() == 2 &&
                out.scalar_type() == torch::kBFloat16 &&
                input.scalar_type() == torch::kBFloat16 &&
                weight.scalar_type() == torch::kBFloat16 && weight.is_contiguous(),
                "strided_rmsnorm_bf16 expects 2D bfloat16 out/input and contiguous weight");
    const int64_t M = input.size(0);
    const int64_t D = input.size(1);
    TORCH_CHECK(out.size(0) == M && out.size(1) == D && weight.numel() == D,
                "strided_rmsnorm_bf16 shape mismatch");
    TORCH_CHECK(input.stride(1) == 1 && out.stride(1) == 1 && out.stride(0) >= D,
                "strided_rmsnorm_bf16 requires stride(1) == 1");
    if (M == 0 || D == 0) return;

    const int dev = input.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    sm121_strided_rmsnorm_bf16_kernel<false><<<static_cast<uint32_t>(M), 256, 0, st>>>(
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        out.stride(0),
        reinterpret_cast<const uint16_t*>(input.data_ptr()),
        input.stride(0),
        nullptr,
        0,
        reinterpret_cast<const uint16_t*>(weight.data_ptr()),
        static_cast<int>(D),
        static_cast<float>(eps)
    );
}

void strided_fused_add_rmsnorm_bf16_op(
    torch::Tensor out,
    torch::Tensor input,
    torch::Tensor residual,
    torch::Tensor weight,
    double eps
) {
    TORCH_CHECK(out.is_cuda() && input.is_cuda() && residual.is_cuda() && weight.is_cuda(),
                "strided_fused_add_rmsnorm_bf16 tensors must be on CUDA");
    TORCH_CHECK(out.dim() == 2 && input.dim() == 2 && residual.dim() == 2 &&
                out.scalar_type() == torch::kBFloat16 &&
                input.scalar_type() == torch::kBFloat16 &&
                residual.scalar_type() == torch::kBFloat16 &&
                weight.scalar_type() == torch::kBFloat16 && weight.is_contiguous(),
                "strided_fused_add_rmsnorm_bf16 expects 2D bfloat16 tensors and contiguous weight");
    const int64_t M = input.size(0);
    const int64_t D = input.size(1);
    TORCH_CHECK(out.size(0) == M && out.size(1) == D &&
                residual.size(0) == M && residual.size(1) == D && weight.numel() == D,
                "strided_fused_add_rmsnorm_bf16 shape mismatch");
    TORCH_CHECK(input.stride(1) == 1 && out.stride(1) == 1 && out.stride(0) >= D &&
                residual.stride(1) == 1 && residual.stride(0) >= D,
                "strided_fused_add_rmsnorm_bf16 requires stride(1) == 1");
    if (M == 0 || D == 0) return;

    const int dev = input.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    sm121_strided_rmsnorm_bf16_kernel<true><<<static_cast<uint32_t>(M), 256, 0, st>>>(
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        out.stride(0),
        reinterpret_cast<const uint16_t*>(input.data_ptr()),
        input.stride(0),
        reinterpret_cast<uint16_t*>(residual.data_ptr()),
        residual.stride(0),
        reinterpret_cast<const uint16_t*>(weight.data_ptr()),
        static_cast<int>(D),
        static_cast<float>(eps)
    );
}


// ============================================================================
// PART 10: Wave 4F-2 & 4F-3 Native SM121 Top-32 Stochastic MTP Drafter +
//          Zero-Host-Sync SafePrefixTopP & 32-Bit Radix/Gumbel Verifier
//          (100% STACK=0, LOCAL=0; KL(P_out || P_target) == 0.000000)
// ============================================================================

constexpr int kStochMtpTopK = 32;
constexpr int kStochMtpStatsCols = 4 + 2 * kStochMtpTopK;  // 68 floats
constexpr int kSafePrefixShardK = 256;
constexpr int kSafePrefixHeaderWords = 8;
constexpr int kSafePrefixPacketWords = kSafePrefixHeaderWords + 2 * kSafePrefixShardK;  // 520 floats
constexpr int kSafePrefixRadixWords = 256 * 3 + 4;  // 772 floats (256 x (cnt_u32, mass_f64_lo, mass_f64_hi) + 4 draft words)

M5_DEVICE uint32_t m5_f32_to_ord_u32(float x) noexcept {
    if (isnan(x)) return 0U;
    if (x == 0.0f) x = 0.0f;
    const uint32_t u = __float_as_uint(x);
    return (u & 0x80000000U) ? (~u) : (u | 0x80000000U);
}

M5_DEVICE float m5_ord_u32_to_f32(uint32_t k) noexcept {
    if (k == 0U) return -INFINITY;
    const uint32_t u = (k & 0x80000000U) ? (k & 0x7FFFFFFFU) : (~k);
    return __uint_as_float(u);
}

M5_DEVICE uint64_t m5_splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

M5_DEVICE double m5_uniform_f64(uint64_t seed, uint64_t stream_tag, uint64_t item) noexcept {
    const uint64_t h = m5_splitmix64(seed ^ m5_splitmix64(stream_tag) ^ (item * 0xD1B54A32D192ED03ULL));
    const uint64_t mant = (h >> 11) + 1ULL;
    return static_cast<double>(mant) * (1.0 / 9007199254740992.0);
}

M5_DEVICE double m5_gumbel_f64(uint64_t seed, uint64_t pos_step, uint32_t global_id) noexcept {
    const uint64_t h = m5_splitmix64(
        seed ^ m5_splitmix64(0x6A09E667F3BCC908ULL ^ pos_step) ^
        (static_cast<uint64_t>(global_id) * 0x9E3779B97F4A7C15ULL)
    );
    const double u = (static_cast<double>(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return -log(-log(u));
}

M5_DEVICE int64_t m5_read_any_int(const void* ptr, bool is_i64, int64_t idx) noexcept {
    return is_i64
        ? reinterpret_cast<const int64_t*>(ptr)[idx]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[idx]);
}

M5_DEVICE void m5_write_any_int(void* ptr, bool is_i64, int64_t idx, int64_t val) noexcept {
    if (is_i64) {
        reinterpret_cast<int64_t*>(ptr)[idx] = val;
    } else {
        reinterpret_cast<int32_t*>(ptr)[idx] = static_cast<int32_t>(val);
    }
}

template <typename LogitT>
M5_DEVICE float m5_load_logit_f32(const LogitT* ptr, int64_t idx) noexcept;

template <>
M5_DEVICE float m5_load_logit_f32<float>(const float* ptr, int64_t idx) noexcept {
    return ptr[idx];
}

template <>
M5_DEVICE float m5_load_logit_f32<uint16_t>(const uint16_t* ptr, int64_t idx) noexcept {
    return bf16_u16_to_f32(ptr[idx]);
}

// Parallel in-place SMEM bitonic sort descending by (key DESC, id ASC)
template <int kN, int kThreads>
M5_DEVICE void m5_bitonic_sort_desc_smem(uint32_t* s_key, uint32_t* s_id, int tid) noexcept {
    static_assert((kN & (kN - 1)) == 0, "kN must be power of 2");
    static_assert(kN == 2 * kThreads, "Each thread handles one compare-swap pair");
    for (int size = 2; size <= kN; size <<= 1) {
        for (int stride = (size >> 1); stride > 0; stride >>= 1) {
            const int pos = 2 * tid - (tid & (stride - 1));
            const int partner = pos + stride;
            const bool dir_desc = ((pos & size) == 0);
            const uint32_t ka = s_key[pos];
            const uint32_t ia = s_id[pos];
            const uint32_t kb = s_key[partner];
            const uint32_t ib = s_id[partner];
            const bool a_better = (ka > kb) || (ka == kb && ia < ib);
            if (a_better != dir_desc) {
                s_key[pos] = kb;
                s_id[pos] = ib;
                s_key[partner] = ka;
                s_id[partner] = ia;
            }
            __syncthreads();
        }
    }
}

// ----------------------------------------------------------------------------
// 10A. Wave 4F-2: Top-32 BF16-Rescored Stochastic MTP Drafting Kernels
// ----------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 4) sm121_mtp_stoch_reduce_kernel(
    float* __restrict__ stats_out,           // [1, rows, 68]
    const float* __restrict__ blk_raw_max,   // [rows, nblk]
    const int32_t* __restrict__ blk_best_id, // [rows, nblk]
    const float* __restrict__ blk_s_max,     // [rows, nblk]
    const float* __restrict__ blk_s_sum,     // [rows, nblk]
    int nblk
) {
    __shared__ uint32_t s_key[512];
    __shared__ uint32_t s_id[512];
    __shared__ float s_wmax[8];
    __shared__ float s_wsum[8];

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t base = static_cast<int64_t>(row) * nblk;

    float loc_smax = -INFINITY;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx = tid + p * 256;
        if (idx < nblk) {
            const float raw = blk_raw_max[base + idx];
            const int32_t bid = blk_best_id[base + idx];
            s_key[idx] = m5_f32_to_ord_u32(raw);
            s_id[idx] = static_cast<uint32_t>(bid);
            const float sm = blk_s_max[base + idx];
            if (!isnan(sm) && sm > loc_smax) loc_smax = sm;
        } else {
            s_key[idx] = 0U;
            s_id[idx] = 0xFFFFFFFFU;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFU, loc_smax, off);
        if (o > loc_smax) loc_smax = o;
    }
    if (lane == 0) s_wmax[warp] = loc_smax;
    __syncthreads();

    float row_s_max = -INFINITY;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_wmax[w] > row_s_max) row_s_max = s_wmax[w];
    }

    float loc_ssum = 0.0f;
    if (isfinite(row_s_max)) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 256;
            if (idx < nblk) {
                const float sm = blk_s_max[base + idx];
                const float ss = blk_s_sum[base + idx];
                if (isfinite(sm) && ss > 0.0f) {
                    loc_ssum += ss * __expf(sm - row_s_max);
                }
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        loc_ssum += __shfl_xor_sync(0xFFFFFFFFU, loc_ssum, off);
    }
    if (lane == 0) s_wsum[warp] = loc_ssum;
    __syncthreads();

    m5_bitonic_sort_desc_smem<512, 256>(s_key, s_id, tid);

    float* out_row = stats_out + static_cast<int64_t>(row) * kStochMtpStatsCols;
    if (tid == 0) {
        float row_s_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) row_s_sum += s_wsum[w];
        out_row[0] = m5_ord_u32_to_f32(s_key[0]);
        out_row[1] = __uint_as_float(s_id[0]);
        out_row[2] = row_s_max;
        out_row[3] = row_s_sum;
    }
    if (tid < kStochMtpTopK) {
        out_row[4 + 2 * tid + 0] = m5_ord_u32_to_f32(s_key[tid]);
        out_row[4 + 2 * tid + 1] = __uint_as_float(s_id[tid]);
    }
}

__global__ void __launch_bounds__(128, 4) sm121_mtp_stoch_combine_kernel(
    int64_t* __restrict__ sampled_out,
    float* __restrict__ shard_maxes,
    float* __restrict__ shard_sums,
    float* __restrict__ primary_probs,
    int64_t* __restrict__ runner_up_ids,
    float* __restrict__ runner_up_probs,
    int64_t runner_up_stride,
    int max_runner_steps,
    uint8_t* __restrict__ stoch_has_q,
    int32_t* __restrict__ stoch_draft_tok,
    float* __restrict__ stoch_q_drawn,
    int32_t* __restrict__ stoch_q_ids,
    float* __restrict__ stoch_q_probs,
    int max_states,
    int max_spec_steps,
    const float* __restrict__ gathered_stats,  // [tp_size, rows, 68]
    const void* __restrict__ src_pos_ptr,
    bool src_pos_i64,
    const void* __restrict__ idx_mapping_ptr,
    bool idx_i64,
    const void* __restrict__ draft_step_ptr,
    bool step_i64,
    const float* __restrict__ temperature,
    const float* __restrict__ top_p_arr,
    const void* __restrict__ top_k_ptr,
    bool topk_i64,
    const float* __restrict__ min_p_arr,
    const int64_t* __restrict__ seeds,
    const uint8_t* __restrict__ stoch_eligible,
    int rows,
    int tp_size,
    int vocab_size,
    bool enable_stoch,
    bool store_runner_up
) {
    __shared__ uint32_t s_key[256];
    __shared__ uint32_t s_id[256];
    __shared__ float s_rank_smax[8];
    __shared__ float s_rank_ssum[8];
    __shared__ double s_wq[kStochMtpTopK];
    __shared__ float s_qprob[kStochMtpTopK];

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int slot = tid + p * 128;
        const int r = slot / kStochMtpTopK;
        const int j = slot % kStochMtpTopK;
        if (r < tp_size) {
            const float* r_base =
                gathered_stats + (static_cast<int64_t>(r) * rows + row) * kStochMtpStatsCols;
            const float rv = r_base[4 + 2 * j + 0];
            const uint32_t gid = __float_as_uint(r_base[4 + 2 * j + 1]);
            s_key[slot] = (isfinite(rv) && gid != 0xFFFFFFFFU) ? m5_f32_to_ord_u32(rv) : 0U;
            s_id[slot] = gid;
            if (j == 0) {
                s_rank_smax[r] = r_base[2];
                s_rank_ssum[r] = r_base[3];
            }
        } else {
            s_key[slot] = 0U;
            s_id[slot] = 0xFFFFFFFFU;
        }
    }
    __syncthreads();

    m5_bitonic_sort_desc_smem<256, 128>(s_key, s_id, tid);

    if (tid == 0) {
        const int64_t state = m5_read_any_int(idx_mapping_ptr, idx_i64, row);
        const int64_t step_idx = m5_read_any_int(draft_step_ptr, step_i64, 0);
        const bool valid_state = (state >= 0 && state < max_states);
        const float raw_temp = valid_state ? temperature[state] : 0.0f;
        const float eff_t = (raw_temp > 0.0f) ? raw_temp : 1.0f;

        const float win_val = m5_ord_u32_to_f32(s_key[0]);
        const int64_t win_id = (s_id[0] != 0xFFFFFFFFU) ? static_cast<int64_t>(s_id[0]) : 0LL;
        const float win_scaled = isfinite(win_val) ? (win_val / eff_t) : -INFINITY;

        float glob_s_max = win_scaled;
        for (int r = 0; r < tp_size; ++r) {
            if (s_rank_smax[r] > glob_s_max) glob_s_max = s_rank_smax[r];
        }
        float glob_s_sum = 0.0f;
        if (isfinite(glob_s_max)) {
            for (int r = 0; r < tp_size; ++r) {
                if (isfinite(s_rank_smax[r]) && s_rank_ssum[r] > 0.0f) {
                    glob_s_sum += s_rank_ssum[r] * __expf(s_rank_smax[r] - glob_s_max);
                }
            }
        }
        const float win_exp = (isfinite(glob_s_max) && isfinite(win_scaled))
            ? __expf(win_scaled - glob_s_max)
            : 0.0f;
        const float eff_glob_sum = fmaxf(glob_s_sum, win_exp);
        const float prim_prob = (eff_glob_sum > 0.0f && win_exp > 0.0f)
            ? (win_exp / eff_glob_sum)
            : 0.0f;

        const bool can_stoch =
            enable_stoch &&
            valid_state &&
            (raw_temp > 0.0f) &&
            isfinite(win_val) &&
            (stoch_eligible == nullptr || stoch_eligible[state] != 0U) &&
            (step_idx >= 0 && step_idx < max_spec_steps);

        int64_t final_tok = win_id;
        float conf_prob = prim_prob;

        if (!can_stoch) {
            sampled_out[row] = win_id;
            if (valid_state && step_idx >= 0 && step_idx < max_spec_steps) {
                stoch_has_q[state * max_spec_steps + step_idx] = 0U;
            }
        } else {
            const float tp_val = top_p_arr[state];
            const int64_t tk_raw = m5_read_any_int(top_k_ptr, topk_i64, state);
            const int tk_val = (tk_raw > 0 && tk_raw < vocab_size)
                ? static_cast<int>(tk_raw < kStochMtpTopK ? tk_raw : kStochMtpTopK)
                : kStochMtpTopK;
            const float mp_val = min_p_arr[state];
            const uint64_t seed_u64 = static_cast<uint64_t>(seeds[state]);
            const uint64_t src_pos_u64 = static_cast<uint64_t>(
                m5_read_any_int(src_pos_ptr, src_pos_i64, row)
            );

            const float d0 = win_val / raw_temp;
            const float minp_thr = (mp_val > 0.0f) ? (d0 + logf(mp_val)) : -INFINITY;
            int m = 0;
            double est_cov = 0.0;
            for (int j = 0; j < tk_val; ++j) {
                if (s_key[j] == 0U || s_id[j] == 0xFFFFFFFFU) break;
                const float dj = m5_ord_u32_to_f32(s_key[j]) / raw_temp;
                if (!isfinite(dj)) break;
                if (j > 0 && mp_val > 0.0f && dj < minp_thr) break;
                const double p_est = (eff_glob_sum > 0.0f && isfinite(glob_s_max))
                    ? (exp(static_cast<double>(dj - glob_s_max)) / static_cast<double>(eff_glob_sum))
                    : 0.0;
                est_cov += p_est;
                m = j + 1;
                if (tp_val < 1.0f && est_cov >= static_cast<double>(tp_val)) break;
            }
            if (m <= 0) m = 1;

            double z_q = 0.0;
            for (int j = 0; j < m; ++j) {
                const float dj = m5_ord_u32_to_f32(s_key[j]) / raw_temp;
                const double w = exp(static_cast<double>(dj - d0));
                s_wq[j] = w;
                z_q += w;
            }
            float sum_f32 = 0.0f;
            const int64_t q_slot_base = (state * max_spec_steps + step_idx) * kStochMtpTopK;
            for (int j = 0; j < kStochMtpTopK; ++j) {
                if (j < m && z_q > 0.0) {
                    const float pj = static_cast<float>(s_wq[j] / z_q);
                    s_qprob[j] = pj;
                    sum_f32 += pj;
                    stoch_q_ids[q_slot_base + j] = static_cast<int32_t>(s_id[j]);
                } else {
                    s_qprob[j] = 0.0f;
                    stoch_q_ids[q_slot_base + j] = -1;
                }
            }
            if (sum_f32 > 0.0f) {
                const float inv_s = 1.0f / sum_f32;
                double tail_s = 0.0;
                for (int j = 1; j < m; ++j) {
                    s_qprob[j] *= inv_s;
                    tail_s += static_cast<double>(s_qprob[j]);
                }
                s_qprob[0] = static_cast<float>(fmax(0.0, 1.0 - tail_s));
            } else {
                s_qprob[0] = 1.0f;
            }
            for (int j = 0; j < kStochMtpTopK; ++j) {
                stoch_q_probs[q_slot_base + j] = s_qprob[j];
            }

            const double u_draft = m5_uniform_f64(
                seed_u64,
                0xD1B54A32D192ED03ULL ^ (static_cast<uint64_t>(step_idx) << 32),
                src_pos_u64
            );
            double cdf = 0.0;
            int chosen = m - 1;
            for (int j = 0; j < m; ++j) {
                cdf += static_cast<double>(s_qprob[j]);
                if (u_draft <= cdf && s_qprob[j] > 0.0f) {
                    chosen = j;
                    break;
                }
            }
            while (chosen > 0 && s_qprob[chosen] <= 0.0f) --chosen;

            final_tok = static_cast<int64_t>(s_id[chosen]);
            sampled_out[row] = final_tok;
            const int64_t st_off = state * max_spec_steps + step_idx;
            stoch_has_q[st_off] = 1U;
            stoch_draft_tok[st_off] = static_cast<int32_t>(final_tok);
            stoch_q_drawn[st_off] = s_qprob[chosen];

            const float denom_p = (tp_val < 1.0f) ? fmaxf(tp_val, 1e-4f) : 1.0f;
            conf_prob = (m == 1)
                ? prim_prob
                : fminf(0.95f, fmaxf(prim_prob, 0.85f * fminf(1.0f, static_cast<float>(est_cov) / denom_p)));
        }

        // Re-anchor shard stats at win_scaled using conf_prob (preserves exact T=0 prim_prob and boosts T>0 prose!)
        const float inv_conf = (conf_prob > 1e-12f) ? (1.0f / conf_prob) : 1.0f;
        const float anch_max = isfinite(win_scaled) ? win_scaled : 0.0f;
        for (int r = 0; r < tp_size; ++r) {
            const float p_term = (isfinite(glob_s_max) && isfinite(s_rank_smax[r]))
                ? (s_rank_ssum[r] * __expf(s_rank_smax[r] - glob_s_max))
                : 0.0f;
            const float p_share = (glob_s_sum > 0.0f)
                ? (p_term / glob_s_sum)
                : (1.0f / static_cast<float>(tp_size));
            shard_maxes[row * tp_size + r] = anch_max;
            shard_sums[row * tp_size + r] = p_share * inv_conf;
        }

        if (step_idx >= 0 && step_idx < max_runner_steps) {
            const int64_t r_off = static_cast<int64_t>(row) * runner_up_stride + step_idx;
            primary_probs[r_off] = conf_prob;
            if (store_runner_up) {
                const float sec_val = m5_ord_u32_to_f32(s_key[1]);
                const int64_t sec_id = (s_id[1] != 0xFFFFFFFFU) ? static_cast<int64_t>(s_id[1]) : -1LL;
                const float sec_prob = (eff_glob_sum > 0.0f && isfinite(sec_val) && isfinite(glob_s_max))
                    ? fminf(1.0f, __expf(sec_val / eff_t - glob_s_max) / eff_glob_sum)
                    : 0.0f;
                runner_up_ids[r_off] = sec_id;
                runner_up_probs[r_off] = sec_prob;
            }
        }
    }
}

__global__ void __launch_bounds__(32, 8) sm121_mtp_stoch_clear_mask_kernel(
    uint8_t* __restrict__ stoch_has_q,
    int max_states,
    int max_spec_steps,
    const void* __restrict__ idx_mapping_ptr,
    bool idx_i64,
    const int32_t* __restrict__ copy_int_state,
    int64_t copy_state_stride,
    int clear_from_step,
    bool copy_only
) {
    const int req = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int64_t state = m5_read_any_int(idx_mapping_ptr, idx_i64, req);
    if (state < 0 || state >= max_states) return;

    if (copy_only) {
        if (copy_int_state == nullptr) return;
        const int32_t copy_len = copy_int_state[state * copy_state_stride];
        if (copy_len <= 0) return;
    }
    for (int s = clear_from_step + lane; s < max_spec_steps; s += 32) {
        if (s >= 0) {
            stoch_has_q[state * max_spec_steps + s] = 0U;
        }
    }
}

void mtp_stoch_draft_reduce_op(
    torch::Tensor blk_raw_max,
    torch::Tensor blk_best_id,
    torch::Tensor blk_s_max,
    torch::Tensor blk_s_sum,
    torch::Tensor stats_out
) {
    TORCH_CHECK(blk_raw_max.is_cuda() && blk_best_id.is_cuda() && stats_out.is_cuda(), "MTP reduce tensors must be CUDA");
    const int64_t rows = blk_raw_max.size(0);
    const int64_t nblk = blk_raw_max.size(1);
    if (rows == 0) return;
    TORCH_CHECK(nblk >= 1 && nblk <= 512, "mtp_stoch_draft_reduce supports nblk <= 512, got ", nblk);
    TORCH_CHECK(stats_out.numel() >= rows * kStochMtpStatsCols, "stats_out too small");

    const int dev = blk_raw_max.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    sm121_mtp_stoch_reduce_kernel<<<static_cast<uint32_t>(rows), 256, 0, st>>>(
        stats_out.data_ptr<float>(),
        blk_raw_max.data_ptr<float>(),
        blk_best_id.data_ptr<int32_t>(),
        blk_s_max.data_ptr<float>(),
        blk_s_sum.data_ptr<float>(),
        static_cast<int>(nblk)
    );
}

void mtp_stoch_draft_combine_op(
    torch::Tensor sampled_out,
    torch::Tensor shard_maxes,
    torch::Tensor shard_sums,
    torch::Tensor primary_probs,
    torch::Tensor runner_up_ids,
    torch::Tensor runner_up_probs,
    torch::Tensor stoch_has_q,
    torch::Tensor stoch_draft_tok,
    torch::Tensor stoch_q_drawn,
    torch::Tensor stoch_q_ids,
    torch::Tensor stoch_q_probs,
    torch::Tensor gathered_stats,
    torch::Tensor sample_src_positions,
    torch::Tensor idx_mapping,
    torch::Tensor draft_step,
    torch::Tensor temperature,
    torch::Tensor top_p,
    torch::Tensor top_k,
    torch::Tensor min_p,
    torch::Tensor seeds,
    std::optional<torch::Tensor> stoch_eligible,
    int64_t vocab_size,
    bool enable_stoch,
    bool store_runner_up
) {
    const int64_t rows = sampled_out.size(0);
    if (rows == 0) return;
    const int64_t tp_size = gathered_stats.size(0);
    TORCH_CHECK(tp_size >= 1 && tp_size <= 8, "Unsupported tp_size in mtp_stoch_draft_combine: ", tp_size);
    const int dev = sampled_out.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();

    sm121_mtp_stoch_combine_kernel<<<static_cast<uint32_t>(rows), 128, 0, st>>>(
        sampled_out.data_ptr<int64_t>(),
        shard_maxes.data_ptr<float>(),
        shard_sums.data_ptr<float>(),
        primary_probs.data_ptr<float>(),
        runner_up_ids.data_ptr<int64_t>(),
        runner_up_probs.data_ptr<float>(),
        runner_up_ids.stride(0),
        static_cast<int>(primary_probs.size(1)),
        stoch_has_q.data_ptr<uint8_t>(),
        stoch_draft_tok.data_ptr<int32_t>(),
        stoch_q_drawn.data_ptr<float>(),
        stoch_q_ids.data_ptr<int32_t>(),
        stoch_q_probs.data_ptr<float>(),
        static_cast<int>(stoch_has_q.size(0)),
        static_cast<int>(stoch_has_q.size(1)),
        gathered_stats.data_ptr<float>(),
        sample_src_positions.data_ptr(),
        sample_src_positions.scalar_type() == torch::kInt64,
        idx_mapping.data_ptr(),
        idx_mapping.scalar_type() == torch::kInt64,
        draft_step.data_ptr(),
        draft_step.scalar_type() == torch::kInt64,
        temperature.data_ptr<float>(),
        top_p.data_ptr<float>(),
        top_k.data_ptr(),
        top_k.scalar_type() == torch::kInt64,
        min_p.data_ptr<float>(),
        seeds.data_ptr<int64_t>(),
        stoch_eligible.has_value() ? stoch_eligible->data_ptr<uint8_t>() : nullptr,
        static_cast<int>(rows),
        static_cast<int>(tp_size),
        static_cast<int>(vocab_size),
        enable_stoch,
        store_runner_up
    );
}

void mtp_stoch_clear_mask_op(
    torch::Tensor stoch_has_q,
    torch::Tensor idx_mapping,
    std::optional<torch::Tensor> copy_int_state,
    int64_t copy_state_stride,
    int64_t clear_from_step,
    bool copy_only
) {
    const int64_t num_reqs = idx_mapping.size(0);
    if (num_reqs <= 0) return;
    const int dev = stoch_has_q.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();

    sm121_mtp_stoch_clear_mask_kernel<<<static_cast<uint32_t>(num_reqs), 32, 0, st>>>(
        stoch_has_q.data_ptr<uint8_t>(),
        static_cast<int>(stoch_has_q.size(0)),
        static_cast<int>(stoch_has_q.size(1)),
        idx_mapping.data_ptr(),
        idx_mapping.scalar_type() == torch::kInt64,
        copy_int_state.has_value() ? copy_int_state->data_ptr<int32_t>() : nullptr,
        copy_state_stride,
        static_cast<int>(clear_from_step),
        copy_only
    );
}

// ----------------------------------------------------------------------------
// 10A-2. Wave 6A: Native SM121 2-Bit Lloyd-Max Q2 Draft lm_head + Fused
//        Block-512 Online-Softmax & Top-4 Exact Untouched BF16 Rescore (KL=0)
// ----------------------------------------------------------------------------

constexpr int kMtpQ2BlockVocab = 512;
constexpr int kMtpQ2MaxTileM = 8;

struct MtpQ2DraftHeadLayout {
    size_t off_q2 = 0;
    size_t off_sc_e4m3 = 0;
    size_t off_row_scale = 0;
    size_t total_bytes = 0;

    M5_HD static size_t align256(size_t n) noexcept {
        return (n + 255ULL) & ~static_cast<size_t>(255ULL);
    }

    M5_HD static MtpQ2DraftHeadLayout compute(size_t V, size_t K) noexcept {
        MtpQ2DraftHeadLayout L;
        L.off_q2 = 0;
        L.total_bytes = align256(V * (K >> 2));
        L.off_sc_e4m3 = L.total_bytes;
        L.total_bytes += align256(V * (K >> 5));
        L.off_row_scale = L.total_bytes;
        L.total_bytes += align256(V * sizeof(float));
        return L;
    }
};

__global__ void __launch_bounds__(256, 2) sm121_mtp_q2_build_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint8_t* __restrict__ q2_base,
    uint8_t* __restrict__ sc_e4m3_base,
    float* __restrict__ row_scale_base,
    int V,
    int K
) {
    __shared__ float s_blk_sc[256];
    __shared__ float s_wmax[8];
    __shared__ float s_row_sc;

    const int r = static_cast<int>(blockIdx.x);
    if (r >= V) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;
    const int n_groups = K >> 5;

    const uint16_t* wr = w_bf16 + static_cast<size_t>(r) * K;
    uint8_t* r_q2 = q2_base + static_cast<size_t>(r) * (K >> 2);
    uint8_t* r_sc = sc_e4m3_base + static_cast<size_t>(r) * n_groups;

    float w_smax = 0.0f;
    for (int b = static_cast<int>(wid); b < n_groups; b += 8) {
        const float wf = bf16_u16_to_f32(wr[(b << 5) + static_cast<int>(lane)]);
        float w_sq = wf * wf;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            w_sq += __shfl_xor_sync(0xFFFFFFFFU, w_sq, off);
        }
        float s = 0.498f * sqrtf(w_sq * (1.0f / 32.0f));
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const float qf = (wf >= 0.0f)
                ? ((wf >= 2.0f * s) ? 3.0f : 1.0f)
                : ((wf >= -2.0f * s) ? -1.0f : -3.0f);
            float num = wf * qf;
            float den = qf * qf;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                num += __shfl_xor_sync(0xFFFFFFFFU, num, off);
                den += __shfl_xor_sync(0xFFFFFFFFU, den, off);
            }
            s = (den > 0.0f) ? fmaxf(num / den, 0.0f) : 0.0f;
        }
        if (lane == 0U) {
            s_blk_sc[b] = s;
            w_smax = fmaxf(w_smax, s);
        }

        const uint32_t c = (wf >= 0.0f)
            ? ((wf >= 2.0f * s) ? 3U : 2U)
            : ((wf >= -2.0f * s) ? 1U : 0U);
        uint32_t c_pack = c | (__shfl_down_sync(0xFFFFFFFFU, c, 1) << 2);
        c_pack |= (__shfl_down_sync(0xFFFFFFFFU, c_pack, 2) << 4);
        if ((lane & 3U) == 0U) {
            r_q2[(b << 3) + (lane >> 2)] = static_cast<uint8_t>(c_pack);
        }
    }

    if (lane == 0U) {
        s_wmax[wid] = w_smax;
    }
    __syncthreads();

    if (tid == 0U) {
        float rmax = s_wmax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            rmax = fmaxf(rmax, s_wmax[w]);
        }
        const float rsc = (rmax > 0.0f) ? (rmax * (1.0f / 240.0f)) : 1.0f;
        row_scale_base[r] = rsc;
        s_row_sc = (rmax > 0.0f) ? (1.0f / rsc) : 0.0f;
    }
    __syncthreads();

    const float inv_rsc = s_row_sc;
    for (int b = static_cast<int>(tid); b < n_groups; b += 256) {
        r_sc[b] = f32_to_fp8_e4m3_rtne(s_blk_sc[b] * inv_rsc);
    }
}

__global__ void __launch_bounds__(256, 2) sm121_mtp_q2_quant_x_kernel(
    const uint16_t* __restrict__ x_bf16,
    int64_t stride_x_m,
    const void* __restrict__ idx_mapping_ptr,
    bool idx_i64,
    const float* __restrict__ temperature,
    int max_states,
    uint32_t* __restrict__ x_i8_u32,
    float* __restrict__ x_scale,
    float* __restrict__ inv_temp_out,
    int m_off,
    int cur_m,
    int K
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= cur_m) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;
    const int n_u32 = K >> 2;
    const int n_groups = K >> 5;

    if (tid == 0U) {
        const int64_t req = m5_read_any_int(idx_mapping_ptr, idx_i64, m_off + m);
        const float raw_t = (req >= 0 && req < max_states) ? temperature[req] : 0.0f;
        inv_temp_out[m] = (raw_t > 0.0f) ? (1.0f / raw_t) : 1.0f;
    }

    const uint16_t* xm = x_bf16 + static_cast<int64_t>(m_off + m) * stride_x_m;
    uint32_t* xm_i8 = x_i8_u32 + static_cast<size_t>(m) * n_u32;
    float* xm_sc = x_scale + static_cast<size_t>(m) * n_groups;

    for (int b = static_cast<int>(wid); b < n_groups; b += 8) {
        const float xf = bf16_u16_to_f32(xm[(b << 5) + static_cast<int>(lane)]);
        float amax = fabsf(xf);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, off));
        }
        const float sx = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_sx = (sx > 0.0f) ? (1.0f / sx) : 0.0f;
        if (lane == 0U) {
            xm_sc[b] = sx;
        }
        int q = __float2int_rn(xf * inv_sx);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
        uint32_t pack4 = qb | (__shfl_down_sync(0xFFFFFFFFU, qb, 1) << 8);
        pack4 |= (__shfl_down_sync(0xFFFFFFFFU, pack4, 2) << 16);
        if ((lane & 3U) == 0U) {
            xm_i8[(b << 3) + (lane >> 2)] = pack4;
        }
    }
}

struct MtpQ2WarpRowAcc {
    float s_max;
    float s_sum;
    float top0_v;
    float top1_v;
    float top2_v;
    float top3_v;
    int32_t top0_r;
    int32_t top1_r;
    int32_t top2_r;
    int32_t top3_r;

    M5_DEVICE void init() noexcept {
        s_max = -INFINITY;
        s_sum = 0.0f;
        top0_v = -INFINITY;
        top1_v = -INFINITY;
        top2_v = -INFINITY;
        top3_v = -INFINITY;
        top0_r = -1;
        top1_r = -1;
        top2_r = -1;
        top3_r = -1;
    }

    M5_DEVICE void observe(float raw_val, int32_t r, float inv_t) noexcept {
        const float sv = raw_val * inv_t;
        if (sv > s_max) {
            s_sum = isfinite(s_max) ? (s_sum * __expf(s_max - sv) + 1.0f) : 1.0f;
            s_max = sv;
        } else if (isfinite(sv)) {
            s_sum += __expf(sv - s_max);
        }
        if (raw_val > top3_v || (raw_val == top3_v && (top3_r < 0 || r < top3_r))) {
            if (raw_val > top0_v || (raw_val == top0_v && (top0_r < 0 || r < top0_r))) {
                top3_v = top2_v; top3_r = top2_r;
                top2_v = top1_v; top2_r = top1_r;
                top1_v = top0_v; top1_r = top0_r;
                top0_v = raw_val; top0_r = r;
            } else if (raw_val > top1_v || (raw_val == top1_v && (top1_r < 0 || r < top1_r))) {
                top3_v = top2_v; top3_r = top2_r;
                top2_v = top1_v; top2_r = top1_r;
                top1_v = raw_val; top1_r = r;
            } else if (raw_val > top2_v || (raw_val == top2_v && (top2_r < 0 || r < top2_r))) {
                top3_v = top2_v; top3_r = top2_r;
                top2_v = raw_val; top2_r = r;
            } else {
                top3_v = raw_val; top3_r = r;
            }
        }
    }
};

template <int TILE_M>
__global__ void __launch_bounds__(256, 2) sm121_mtp_q2_fused_block_rescore_kernel(
    const uint16_t* __restrict__ x_bf16,
    int64_t stride_x_m,
    const uint16_t* __restrict__ w_bf16,
    const uint8_t* __restrict__ q2_base,
    const uint8_t* __restrict__ sc_e4m3_base,
    const float* __restrict__ row_scale_base,
    const uint32_t* __restrict__ x_i8_u32,
    const float* __restrict__ x_scale,
    const float* __restrict__ inv_temp_in,
    float* __restrict__ blk_raw_max,
    int32_t* __restrict__ blk_best_id,
    float* __restrict__ blk_s_max,
    float* __restrict__ blk_s_sum,
    int m_off,
    int cur_m,
    int V,
    int K,
    int nblk,
    int vocab_start
) {
    extern __shared__ __align__(16) uint32_t smem_q2[];
    __shared__ float s_inv_t[TILE_M];
    __shared__ float s_ws_max[TILE_M][8];
    __shared__ float s_ws_sum[TILE_M][8];
    __shared__ float s_wtop_val[TILE_M][32];
    __shared__ int32_t s_wtop_row[TILE_M][32];
    __shared__ int32_t s_top4_row[TILE_M][4];
    __shared__ float s_top4_ap_raw[TILE_M][4];
    __shared__ float s_top4_exact_raw[TILE_M][4];

    const int blk = static_cast<int>(blockIdx.x);
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;
    const int n_u32 = K >> 2;
    const int n_groups = K >> 5;
    const int valid_m = (cur_m < TILE_M) ? cur_m : TILE_M;

    uint32_t* s_xi8 = smem_q2;
    float* s_xsc = reinterpret_cast<float*>(s_xi8 + TILE_M * n_u32);

    for (int i = static_cast<int>(tid); i < valid_m * n_u32; i += 256) {
        s_xi8[i] = x_i8_u32[i];
    }
    for (int i = static_cast<int>(tid); i < valid_m * n_groups; i += 256) {
        s_xsc[i] = x_scale[i];
    }
    if (tid < static_cast<uint32_t>(valid_m)) {
        s_inv_t[tid] = inv_temp_in[tid];
    }
    __syncthreads();

    // Lane m (0 <= lane < valid_m <= 8) owns row m's online-softmax + Top-4 tracker (10 regs/thread total,
    // independent of TILE_M = 1..8 -> guaranteed STACK=0, LOCAL=0 zero spills and parallel observe()).
    MtpQ2WarpRowAcc my_acc;
    my_acc.init();
    const float my_inv_t = (static_cast<int>(lane) < valid_m) ? s_inv_t[lane] : 1.0f;

    const int r_begin = blk * kMtpQ2BlockVocab;
    const int r_end = ((r_begin + kMtpQ2BlockVocab) < V) ? (r_begin + kMtpQ2BlockVocab) : V;

    for (int r = r_begin + static_cast<int>(wid); r < r_end; r += 8) {
        const auto* r_q2_u2 = reinterpret_cast<const uint2*>(q2_base + static_cast<size_t>(r) * (K >> 2));
        const uint8_t* r_sc = sc_e4m3_base + static_cast<size_t>(r) * n_groups;
        const float row_sc = row_scale_base[r];

        float ap[TILE_M];
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) ap[m] = 0.0f;

        for (int b = static_cast<int>(lane); b < n_groups; b += 32) {
            const uint2 q2v = moe_ld_u2_cs(r_q2_u2 + b);
            const float sb = m5_fp8_e4m3_pos_u8_to_f32(r_sc[b]);

            const uint32_t w0 = m5_unpack_q2_x4_to_s8x4(q2v.x & 0xFFU);
            const uint32_t w1 = m5_unpack_q2_x4_to_s8x4((q2v.x >> 8) & 0xFFU);
            const uint32_t w2 = m5_unpack_q2_x4_to_s8x4((q2v.x >> 16) & 0xFFU);
            const uint32_t w3 = m5_unpack_q2_x4_to_s8x4(q2v.x >> 24);
            const uint32_t w4 = m5_unpack_q2_x4_to_s8x4(q2v.y & 0xFFU);
            const uint32_t w5 = m5_unpack_q2_x4_to_s8x4((q2v.y >> 8) & 0xFFU);
            const uint32_t w6 = m5_unpack_q2_x4_to_s8x4((q2v.y >> 16) & 0xFFU);
            const uint32_t w7 = m5_unpack_q2_x4_to_s8x4(q2v.y >> 24);

            const int x_off = b << 3;
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                if (m < valid_m) {
                    const uint32_t* xm_i8 = s_xi8 + m * n_u32 + x_off;
                    const uint4 x0 = *reinterpret_cast<const uint4*>(xm_i8);
                    const uint4 x1 = *reinterpret_cast<const uint4*>(xm_i8 + 4);
                    int32_t acc_i = 0;
                    acc_i = m5_dp4a_s8(w0, x0.x, acc_i);
                    acc_i = m5_dp4a_s8(w1, x0.y, acc_i);
                    acc_i = m5_dp4a_s8(w2, x0.z, acc_i);
                    acc_i = m5_dp4a_s8(w3, x0.w, acc_i);
                    acc_i = m5_dp4a_s8(w4, x1.x, acc_i);
                    acc_i = m5_dp4a_s8(w5, x1.y, acc_i);
                    acc_i = m5_dp4a_s8(w6, x1.z, acc_i);
                    acc_i = m5_dp4a_s8(w7, x1.w, acc_i);
                    ap[m] = fmaf(static_cast<float>(acc_i), sb * s_xsc[m * n_groups + b], ap[m]);
                }
            }
        }

        float my_sum = 0.0f;
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < valid_m) {
                float v = ap[m];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v += __shfl_xor_sync(0xFFFFFFFFU, v, off);
                }
                if (static_cast<int>(lane) == m) {
                    my_sum = v;
                }
            }
        }
        if (static_cast<int>(lane) < valid_m) {
            my_acc.observe(my_sum * row_sc, r, my_inv_t);
        }
    }

    if (static_cast<int>(lane) < valid_m) {
        const uint32_t m = lane;
        s_ws_max[m][wid] = my_acc.s_max;
        s_ws_sum[m][wid] = my_acc.s_sum;
        const uint32_t base4 = wid * 4U;
        s_wtop_val[m][base4 + 0U] = my_acc.top0_v;
        s_wtop_val[m][base4 + 1U] = my_acc.top1_v;
        s_wtop_val[m][base4 + 2U] = my_acc.top2_v;
        s_wtop_val[m][base4 + 3U] = my_acc.top3_v;
        s_wtop_row[m][base4 + 0U] = my_acc.top0_r;
        s_wtop_row[m][base4 + 1U] = my_acc.top1_r;
        s_wtop_row[m][base4 + 2U] = my_acc.top2_r;
        s_wtop_row[m][base4 + 3U] = my_acc.top3_r;
    }
    __syncthreads();

    // Warp m (0 <= wid < valid_m <= 8) selects exact Top-4 candidates across the 32 warp winners
    if (static_cast<int>(wid) < valid_m) {
        const int m = static_cast<int>(wid);
        float cv = s_wtop_val[m][lane];
        int32_t cr = s_wtop_row[m][lane];
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            float bv = cv;
            int32_t br = cr;
            uint32_t bl = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFU, bv, off);
                const int32_t orow = __shfl_xor_sync(0xFFFFFFFFU, br, off);
                const uint32_t ol = __shfl_xor_sync(0xFFFFFFFFU, bl, off);
                const bool take = (orow >= 0) && (
                    (br < 0) || (ov > bv) || (ov == bv && orow < br)
                );
                if (take) {
                    bv = ov;
                    br = orow;
                    bl = ol;
                }
            }
            if (lane == 0U) {
                s_top4_row[m][kc] = br;
                s_top4_ap_raw[m][kc] = bv;
            }
            if (lane == bl) {
                cv = -INFINITY;
                cr = -1;
            }
        }
    }
    __syncthreads();

    // Exact BF16 rescore of all valid_m * 4 <= 16 block candidates across the 8 warps
    const int total_jobs = valid_m * 4;
    for (int job = static_cast<int>(wid); job < total_jobs; job += 8) {
        const int m = job >> 2;
        const int kc = job & 3;
        const int32_t cand_r = s_top4_row[m][kc];
        float ex = -INFINITY;
        if (cand_r >= 0 && cand_r < V) {
            const uint16_t* xm = x_bf16 + static_cast<int64_t>(m_off + m) * stride_x_m;
            const bool aligned16 =
                ((reinterpret_cast<uintptr_t>(w_bf16) & 15ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(xm) & 15ULL) == 0ULL) &&
                ((K & 7) == 0);
            ex = m5_warp_dot_bf16_f32(w_bf16 + static_cast<size_t>(cand_r) * K, xm, K, lane, aligned16);
        }
        if (lane == 0U) {
            s_top4_exact_raw[m][kc] = ex;
        }
    }
    __syncthreads();

    // Final online-softmax replacement & block output store (1 thread per m)
    if (tid < static_cast<uint32_t>(valid_m)) {
        const int m = static_cast<int>(tid);
        const float inv_t = s_inv_t[m];

        float old_smax = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_ws_max[m][w] > old_smax) old_smax = s_ws_max[m][w];
        }
        float old_ssum = 0.0f;
        if (isfinite(old_smax)) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (isfinite(s_ws_max[m][w]) && s_ws_sum[m][w] > 0.0f) {
                    old_ssum += s_ws_sum[m][w] * __expf(s_ws_max[m][w] - old_smax);
                }
            }
        }

        float ap_top4_exp = 0.0f;
        float best_ex_raw = -INFINITY;
        int32_t best_cand_r = (r_begin < V) ? r_begin : 0;
        float max_ex_scaled = -INFINITY;

        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            const int32_t cr = s_top4_row[m][kc];
            if (cr >= 0) {
                const float ap_s = s_top4_ap_raw[m][kc] * inv_t;
                if (isfinite(old_smax) && isfinite(ap_s)) {
                    ap_top4_exp += __expf(ap_s - old_smax);
                }
                const float ex_raw = s_top4_exact_raw[m][kc];
                const float ex_s = ex_raw * inv_t;
                if (ex_s > max_ex_scaled) max_ex_scaled = ex_s;
                if (ex_raw > best_ex_raw || (ex_raw == best_ex_raw && cr < best_cand_r)) {
                    best_ex_raw = ex_raw;
                    best_cand_r = cr;
                }
            }
        }

        const float new_smax = fmaxf(old_smax, max_ex_scaled);
        float new_ssum = 0.0f;
        if (isfinite(new_smax)) {
            const float rem_old = isfinite(old_smax) ? fmaxf(old_ssum - ap_top4_exp, 0.0f) : 0.0f;
            new_ssum = isfinite(old_smax) ? (rem_old * __expf(old_smax - new_smax)) : 0.0f;
            #pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                if (s_top4_row[m][kc] >= 0) {
                    const float ex_s = s_top4_exact_raw[m][kc] * inv_t;
                    if (isfinite(ex_s)) {
                        new_ssum += __expf(ex_s - new_smax);
                    }
                }
            }
        }

        const size_t out_off = static_cast<size_t>(m_off + m) * nblk + blk;
        blk_raw_max[out_off] = best_ex_raw;
        blk_best_id[out_off] = vocab_start + best_cand_r;
        blk_s_max[out_off] = new_smax;
        blk_s_sum[out_off] = new_ssum;
    }
}

struct DeviceMtpQ2Workspace {
    int device_idx = -1;
    torch::Tensor x_i8_u32;
    torch::Tensor x_scale;
    torch::Tensor inv_temp;

    void ensure(int dev) {
        if (device_idx == dev && x_i8_u32.defined()) {
            return;
        }
        cudaStream_t cur_st = c10::cuda::getCurrentCUDAStream(dev).stream();
        TORCH_CHECK(
            !is_stream_capturing(cur_st),
            "mtp_q2 workspace must be reserved before CUDA Graph capture"
        );
        const auto i32_opts = torch::TensorOptions().device(torch::kCUDA, dev).dtype(torch::kInt32);
        const auto f32_opts = torch::TensorOptions().device(torch::kCUDA, dev).dtype(torch::kFloat32);
        x_i8_u32 = torch::empty({kMtpQ2MaxTileM * (kLmScreenMaxK / 4)}, i32_opts);
        x_scale = torch::empty({kMtpQ2MaxTileM * (kLmScreenMaxK / 32)}, f32_opts);
        inv_temp = torch::empty({kMtpQ2MaxTileM}, f32_opts);
        device_idx = dev;
    }
};

DeviceMtpQ2Workspace& get_mtp_q2_workspace(int dev) {
    static std::mutex mu;
    static DeviceMtpQ2Workspace workspaces[16];
    TORCH_CHECK(dev >= 0 && dev < 16, "Unsupported CUDA device index: ", dev);
    DeviceMtpQ2Workspace& ws = workspaces[dev];
    if (ws.device_idx != dev || !ws.x_i8_u32.defined()) {
        std::lock_guard<std::mutex> lock(mu);
        ws.ensure(dev);
    }
    return ws;
}

torch::Tensor mtp_q2_build_draft_head_op(torch::Tensor weight_bf16) {
    TORCH_CHECK(weight_bf16.is_cuda() && weight_bf16.scalar_type() == torch::kBFloat16, "weight_bf16 must be CUDA bfloat16");
    TORCH_CHECK(weight_bf16.dim() == 2 && weight_bf16.is_contiguous(), "weight_bf16 must be contiguous 2D [V, K]");
    const int64_t V = weight_bf16.size(0);
    const int64_t K = weight_bf16.size(1);
    TORCH_CHECK(V > 0 && K >= 128 && K <= kLmScreenMaxK && (K % 128) == 0, "Unsupported draft lm_head shape [", V, ", ", K, "]");

    const int dev = weight_bf16.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    TORCH_CHECK(!is_stream_capturing(st), "mtp_q2_build_draft_head must run outside CUDA Graph capture");

    const auto L = MtpQ2DraftHeadLayout::compute(static_cast<size_t>(V), static_cast<size_t>(K));
    torch::Tensor buf = torch::empty(
        {static_cast<int64_t>(L.total_bytes)},
        torch::TensorOptions().device(torch::kCUDA, dev).dtype(torch::kUInt8)
    );
    uint8_t* base = buf.data_ptr<uint8_t>();
    sm121_mtp_q2_build_kernel<<<static_cast<uint32_t>(V), 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(weight_bf16.data_ptr()),
        base + L.off_q2,
        base + L.off_sc_e4m3,
        reinterpret_cast<float*>(base + L.off_row_scale),
        static_cast<int>(V),
        static_cast<int>(K)
    );
    (void)get_mtp_q2_workspace(dev);
    return buf;
}

void mtp_q2_draft_block_stats_op(
    torch::Tensor x_bf16,
    torch::Tensor weight_bf16,
    torch::Tensor q2_buf,
    torch::Tensor idx_mapping,
    torch::Tensor temperature,
    int64_t vocab_start,
    torch::Tensor blk_raw_max,
    torch::Tensor blk_best_id,
    torch::Tensor blk_s_max,
    torch::Tensor blk_s_sum
) {
    TORCH_CHECK(x_bf16.is_cuda() && weight_bf16.is_cuda() && q2_buf.is_cuda(), "mtp_q2 tensors must be on CUDA");
    TORCH_CHECK(x_bf16.scalar_type() == torch::kBFloat16 && weight_bf16.scalar_type() == torch::kBFloat16, "x and weight must be bfloat16");
    TORCH_CHECK(q2_buf.scalar_type() == torch::kUInt8 && q2_buf.is_contiguous(), "q2_buf must be contiguous uint8");
    TORCH_CHECK(x_bf16.dim() == 2 && x_bf16.stride(1) == 1 && weight_bf16.dim() == 2 && weight_bf16.is_contiguous(),
                "Expected 2D row-contiguous x_bf16 and contiguous 2D weight_bf16");
    TORCH_CHECK(blk_raw_max.is_cuda() && blk_raw_max.is_contiguous() && blk_raw_max.scalar_type() == torch::kFloat32, "blk_raw_max invalid");
    TORCH_CHECK(blk_best_id.is_cuda() && blk_best_id.is_contiguous() && blk_best_id.scalar_type() == torch::kInt32, "blk_best_id invalid");
    TORCH_CHECK(blk_s_max.is_cuda() && blk_s_max.is_contiguous() && blk_s_max.scalar_type() == torch::kFloat32, "blk_s_max invalid");
    TORCH_CHECK(blk_s_sum.is_cuda() && blk_s_sum.is_contiguous() && blk_s_sum.scalar_type() == torch::kFloat32, "blk_s_sum invalid");

    const int64_t M = x_bf16.size(0);
    const int64_t K = x_bf16.size(1);
    const int64_t V = weight_bf16.size(0);
    if (M == 0) return;
    TORCH_CHECK(weight_bf16.size(1) == K && K >= 128 && K <= kLmScreenMaxK && (K % 128) == 0, "Invalid K=", K);
    const int64_t nblk = (V + kMtpQ2BlockVocab - 1) / kMtpQ2BlockVocab;
    TORCH_CHECK(blk_raw_max.size(0) == M && blk_raw_max.size(1) == nblk, "blk_raw_max shape mismatch");
    TORCH_CHECK(blk_best_id.size(0) == M && blk_best_id.size(1) == nblk, "blk_best_id shape mismatch");
    TORCH_CHECK(blk_s_max.size(0) == M && blk_s_max.size(1) == nblk, "blk_s_max shape mismatch");
    TORCH_CHECK(blk_s_sum.size(0) == M && blk_s_sum.size(1) == nblk, "blk_s_sum shape mismatch");

    const auto L = MtpQ2DraftHeadLayout::compute(static_cast<size_t>(V), static_cast<size_t>(K));
    TORCH_CHECK(static_cast<size_t>(q2_buf.numel()) >= L.total_bytes, "q2_buf size mismatch");

    const int dev = x_bf16.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    DeviceMtpQ2Workspace& ws = get_mtp_q2_workspace(dev);

    const auto* x_ptr = reinterpret_cast<const uint16_t*>(x_bf16.data_ptr());
    const auto* w_ptr = reinterpret_cast<const uint16_t*>(weight_bf16.data_ptr());
    const uint8_t* q_base = q2_buf.data_ptr<uint8_t>();
    auto* xi8_ptr = reinterpret_cast<uint32_t*>(ws.x_i8_u32.data_ptr<int32_t>());
    auto* xsc_ptr = ws.x_scale.data_ptr<float>();
    auto* inv_t_ptr = ws.inv_temp.data_ptr<float>();

    const int64_t stride_x_m = x_bf16.stride(0);
    const bool idx_i64 = (idx_mapping.scalar_type() == torch::kInt64);
    const int max_states = static_cast<int>(temperature.size(0));
    const size_t row_smem = static_cast<size_t>(K >> 2) * sizeof(uint32_t) + static_cast<size_t>(K >> 5) * sizeof(float);

    // Keep per-CTA dynamic+static SMEM <= 48 KiB (2 CTAs/SM occupancy without opt-in attr):
    // K <= 4096 (K=3072 -> 27.0 KiB dyn + 2.9 KiB static = 29.9 KiB) runs TILE_M=8 in 1 pass!
    const int64_t step_tile_m = (K <= 4096) ? kMtpQ2MaxTileM : 4;
    for (int64_t m_off = 0; m_off < M; m_off += step_tile_m) {
        const int64_t cur_m = std::min<int64_t>(step_tile_m, M - m_off);
        sm121_mtp_q2_quant_x_kernel<<<static_cast<uint32_t>(cur_m), 256, 0, st>>>(
            x_ptr,
            stride_x_m,
            idx_mapping.data_ptr(),
            idx_i64,
            temperature.data_ptr<float>(),
            max_states,
            xi8_ptr,
            xsc_ptr,
            inv_t_ptr,
            static_cast<int>(m_off),
            static_cast<int>(cur_m),
            static_cast<int>(K)
        );

        auto launch_q2 = [&](auto tm_tag) {
            constexpr int kTM = decltype(tm_tag)::value;
            sm121_mtp_q2_fused_block_rescore_kernel<kTM><<<static_cast<uint32_t>(nblk), 256, static_cast<size_t>(kTM) * row_smem, st>>>(
                x_ptr,
                stride_x_m,
                w_ptr,
                q_base + L.off_q2,
                q_base + L.off_sc_e4m3,
                reinterpret_cast<const float*>(q_base + L.off_row_scale),
                xi8_ptr,
                xsc_ptr,
                inv_t_ptr,
                blk_raw_max.data_ptr<float>(),
                blk_best_id.data_ptr<int32_t>(),
                blk_s_max.data_ptr<float>(),
                blk_s_sum.data_ptr<float>(),
                static_cast<int>(m_off),
                static_cast<int>(cur_m),
                static_cast<int>(V),
                static_cast<int>(K),
                static_cast<int>(nblk),
                static_cast<int>(vocab_start)
            );
        };

        if (cur_m == 1) {
            launch_q2(std::integral_constant<int, 1>{});
        } else if (cur_m == 2) {
            launch_q2(std::integral_constant<int, 2>{});
        } else if (cur_m <= 4) {
            launch_q2(std::integral_constant<int, 4>{});
        } else {
            launch_q2(std::integral_constant<int, 8>{});
        }
    }
}

// ----------------------------------------------------------------------------
// 10B. Wave 4F-3: Zero-Host-Sync SafePrefixTopP + 32-Bit Radix/Gumbel Verifier
// ----------------------------------------------------------------------------

struct DeviceSafePrefixWorkspace {
    int device_idx = -1;
    int64_t cap_rows = 0;
    int64_t cap_reqs = 0;

    torch::Tensor any_tail;         // int32[1] (holds generation tag when Tier-2 needed)
    torch::Tensor req_tail_flag;    // int32[cap_reqs]
    torch::Tensor row_tail_flag;    // int32[cap_rows]
    torch::Tensor row_glob_max;     // float32[cap_rows]
    torch::Tensor row_z_total;      // float64[cap_rows]
    torch::Tensor row_minp_key;     // int32 (uint32 bitcast) [cap_rows]
    torch::Tensor row_topk_key;     // int32 [cap_rows]
    torch::Tensor row_topk_quota;   // int32 [cap_rows]
    torch::Tensor row_topp_key;     // int32 [cap_rows]
    torch::Tensor row_topp_quota;   // int32 [cap_rows]
    torch::Tensor row_z_keep;       // float64[cap_rows]
    torch::Tensor row_p_draft;      // float32[cap_rows]
    torch::Tensor row_prefix_hi;    // int32 [cap_rows]
    torch::Tensor row_k_rem;        // int32 [cap_rows]
    torch::Tensor row_mass_above;   // float64[cap_rows]
    torch::Tensor row_short_k;      // int32 [cap_rows]
    torch::Tensor row_short_p;      // int32 [cap_rows]
    torch::Tensor row_min_skey;     // int32 [cap_rows]
    torch::Tensor row_max_skey;     // int32 [cap_rows]

    // Wave 4G-1: Coherent Grace-Blackwell C2C pinned host-mapped generation flag + non-timing event
    // Eliminates both per-step cudaMemsetAsync AND 6x unconditional Tier-2 RoCE AllGathers when Tier-1 certifies.
    volatile uint32_t* host_any_tail = nullptr;
    uint32_t* dev_host_any_tail = nullptr;
    cudaEvent_t merge_done_event = nullptr;
    bool merge_event_recorded = false;
    bool last_launch_empty = true;
    uint32_t launch_gen = 0U;
    uint32_t last_tail_gen = 1U;
    int64_t tier1_fast_steps = 0;
    int64_t tier2_tail_steps = 0;

    void ensure(int dev, int64_t rows, int64_t reqs) {
        const int64_t req_r = std::max<int64_t>(rows, 256);
        const int64_t req_b = std::max<int64_t>(reqs, 128);
        if (device_idx == dev && req_r <= cap_rows && req_b <= cap_reqs && any_tail.defined()) {
            return;
        }
        cudaStream_t cur_st = c10::cuda::getCurrentCUDAStream(dev).stream();
        TORCH_CHECK(
            !is_stream_capturing(cur_st),
            "SafePrefixTopP workspace must be reserved outside CUDA Graph capture"
        );
        const auto i32_opts = torch::TensorOptions().device(torch::kCUDA, dev).dtype(torch::kInt32);
        const auto f32_opts = torch::TensorOptions().device(torch::kCUDA, dev).dtype(torch::kFloat32);
        const auto f64_opts = torch::TensorOptions().device(torch::kCUDA, dev).dtype(torch::kFloat64);

        const bool dev_changed = (device_idx != dev);
        if (dev_changed || !any_tail.defined()) {
            any_tail = torch::zeros({1}, i32_opts);
            launch_gen = 0U;
            last_tail_gen = 1U;
            last_launch_empty = true;
        }
        if (dev_changed && merge_done_event != nullptr) {
            (void)cudaEventDestroy(merge_done_event);
            merge_done_event = nullptr;
        }
        if (merge_done_event == nullptr) {
            TORCH_CHECK(cudaEventCreateWithFlags(&merge_done_event, cudaEventDisableTiming) == cudaSuccess, "safeprefix: cudaEventCreateWithFlags failed");
            merge_event_recorded = false;
        }
        if (dev_changed && host_any_tail != nullptr) {
            (void)cudaFreeHost(const_cast<uint32_t*>(host_any_tail));
            host_any_tail = nullptr;
            dev_host_any_tail = nullptr;
        }
        if (host_any_tail == nullptr) {
            void* h_raw = nullptr;
            if (cudaHostAlloc(&h_raw, 64, cudaHostAllocMapped) == cudaSuccess && h_raw != nullptr) {
                uint32_t* d_raw = nullptr;
                if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_raw), h_raw, 0) == cudaSuccess &&
                    d_raw != nullptr) {
                    host_any_tail = reinterpret_cast<volatile uint32_t*>(h_raw);
                    dev_host_any_tail = d_raw;
                    *host_any_tail = 0U;
                } else {
                    (void)cudaGetLastError();
                    (void)cudaFreeHost(h_raw);
                }
            } else {
                (void)cudaGetLastError();
            }
        } else if (dev_changed) {
            *host_any_tail = 0U;
        }

        req_tail_flag = torch::zeros({req_b}, i32_opts);
        row_tail_flag = torch::zeros({req_r}, i32_opts);
        row_glob_max = torch::empty({req_r}, f32_opts);
        row_z_total = torch::empty({req_r}, f64_opts);
        row_minp_key = torch::empty({req_r}, i32_opts);
        row_topk_key = torch::empty({req_r}, i32_opts);
        row_topk_quota = torch::empty({req_r}, i32_opts);
        row_topp_key = torch::empty({req_r}, i32_opts);
        row_topp_quota = torch::empty({req_r}, i32_opts);
        row_z_keep = torch::empty({req_r}, f64_opts);
        row_p_draft = torch::empty({req_r}, f32_opts);
        row_prefix_hi = torch::empty({req_r}, i32_opts);
        row_k_rem = torch::empty({req_r}, i32_opts);
        row_mass_above = torch::empty({req_r}, f64_opts);
        row_short_k = torch::empty({req_r}, i32_opts);
        row_short_p = torch::empty({req_r}, i32_opts);
        row_min_skey = torch::empty({req_r}, i32_opts);
        row_max_skey = torch::empty({req_r}, i32_opts);

        device_idx = dev;
        cap_rows = req_r;
        cap_reqs = req_b;
    }
};

DeviceSafePrefixWorkspace& get_safeprefix_workspace(int dev, int64_t rows, int64_t reqs) {
    static std::mutex mu;
    static DeviceSafePrefixWorkspace workspaces[16];
    TORCH_CHECK(dev >= 0 && dev < 16, "Unsupported CUDA device index: ", dev);
    DeviceSafePrefixWorkspace& ws = workspaces[dev];
    if (ws.device_idx != dev || rows > ws.cap_rows || reqs > ws.cap_reqs || !ws.any_tail.defined()) {
        std::lock_guard<std::mutex> lock(mu);
        ws.ensure(dev, rows, reqs);
    }
    return ws;
}

void safeprefix_reserve_workspace_op(int64_t max_rows, int64_t max_reqs, c10::Device device) {
    const int dev = device.has_index() ? device.index() : c10::cuda::current_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    (void)ensure_bf16_gemv_99k_smem(dev, st);
    (void)get_safeprefix_workspace(dev, max_rows, max_reqs);
}

bool safeprefix_need_tail_sync_op(c10::Device device) {
    const int dev = device.has_index() ? device.index() : c10::cuda::current_device();
    c10::cuda::CUDAGuard guard(dev);
    DeviceSafePrefixWorkspace& ws = get_safeprefix_workspace(dev, 1, 1);
    if (ws.last_launch_empty) {
        ++ws.tier1_fast_steps;
        return false;
    }
    bool need = false;
    if (ws.host_any_tail != nullptr && ws.dev_host_any_tail != nullptr) {
        if (ws.merge_event_recorded && ws.merge_done_event != nullptr) {
            TORCH_CHECK(cudaEventSynchronize(ws.merge_done_event) == cudaSuccess, "safeprefix: cudaEventSynchronize failed");
            ws.merge_event_recorded = false;
        } else {
            cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
            TORCH_CHECK(cudaStreamSynchronize(st) == cudaSuccess, "safeprefix: cudaStreamSynchronize failed");
        }
        const uint32_t obs = __atomic_load_n(
            const_cast<const uint32_t*>(ws.host_any_tail), __ATOMIC_ACQUIRE
        );
        need = (obs == ws.last_tail_gen);
    } else {
        cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
        int32_t h_val = 0;
        TORCH_CHECK(
            cudaMemcpyAsync(&h_val, ws.any_tail.data_ptr(), sizeof(int32_t), cudaMemcpyDeviceToHost, st) == cudaSuccess,
            "safeprefix: cudaMemcpyAsync(any_tail) failed"
        );
        TORCH_CHECK(cudaStreamSynchronize(st) == cudaSuccess, "safeprefix: cudaStreamSynchronize failed");
        need = (static_cast<uint32_t>(h_val) == ws.last_tail_gen);
    }
    if (need) {
        ++ws.tier2_tail_steps;
    } else {
        ++ws.tier1_fast_steps;
    }
    return need;
}

std::tuple<int64_t, int64_t> safeprefix_sync_stats_op(c10::Device device, bool reset) {
    const int dev = device.has_index() ? device.index() : c10::cuda::current_device();
    c10::cuda::CUDAGuard guard(dev);
    DeviceSafePrefixWorkspace& ws = get_safeprefix_workspace(dev, 1, 1);
    const int64_t fast_s = ws.tier1_fast_steps;
    const int64_t tail_s = ws.tier2_tail_steps;
    if (reset) {
        ws.tier1_fast_steps = 0;
        ws.tier2_tail_steps = 0;
    }
    return std::make_tuple(fast_s, tail_s);
}

torch::Tensor safeprefix_workspace_row_p_draft_op(int64_t num_rows, c10::Device device) {
    const int dev = device.has_index() ? device.index() : c10::cuda::current_device();
    c10::cuda::CUDAGuard guard(dev);
    DeviceSafePrefixWorkspace& ws = get_safeprefix_workspace(dev, std::max<int64_t>(num_rows, 1), 1);
    return ws.row_p_draft.narrow(0, 0, num_rows).unsqueeze(0);
}

template <typename LogitT>
__global__ void __launch_bounds__(512, 2) sm121_safeprefix_topp_pack_kernel(
    uint32_t* __restrict__ packed_out,  // [1, M, 520] uint32 words (backed by float32 tensor)
    const LogitT* __restrict__ local_logits,
    int64_t logits_stride,
    const void* __restrict__ draft_ptr,
    bool draft_i64,
    bool has_draft,
    const void* __restrict__ exp_idx_ptr,
    bool exp_idx_i64,
    const float* __restrict__ temperature,
    int max_states,
    int vocab_start,
    int local_vocab
) {
    __shared__ float s_wmax[16];
    __shared__ double s_wz[16];
    __shared__ uint32_t s_wcnt[16];
    __shared__ uint32_t s_wb63_cnt[16];
    __shared__ uint32_t s_wb63_max[16];
    __shared__ uint32_t s_hist[64];
    __shared__ uint32_t s_bin_max[64];
    __shared__ uint32_t s_cand_key[1024];
    __shared__ uint32_t s_cand_id[1024];
    __shared__ float s_lmax;
    __shared__ int s_collect_end;
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_uncoll_max;

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t state = m5_read_any_int(exp_idx_ptr, exp_idx_i64, row);
    const float raw_t = (state >= 0 && state < max_states) ? temperature[state] : 1.0f;
    const float inv_t = (raw_t > 0.0f) ? (1.0f / raw_t) : 1.0f;
    const LogitT* row_ptr = local_logits + static_cast<int64_t>(row) * logits_stride;

    // Pass 1: exact shard maximum
    float t_max = -INFINITY;
    for (int col = tid; col < local_vocab; col += 512) {
        const float sv = m5_load_logit_f32(row_ptr, col) * inv_t;
        if (!isnan(sv) && sv > t_max) t_max = sv;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFU, t_max, off);
        if (o > t_max) t_max = o;
    }
    if (lane == 0) s_wmax[warp] = t_max;
    if (tid < 64) {
        s_hist[tid] = 0U;
        s_bin_max[tid] = 0U;
    }
    __syncthreads();

    if (tid == 0) {
        float lm = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            if (s_wmax[w] > lm) lm = s_wmax[w];
        }
        s_lmax = lm;
    }
    __syncthreads();

    uint32_t* out_words = packed_out + static_cast<int64_t>(row) * kSafePrefixPacketWords;
    const float lmax = s_lmax;

    if (!isfinite(lmax)) {
        if (tid == 0) {
            uint32_t owns = 0U;
            float d_sc = -INFINITY;
            if (has_draft) {
                const int64_t dtok = m5_read_any_int(draft_ptr, draft_i64, row);
                if (dtok >= vocab_start && dtok < vocab_start + local_vocab) {
                    owns = 1U;
                    d_sc = m5_load_logit_f32(row_ptr, dtok - vocab_start) * inv_t;
                }
            }
            out_words[0] = __float_as_uint(lmax);
            out_words[1] = 0U;
            out_words[2] = 0U;
            out_words[3] = 0U;
            out_words[4] = owns;
            out_words[5] = __float_as_uint(d_sc);
            out_words[6] = __float_as_uint(-INFINITY);
            out_words[7] = 0U;
        }
        for (int i = tid; i < kSafePrefixShardK; i += 512) {
            out_words[kSafePrefixHeaderWords + 2 * i + 0] = __float_as_uint(-INFINITY);
            out_words[kSafePrefixHeaderWords + 2 * i + 1] = 0xFFFFFFFFU;
        }
        return;
    }

    // Pass 2: FP64 z_local + 64-bin distance histogram (bin 63 reduced in registers: 0 tail contention!)
    double t_z = 0.0;
    uint32_t t_cnt = 0U;
    uint32_t t_b63_cnt = 0U;
    uint32_t t_b63_max = 0U;

    for (int col = tid; col < local_vocab; col += 512) {
        const float sv = m5_load_logit_f32(row_ptr, col) * inv_t;
        if (!isnan(sv) && sv > -INFINITY) {
            ++t_cnt;
            t_z += exp(static_cast<double>(sv - lmax));
            const uint32_t key = m5_f32_to_ord_u32(sv);
            int b = static_cast<int>((lmax - sv) * 4.0f);
            if (b < 0) b = 0;
            if (b >= 63) {
                ++t_b63_cnt;
                if (key > t_b63_max) t_b63_max = key;
            } else {
                atomicAdd(&s_hist[b], 1U);
                atomicMax(&s_bin_max[b], key);
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        t_z += __shfl_xor_sync(0xFFFFFFFFU, t_z, off);
        t_cnt += __shfl_xor_sync(0xFFFFFFFFU, t_cnt, off);
        t_b63_cnt += __shfl_xor_sync(0xFFFFFFFFU, t_b63_cnt, off);
        const uint32_t om = __shfl_xor_sync(0xFFFFFFFFU, t_b63_max, off);
        if (om > t_b63_max) t_b63_max = om;
    }
    if (lane == 0) {
        s_wz[warp] = t_z;
        s_wcnt[warp] = t_cnt;
        s_wb63_cnt[warp] = t_b63_cnt;
        s_wb63_max[warp] = t_b63_max;
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t b63_c = 0U;
        uint32_t b63_m = 0U;
        double z_tot = 0.0;
        uint32_t c_tot = 0U;
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            z_tot += s_wz[w];
            c_tot += s_wcnt[w];
            b63_c += s_wb63_cnt[w];
            if (s_wb63_max[w] > b63_m) b63_m = s_wb63_max[w];
        }
        s_hist[63] = b63_c;
        s_bin_max[63] = b63_m;

        int cut_bin = 63;
        uint32_t cum = 0U;
        for (int b = 0; b < 64; ++b) {
            if (cum + s_hist[b] >= static_cast<uint32_t>(kSafePrefixShardK)) {
                cut_bin = b;
                break;
            }
            cum += s_hist[b];
        }
        const int collect_end = (cum + s_hist[cut_bin] <= 1024U) ? (cut_bin + 1) : cut_bin;
        uint32_t uncoll_max = 0U;
        for (int b = collect_end; b < 64; ++b) {
            if (s_bin_max[b] > uncoll_max) uncoll_max = s_bin_max[b];
        }
        s_collect_end = collect_end;
        s_uncoll_max = uncoll_max;
        s_cand_cnt = 0U;

        uint32_t owns = 0U;
        float d_sc = -INFINITY;
        if (has_draft) {
            const int64_t dtok = m5_read_any_int(draft_ptr, draft_i64, row);
            if (dtok >= vocab_start && dtok < vocab_start + local_vocab) {
                owns = 1U;
                d_sc = m5_load_logit_f32(row_ptr, dtok - vocab_start) * inv_t;
            }
        }
        uint64_t z_bits = 0ULL;
        memcpy(&z_bits, &z_tot, sizeof(uint64_t));
        out_words[0] = __float_as_uint(lmax);
        out_words[1] = static_cast<uint32_t>(z_bits & 0xFFFFFFFFULL);
        out_words[2] = static_cast<uint32_t>(z_bits >> 32);
        out_words[3] = c_tot;
        out_words[4] = owns;
        out_words[5] = __float_as_uint(d_sc);
    }
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        s_cand_key[tid + p * 512] = 0U;
        s_cand_id[tid + p * 512] = 0xFFFFFFFFU;
    }
    __syncthreads();

    // Pass 3: Collect <= 1024 top candidates from bins < collect_end & sort in SMEM
    const int collect_end = s_collect_end;
    if (collect_end > 0) {
        for (int col = tid; col < local_vocab; col += 512) {
            const float sv = m5_load_logit_f32(row_ptr, col) * inv_t;
            if (!isnan(sv) && sv > -INFINITY) {
                int b = static_cast<int>((lmax - sv) * 4.0f);
                if (b < 0) b = 0;
                if (b > 63) b = 63;
                if (b < collect_end) {
                    const uint32_t pos = atomicAdd(&s_cand_cnt, 1U);
                    if (pos < 1024U) {
                        s_cand_key[pos] = m5_f32_to_ord_u32(sv);
                        s_cand_id[pos] = static_cast<uint32_t>(vocab_start + col);
                    }
                }
            }
        }
    }
    __syncthreads();

    m5_bitonic_sort_desc_smem<1024, 512>(s_cand_key, s_cand_id, tid);

    if (tid == 0) {
        const uint32_t raw_cnt = (s_cand_cnt < 1024U) ? s_cand_cnt : 1024U;
        const uint32_t n_pack = (raw_cnt < static_cast<uint32_t>(kSafePrefixShardK))
            ? raw_cnt
            : static_cast<uint32_t>(kSafePrefixShardK);
        uint32_t umax = s_uncoll_max;
        if (raw_cnt > static_cast<uint32_t>(kSafePrefixShardK) &&
            s_cand_key[kSafePrefixShardK] > umax) {
            umax = s_cand_key[kSafePrefixShardK];
        }
        out_words[6] = __float_as_uint(m5_ord_u32_to_f32(umax));
        out_words[7] = n_pack;
    }
    if (tid < kSafePrefixShardK) {
        const uint32_t k = s_cand_key[tid];
        const uint32_t gid = s_cand_id[tid];
        out_words[kSafePrefixHeaderWords + 2 * tid + 0] =
            (k > 0U && gid != 0xFFFFFFFFU) ? __float_as_uint(m5_ord_u32_to_f32(k)) : __float_as_uint(-INFINITY);
        out_words[kSafePrefixHeaderWords + 2 * tid + 1] =
            (k > 0U && gid != 0xFFFFFFFFU) ? gid : 0xFFFFFFFFU;
    }
}

__global__ void __launch_bounds__(256, 2) sm121_safeprefix_topp_verify_merge_kernel(
    void* __restrict__ sampled_out,
    bool sampled_i64,
    int64_t sampled_stride,
    int32_t* __restrict__ num_sampled_out,
    int32_t* __restrict__ d_any_tail,
    uint32_t* __restrict__ d_host_any_tail,
    uint32_t tail_gen,
    int32_t* __restrict__ d_req_tail_flag,
    int32_t* __restrict__ d_row_tail_flag,
    float* __restrict__ d_row_glob_max,
    double* __restrict__ d_row_z_total,
    int32_t* __restrict__ d_row_minp_key,
    int32_t* __restrict__ d_row_topk_key,
    int32_t* __restrict__ d_row_topk_quota,
    int32_t* __restrict__ d_row_topp_key,
    int32_t* __restrict__ d_row_topp_quota,
    double* __restrict__ d_row_z_keep,
    float* __restrict__ d_row_p_draft,
    const uint32_t* __restrict__ gathered_packed,  // [tp_size, M, 520]
    int total_rows,
    int tp_size,
    const void* __restrict__ draft_ptr,
    bool draft_i64,
    bool has_draft,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ pos_ptr,
    bool pos_i64,
    const void* __restrict__ idx_mapping_ptr,
    bool idx_i64,
    const int32_t* __restrict__ dead_row_cut,
    const float* __restrict__ temperature,
    const float* __restrict__ top_p_arr,
    const void* __restrict__ top_k_ptr,
    bool topk_i64,
    const float* __restrict__ min_p_arr,
    const int64_t* __restrict__ seeds,
    const uint8_t* __restrict__ stoch_has_q,
    const int32_t* __restrict__ stoch_draft_tok,
    const float* __restrict__ stoch_q_drawn,
    const int32_t* __restrict__ stoch_q_ids,
    const float* __restrict__ stoch_q_probs,
    int max_states,
    int max_spec_steps,
    int vocab_size
) {
    __shared__ uint32_t s_mkey[512];
    __shared__ uint32_t s_mid[512];
    __shared__ float s_prob[512];
    __shared__ double s_rw[512];
    __shared__ int32_t s_qid[kStochMtpTopK];
    __shared__ float s_qprob[kStochMtpTopK];
    __shared__ float s_step_p[32];
    __shared__ int32_t s_step_dtok[32];
    __shared__ int s_n_keep;
    __shared__ int s_row_ok;
    __shared__ float s_p_draft;
    __shared__ int s_acc;
    __shared__ int s_rej_step;
    __shared__ int s_need_tail;

    const int req = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    const int row_start = cu_num_logits[req];
    const int row_end = cu_num_logits[req + 1];
    const int n_rows = row_end - row_start;
    if (n_rows <= 0) {
        if (tid == 0) {
            m5_write_any_int(sampled_out, sampled_i64, req * sampled_stride, 0);
            num_sampled_out[req] = 0;
            d_req_tail_flag[req] = 0;
        }
        return;
    }

    const int64_t state = m5_read_any_int(idx_mapping_ptr, idx_i64, req);
    const bool valid_state = (state >= 0 && state < max_states);
    const float temp = valid_state ? temperature[state] : 1.0f;
    const bool is_greedy_req = (temp <= 0.0f);
    const float top_p = is_greedy_req ? 1.0f : (valid_state ? top_p_arr[state] : 1.0f);
    const int64_t tk_raw = is_greedy_req ? 1 : (valid_state ? m5_read_any_int(top_k_ptr, topk_i64, state) : vocab_size);
    const int top_k = (tk_raw > 0 && tk_raw < vocab_size) ? static_cast<int>(tk_raw) : vocab_size;
    const float min_p = is_greedy_req ? 0.0f : (valid_state ? min_p_arr[state] : 0.0f);
    const uint64_t seed = valid_state ? static_cast<uint64_t>(seeds[state]) : 0ULL;

    int max_drafts = has_draft ? (n_rows - 1) : 0;
    if (max_drafts > 31) max_drafts = 31;
    if (dead_row_cut != nullptr) {
        const int cut = dead_row_cut[req];
        if (cut < max_drafts) max_drafts = (cut > 0) ? cut : 0;
    }
    int n_live_drafts = 0;
    for (int s = 0; s < max_drafts; ++s) {
        const int64_t dt = m5_read_any_int(draft_ptr, draft_i64, row_start + s);
        if (dt < 0) break;
        if (tid == 0) s_step_dtok[s] = static_cast<int32_t>(dt);
        ++n_live_drafts;
    }
    if (tid == 0) {
        s_need_tail = 0;
        for (int r = row_start; r < row_end; ++r) d_row_tail_flag[r] = 0;
    }
    __syncthreads();

    // Helper lambda: reconstruct certified top-n_keep distribution for g_row
    auto build_row_dist = [&](int g_row, int32_t draft_tok) -> bool {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int slot = tid + p * 256;
            const int r = slot / kSafePrefixShardK;
            const int j = slot % kSafePrefixShardK;
            if (r < tp_size) {
                const uint32_t* pkt =
                    gathered_packed + (static_cast<int64_t>(r) * total_rows + g_row) * kSafePrefixPacketWords;
                const uint32_t n_pack = pkt[7];
                if (static_cast<uint32_t>(j) < n_pack) {
                    const float val = __uint_as_float(pkt[kSafePrefixHeaderWords + 2 * j + 0]);
                    const uint32_t gid = pkt[kSafePrefixHeaderWords + 2 * j + 1];
                    s_mkey[slot] = m5_f32_to_ord_u32(val);
                    s_mid[slot] = gid;
                } else {
                    s_mkey[slot] = 0U;
                    s_mid[slot] = 0xFFFFFFFFU;
                }
            } else {
                s_mkey[slot] = 0U;
                s_mid[slot] = 0xFFFFFFFFU;
            }
        }
        __syncthreads();

        m5_bitonic_sort_desc_smem<512, 256>(s_mkey, s_mid, tid);

        if (tid == 0) {
            float glob_max = -INFINITY;
            float u_star = -INFINITY;
            uint32_t tot_finite = 0U;
            uint32_t total_packed = 0U;
            float draft_sc = -INFINITY;

            for (int r = 0; r < tp_size; ++r) {
                const uint32_t* pkt =
                    gathered_packed + (static_cast<int64_t>(r) * total_rows + g_row) * kSafePrefixPacketWords;
                const float lmax = __uint_as_float(pkt[0]);
                const float umax = __uint_as_float(pkt[6]);
                if (lmax > glob_max) glob_max = lmax;
                if (umax > u_star) u_star = umax;
                tot_finite += pkt[3];
                total_packed += pkt[7];
                if (pkt[4] & 1U) draft_sc = __uint_as_float(pkt[5]);
            }

            double Z_total = 0.0;
            if (isfinite(glob_max)) {
                for (int r = 0; r < tp_size; ++r) {
                    const uint32_t* pkt =
                        gathered_packed + (static_cast<int64_t>(r) * total_rows + g_row) * kSafePrefixPacketWords;
                    const float lmax = __uint_as_float(pkt[0]);
                    if (isfinite(lmax)) {
                        const uint64_t z_bits =
                            static_cast<uint64_t>(pkt[1]) | (static_cast<uint64_t>(pkt[2]) << 32);
                        double zl = 0.0;
                        memcpy(&zl, &z_bits, sizeof(double));
                        Z_total += zl * exp(static_cast<double>(lmax - glob_max));
                    }
                }
            }

            d_row_glob_max[g_row] = glob_max;
            d_row_z_total[g_row] = Z_total;
            const uint32_t minp_key = (min_p > 0.0f && isfinite(glob_max))
                ? m5_f32_to_ord_u32(glob_max + logf(min_p))
                : (m5_f32_to_ord_u32(-INFINITY) + 1U);
            d_row_minp_key[g_row] = static_cast<int32_t>(minp_key);
            d_row_topk_key[g_row] = static_cast<int32_t>(minp_key);
            d_row_topk_quota[g_row] = INT32_MAX;
            d_row_topp_key[g_row] = static_cast<int32_t>(minp_key);
            d_row_topp_quota[g_row] = INT32_MAX;
            d_row_z_keep[g_row] = Z_total;
            d_row_p_draft[g_row] = (isfinite(draft_sc) && isfinite(glob_max) && Z_total > 0.0)
                ? static_cast<float>(exp(static_cast<double>(draft_sc - glob_max)) / Z_total)
                : 0.0f;

            bool ok = isfinite(glob_max) && (tot_finite > 0U) && (Z_total > 0.0) && (tp_size <= 2);
            int m_safe = 0;
            const uint32_t u_star_key = m5_f32_to_ord_u32(u_star);
            const int max_merged = static_cast<int>(total_packed < 512U ? total_packed : 512U);
            if (ok) {
                if (!isfinite(u_star)) {
                    m_safe = max_merged;
                } else {
                    while (m_safe < max_merged && s_mkey[m_safe] > u_star_key) ++m_safe;
                }
                if (m_safe <= 0) ok = false;
            }

            const bool has_k = (top_k > 0 && top_k < vocab_size);
            if (ok && min_p > 0.0f && !has_k && isfinite(u_star) && u_star_key >= minp_key) {
                ok = false;
            }
            if (ok && has_k && top_k > m_safe && tot_finite > static_cast<uint32_t>(top_k)) {
                ok = false;
            }

            int m_live = m_safe;
            if (ok && min_p > 0.0f) {
                int cnt = 0;
                while (cnt < m_live && s_mkey[cnt] >= minp_key) ++cnt;
                if (cnt == 0) cnt = 1;
                if (isfinite(u_star) && cnt == m_safe && u_star_key >= minp_key) ok = false;
                m_live = cnt;
            }
            if (ok && has_k && top_k < m_live) {
                m_live = top_k;
            }

            double Z_base = Z_total;
            if (ok && (min_p > 0.0f || has_k)) {
                Z_base = 0.0;
                for (int i = 0; i < m_live; ++i) {
                    Z_base += exp(static_cast<double>(m5_ord_u32_to_f32(s_mkey[i]) - glob_max));
                }
            }

            int n_keep = m_live;
            if (ok) {
                if (top_p < 1.0f) {
                    double cum = 0.0;
                    const double target = static_cast<double>(top_p) * Z_base;
                    bool reached = false;
                    for (int i = 0; i < m_live; ++i) {
                        cum += exp(static_cast<double>(m5_ord_u32_to_f32(s_mkey[i]) - glob_max));
                        if (cum >= target) {
                            n_keep = i + 1;
                            reached = true;
                            break;
                        }
                    }
                    if (!reached && isfinite(u_star)) ok = false;
                } else if (!has_k && min_p <= 0.0f && isfinite(u_star)) {
                    ok = false;  // Pure temperature over > m_safe tokens -> Tier-2 Gumbel!
                }
            }

            if (ok) {
                double Z_keep = 0.0;
                for (int i = 0; i < n_keep; ++i) {
                    Z_keep += exp(static_cast<double>(m5_ord_u32_to_f32(s_mkey[i]) - glob_max));
                }
                float pd = 0.0f;
                for (int i = 0; i < n_keep; ++i) {
                    const float pi = static_cast<float>(
                        exp(static_cast<double>(m5_ord_u32_to_f32(s_mkey[i]) - glob_max)) / Z_keep
                    );
                    s_prob[i] = pi;
                    if (draft_tok >= 0 && s_mid[i] == static_cast<uint32_t>(draft_tok)) {
                        pd = pi;
                    }
                }
                s_n_keep = n_keep;
                s_p_draft = pd;
                s_row_ok = 1;
            } else {
                s_row_ok = 0;
            }
        }
        __syncthreads();
        return s_row_ok != 0;
    };

    auto step_is_stoch = [&](int s) -> bool {
        if (!valid_state || stoch_has_q == nullptr || s < 0 || s >= max_spec_steps) return false;
        const int64_t off = state * max_spec_steps + s;
        return (stoch_has_q[off] != 0U) && (stoch_draft_tok[off] == s_step_dtok[s]);
    };

    bool any_stoch = false;
    for (int s = 0; s < n_live_drafts; ++s) {
        if (step_is_stoch(s)) {
            any_stoch = true;
            break;
        }
    }

    if (any_stoch || n_live_drafts == 0) {
        // Leviathan exact verification (or 1-token sampling when n_live_drafts == 0)
        if (tid == 0) {
            s_acc = 0;
            s_rej_step = -1;
        }
        __syncthreads();

        for (int s = 0; s < n_live_drafts; ++s) {
            const int g_row = row_start + s;
            if (!build_row_dist(g_row, s_step_dtok[s])) {
                if (tid == 0) s_need_tail = 1;
                __syncthreads();
                break;
            }
            if (tid == 0) {
                const uint64_t p_u64 = static_cast<uint64_t>(m5_read_any_int(pos_ptr, pos_i64, g_row));
                const double u = m5_uniform_f64(seed, 0x9E3779B97F4A7C15ULL ^ (s + 1), p_u64);
                const bool is_st = step_is_stoch(s);
                const double q_d = is_st
                    ? static_cast<double>(stoch_q_drawn[state * max_spec_steps + s])
                    : 1.0;
                if (u * q_d <= static_cast<double>(s_p_draft)) {
                    m5_write_any_int(sampled_out, sampled_i64, req * sampled_stride + s, s_step_dtok[s]);
                    s_acc = s + 1;
                } else {
                    s_rej_step = s;
                }
            }
            __syncthreads();
            if (s_rej_step >= 0) break;
        }

        if (s_need_tail == 0) {
            const int term_rel = s_acc;
            const int term_row = row_start + term_rel;
            if (s_rej_step < 0) {
                // Bonus / 1-token row needs its own target distribution
                if (!build_row_dist(term_row, -1)) {
                    if (tid == 0) s_need_tail = 1;
                }
            }
            __syncthreads();

            if (s_need_tail == 0) {
                const int rej_s = s_rej_step;
                const bool rej_stoch = (rej_s >= 0) && step_is_stoch(rej_s);
                if (rej_stoch && tid < kStochMtpTopK) {
                    const int64_t q_base = (state * max_spec_steps + rej_s) * kStochMtpTopK;
                    s_qid[tid] = stoch_q_ids[q_base + tid];
                    s_qprob[tid] = stoch_q_probs[q_base + tid];
                }
                __syncthreads();

                const int nk = s_n_keep;
                for (int i = tid; i < nk; i += 256) {
                    double q_i = 0.0;
                    if (rej_s >= 0) {
                        const int32_t cid = static_cast<int32_t>(s_mid[i]);
                        if (rej_stoch) {
                            #pragma unroll
                            for (int j = 0; j < kStochMtpTopK; ++j) {
                                if (s_qid[j] == cid) {
                                    q_i = static_cast<double>(s_qprob[j]);
                                    break;
                                }
                            }
                        } else if (cid == s_step_dtok[rej_s]) {
                            q_i = 1.0;
                        }
                    }
                    s_rw[i] = fmax(0.0, static_cast<double>(s_prob[i]) - q_i);
                }
                __syncthreads();

                if (tid == 0) {
                    double r_sum = 0.0;
                    int best_i = 0;
                    double best_w = -1.0;
                    for (int i = 0; i < nk; ++i) {
                        r_sum += s_rw[i];
                        if (s_rw[i] > best_w) {
                            best_w = s_rw[i];
                            best_i = i;
                        }
                    }
                    int picked = best_i;
                    if (r_sum > 0.0) {
                        const uint64_t p_u64 = static_cast<uint64_t>(
                            m5_read_any_int(pos_ptr, pos_i64, term_row)
                        );
                        const double u_res = m5_uniform_f64(
                            seed, 0xBF58476D1CE4E5B9ULL ^ (term_rel + 1), p_u64
                        );
                        double cdf = 0.0;
                        for (int i = 0; i < nk; ++i) {
                            cdf += s_rw[i];
                            if (u_res * r_sum <= cdf && s_rw[i] > 0.0) {
                                picked = i;
                                break;
                            }
                        }
                    }
                    m5_write_any_int(
                        sampled_out, sampled_i64, req * sampled_stride + term_rel,
                        static_cast<int64_t>(s_mid[picked])
                    );
                    num_sampled_out[req] = term_rel + 1;
                    d_req_tail_flag[req] = 0;
                }
                return;
            }
        }
    } else {
        // Pure deterministic one-hot block (e.g. CopyDrafter streak or STOCH=0): Sun et al. Block Verification!
        for (int s = 0; s < n_live_drafts; ++s) {
            if (!build_row_dist(row_start + s, s_step_dtok[s])) {
                if (tid == 0) s_need_tail = 1;
                __syncthreads();
                break;
            }
            if (tid == 0) s_step_p[s] = s_p_draft;
            __syncthreads();
        }

        if (s_need_tail == 0) {
            if (tid == 0) {
                int acc = 0;
                double lp_cum = 0.0;
                for (int s = 0; s < n_live_drafts; ++s) {
                    const double ps = static_cast<double>(s_step_p[s]);
                    const double lp_s = (ps > 0.0) ? log(ps) : -INFINITY;
                    lp_cum = fmin(0.0, lp_cum + lp_s);
                    double th = 0.0;
                    if (!isfinite(lp_cum)) {
                        th = 0.0;
                    } else if (s + 1 < n_live_drafts) {
                        const double p_nxt = static_cast<double>(s_step_p[s + 1]);
                        const double lp_nxt = (p_nxt > 0.0) ? log(p_nxt) : -INFINITY;
                        const double denom = isfinite(lp_nxt) ? (-expm1(lp_cum + lp_nxt)) : 1.0;
                        const double resid = isfinite(lp_nxt) ? (exp(lp_cum) * (-expm1(lp_nxt))) : exp(lp_cum);
                        th = (denom > 0.0) ? (resid / denom) : 1.0;
                    } else {
                        th = exp(lp_cum);
                    }
                    const uint64_t p_u64 = static_cast<uint64_t>(
                        m5_read_any_int(pos_ptr, pos_i64, row_start + s)
                    );
                    const double u = m5_uniform_f64(seed, 0x9E3779B97F4A7C15ULL ^ (s + 1), p_u64);
                    if (u <= th) {
                        acc = s + 1;
                    }
                }
                for (int s = 0; s < acc; ++s) {
                    m5_write_any_int(sampled_out, sampled_i64, req * sampled_stride + s, s_step_dtok[s]);
                }
                s_acc = acc;
                s_rej_step = (acc < n_live_drafts) ? acc : -1;
            }
            __syncthreads();

            const int term_rel = s_acc;
            const int term_row = row_start + term_rel;
            const int32_t rej_tok = (s_rej_step >= 0) ? s_step_dtok[s_rej_step] : -1;
            if (!build_row_dist(term_row, rej_tok)) {
                if (tid == 0) s_need_tail = 1;
            }
            __syncthreads();

            if (s_need_tail == 0) {
                if (tid == 0) {
                    const int nk = s_n_keep;
                    double r_sum = 0.0;
                    int best_i = 0;
                    double best_w = -1.0;
                    for (int i = 0; i < nk; ++i) {
                        const double w = (rej_tok >= 0 && static_cast<int32_t>(s_mid[i]) == rej_tok)
                            ? 0.0
                            : static_cast<double>(s_prob[i]);
                        s_rw[i] = w;
                        r_sum += w;
                        if (w > best_w) {
                            best_w = w;
                            best_i = i;
                        }
                    }
                    int picked = best_i;
                    if (r_sum > 0.0) {
                        const uint64_t p_u64 = static_cast<uint64_t>(
                            m5_read_any_int(pos_ptr, pos_i64, term_row)
                        );
                        const double u_res = m5_uniform_f64(
                            seed, 0xBF58476D1CE4E5B9ULL ^ (term_rel + 1), p_u64
                        );
                        double cdf = 0.0;
                        for (int i = 0; i < nk; ++i) {
                            cdf += s_rw[i];
                            if (u_res * r_sum <= cdf && s_rw[i] > 0.0) {
                                picked = i;
                                break;
                            }
                        }
                    }
                    m5_write_any_int(
                        sampled_out, sampled_i64, req * sampled_stride + term_rel,
                        static_cast<int64_t>(s_mid[picked])
                    );
                    num_sampled_out[req] = term_rel + 1;
                    d_req_tail_flag[req] = 0;
                }
                return;
            }
        }
    }

    // Mark request and its live rows [row_start, row_start + n_live_drafts] for Tier-2 exact tail!
    if (tid == 0) {
        d_req_tail_flag[req] = 1;
        for (int s = 0; s <= n_live_drafts; ++s) {
            const int gr = row_start + s;
            // Ensure glob_max and z_total are populated for every live row of this request
            float gmax = -INFINITY;
            float d_sc = -INFINITY;
            for (int r = 0; r < tp_size; ++r) {
                const uint32_t* pkt =
                    gathered_packed + (static_cast<int64_t>(r) * total_rows + gr) * kSafePrefixPacketWords;
                const float lm = __uint_as_float(pkt[0]);
                if (lm > gmax) gmax = lm;
                if (pkt[4] & 1U) d_sc = __uint_as_float(pkt[5]);
            }
            double zt = 0.0;
            if (isfinite(gmax)) {
                for (int r = 0; r < tp_size; ++r) {
                    const uint32_t* pkt =
                        gathered_packed + (static_cast<int64_t>(r) * total_rows + gr) * kSafePrefixPacketWords;
                    const float lm = __uint_as_float(pkt[0]);
                    if (isfinite(lm)) {
                        const uint64_t zb =
                            static_cast<uint64_t>(pkt[1]) | (static_cast<uint64_t>(pkt[2]) << 32);
                        double zl = 0.0;
                        memcpy(&zl, &zb, sizeof(double));
                        zt += zl * exp(static_cast<double>(lm - gmax));
                    }
                }
            }
            const uint32_t mpk = (min_p > 0.0f && isfinite(gmax))
                ? m5_f32_to_ord_u32(gmax + logf(min_p))
                : (m5_f32_to_ord_u32(-INFINITY) + 1U);
            d_row_tail_flag[gr] = 1;
            d_row_glob_max[gr] = gmax;
            d_row_z_total[gr] = zt;
            d_row_minp_key[gr] = static_cast<int32_t>(mpk);
            d_row_topk_key[gr] = static_cast<int32_t>(mpk);
            d_row_topk_quota[gr] = INT32_MAX;
            d_row_topp_key[gr] = static_cast<int32_t>(mpk);
            d_row_topp_quota[gr] = INT32_MAX;
            d_row_z_keep[gr] = zt;
            d_row_p_draft[gr] = (isfinite(d_sc) && isfinite(gmax) && zt > 0.0)
                ? static_cast<float>(exp(static_cast<double>(d_sc - gmax)) / zt)
                : 0.0f;
        }
        atomicExch(reinterpret_cast<uint32_t*>(d_any_tail), tail_gen);
        if (d_host_any_tail != nullptr) {
            __threadfence_system();
            atomicExch(d_host_any_tail, tail_gen);
            __threadfence_system();
        }
    }
}

// Tier-2 GPU-predicated 4-round 8-bit byte-radix histogram kernel (1-instruction exit when d_any_tail == 0!)
template <typename LogitT>
__global__ void __launch_bounds__(256, 4) sm121_safeprefix_tail_radix_hist_kernel(
    uint32_t* __restrict__ hist_out,  // [1, M, 772]
    const int32_t* __restrict__ d_any_tail,
    uint32_t expected_tail_gen,
    const int32_t* __restrict__ d_row_tail_flag,
    const float* __restrict__ d_row_glob_max,
    const int32_t* __restrict__ d_row_minp_key,
    const int32_t* __restrict__ d_row_topk_key,
    const int32_t* __restrict__ d_row_topk_quota,
    int32_t* __restrict__ d_row_prefix_hi,
    int32_t* __restrict__ d_row_k_rem,
    double* __restrict__ d_row_mass_above,
    int32_t* __restrict__ d_row_short_k,
    int32_t* __restrict__ d_row_short_p,
    const LogitT* __restrict__ local_logits,
    int64_t logits_stride,
    const void* __restrict__ draft_ptr,
    bool draft_i64,
    bool has_draft,
    const void* __restrict__ exp_idx_ptr,
    bool exp_idx_i64,
    const float* __restrict__ temperature,
    const void* __restrict__ top_k_ptr,
    bool topk_i64,
    int max_states,
    int vocab_start,
    int local_vocab,
    int vocab_size,
    int pass_kind,  // 0 = Pass K (top_k), 1 = Pass P (top_p)
    int round_idx   // 0..3
) {
    if (static_cast<uint32_t>(d_any_tail[0]) != expected_tail_gen) return;

    __shared__ uint32_t s_cnt[256];
    __shared__ unsigned long long s_mass_bits[256];
    __shared__ uint32_t s_wtie[8];
    __shared__ uint32_t s_k_tie_total;
    __shared__ uint32_t s_min_key;
    __shared__ uint32_t s_max_key;

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    uint32_t* out_w = hist_out + static_cast<int64_t>(row) * kSafePrefixRadixWords;

    if (d_row_tail_flag[row] == 0) {
        for (int i = tid; i < kSafePrefixRadixWords; i += 256) out_w[i] = 0U;
        return;
    }

    const int64_t state = m5_read_any_int(exp_idx_ptr, exp_idx_i64, row);
    const bool valid_state = (state >= 0 && state < max_states);
    const int64_t tk_raw = valid_state ? m5_read_any_int(top_k_ptr, topk_i64, state) : vocab_size;
    const int top_k = (tk_raw > 0 && tk_raw < vocab_size) ? static_cast<int>(tk_raw) : vocab_size;
    const bool has_k = (top_k > 0 && top_k < vocab_size);

    if (round_idx == 0 && tid == 0) {
        d_row_prefix_hi[row] = 0;
        d_row_mass_above[row] = 0.0;
        if (pass_kind == 0) {
            d_row_k_rem[row] = top_k;
            d_row_short_k[row] = has_k ? 0 : 1;
        } else {
            d_row_short_p[row] = 0;
        }
    }
    s_cnt[tid] = 0U;
    s_mass_bits[tid] = __double_as_longlong(0.0);
    if (tid == 0) {
        s_k_tie_total = 0U;
        s_min_key = 0xFFFFFFFFU;
        s_max_key = 0U;
    }
    __syncthreads();

    if ((pass_kind == 0 && d_row_short_k[row] != 0) ||
        (pass_kind == 1 && d_row_short_p[row] != 0)) {
        for (int i = tid; i < kSafePrefixRadixWords; i += 256) out_w[i] = 0U;
        return;
    }

    const float raw_t = valid_state ? temperature[state] : 1.0f;
    const float inv_t = (raw_t > 0.0f) ? (1.0f / raw_t) : 1.0f;
    const float gmax = d_row_glob_max[row];
    const uint32_t minp_key = static_cast<uint32_t>(d_row_minp_key[row]);
    const uint32_t topk_key = static_cast<uint32_t>(d_row_topk_key[row]);
    const uint32_t topk_quota = static_cast<uint32_t>(d_row_topk_quota[row]);
    const uint32_t prefix_hi = static_cast<uint32_t>(d_row_prefix_hi[row]);
    const int shift = 24 - 8 * round_idx;
    const uint32_t mask_hi = (round_idx == 0) ? 0U : (~((1U << (shift + 8)) - 1U));
    const LogitT* row_ptr = local_logits + static_cast<int64_t>(row) * logits_stride;

    // Atomic FP64 add helper in SMEM
    auto smem_atomic_add_f64 = [](unsigned long long* addr, double val) {
        unsigned long long old = *addr;
        unsigned long long assumed;
        do {
            assumed = old;
            old = atomicCAS(
                addr, assumed,
                __double_as_longlong(val + __longlong_as_double(assumed))
            );
        } while (assumed != old);
    };

    // Note: in Pass P when has_k is true and key == topk_key, column-order tie rank within topk_key is needed!
    // Process tiles of 256 columns in strict ascending order so warp/CTA prefix preserves exact column order!
    for (int base_col = 0; base_col < local_vocab; base_col += 256) {
        const int col = base_col + tid;
        bool valid_col = (col < local_vocab);
        float sv = -INFINITY;
        uint32_t key = 0U;
        if (valid_col) {
            sv = m5_load_logit_f32(row_ptr, col) * inv_t;
            if (!isnan(sv) && sv > -INFINITY) {
                key = m5_f32_to_ord_u32(sv);
                if (key < minp_key) valid_col = false;
            } else {
                valid_col = false;
            }
        }

        if (pass_kind == 1 && has_k) {
            const bool is_ktie = valid_col && (key == topk_key);
            if (valid_col && key < topk_key) valid_col = false;
            // Exact column-order rank among is_ktie across the 256 threads in this tile!
            const uint32_t warp_mask = __ballot_sync(0xFFFFFFFFU, is_ktie);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            if (lane == 0) s_wtie[warp] = static_cast<uint32_t>(__popc(warp_mask));
            __syncthreads();
            uint32_t prior_warps = 0U;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) prior_warps += s_wtie[w];
            }
            const uint32_t my_rank =
                s_k_tie_total + prior_warps + static_cast<uint32_t>(__popc(warp_mask & ((1U << lane) - 1U)));
            if (is_ktie && my_rank >= topk_quota) valid_col = false;
            __syncthreads();
            if (tid == 0) {
                uint32_t tile_tot = 0U;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tile_tot += s_wtie[w];
                s_k_tie_total += tile_tot;
            }
            __syncthreads();
        }

        if (valid_col) {
            if (pass_kind == 1 && round_idx == 0) {
                atomicMin(&s_min_key, key);
                atomicMax(&s_max_key, key);
            }
            if (round_idx == 0 || ((key & mask_hi) == (prefix_hi & mask_hi))) {
                const uint32_t b = (key >> shift) & 0xFFU;
                atomicAdd(&s_cnt[b], 1U);
                const double w = isfinite(gmax) ? exp(static_cast<double>(sv - gmax)) : 1.0;
                smem_atomic_add_f64(&s_mass_bits[b], w);
            }
        }
    }
    __syncthreads();

    out_w[3 * tid + 0] = s_cnt[tid];
    const uint64_t mb = static_cast<uint64_t>(s_mass_bits[tid]);
    out_w[3 * tid + 1] = static_cast<uint32_t>(mb & 0xFFFFFFFFULL);
    out_w[3 * tid + 2] = static_cast<uint32_t>(mb >> 32);

    if (tid == 0) {
        out_w[768] = s_min_key;
        out_w[769] = s_max_key;
        uint32_t owns_d = 0U;
        uint32_t d_key = 0U;
        if (has_draft && pass_kind == 1 && round_idx == 3) {
            const int64_t dtok = m5_read_any_int(draft_ptr, draft_i64, row);
            if (dtok >= vocab_start && dtok < vocab_start + local_vocab) {
                const float dsv = m5_load_logit_f32(row_ptr, dtok - vocab_start) * inv_t;
                if (!isnan(dsv) && dsv > -INFINITY) {
                    owns_d = 1U;
                    d_key = m5_f32_to_ord_u32(dsv);
                }
            }
        }
        out_w[770] = owns_d;
        out_w[771] = d_key;
    }
}

__global__ void __launch_bounds__(32, 4) sm121_safeprefix_tail_radix_update_kernel(
    const uint32_t* __restrict__ gathered_hist,  // [tp_size, M, 772]
    const int32_t* __restrict__ d_any_tail,
    uint32_t expected_tail_gen,
    const int32_t* __restrict__ d_row_tail_flag,
    const float* __restrict__ d_row_glob_max,
    double* __restrict__ d_row_z_total,
    int32_t* __restrict__ d_row_topk_key,
    int32_t* __restrict__ d_row_topk_quota,
    int32_t* __restrict__ d_row_topp_key,
    int32_t* __restrict__ d_row_topp_quota,
    double* __restrict__ d_row_z_keep,
    int32_t* __restrict__ d_row_prefix_hi,
    int32_t* __restrict__ d_row_k_rem,
    double* __restrict__ d_row_mass_above,
    int32_t* __restrict__ d_row_short_k,
    int32_t* __restrict__ d_row_short_p,
    const void* __restrict__ exp_idx_ptr,
    bool exp_idx_i64,
    const float* __restrict__ top_p_arr,
    const void* __restrict__ top_k_ptr,
    bool topk_i64,
    const float* __restrict__ min_p_arr,
    int max_states,
    int total_rows,
    int tp_size,
    int my_tp_rank,
    int vocab_size,
    int pass_kind,
    int round_idx
) {
    if (static_cast<uint32_t>(d_any_tail[0]) != expected_tail_gen) return;
    const int row = static_cast<int>(blockIdx.x);
    if (threadIdx.x != 0 || d_row_tail_flag[row] == 0) return;

    if ((pass_kind == 0 && d_row_short_k[row] != 0) ||
        (pass_kind == 1 && d_row_short_p[row] != 0)) {
        return;
    }

    const int64_t state = m5_read_any_int(exp_idx_ptr, exp_idx_i64, row);
    const bool valid_state = (state >= 0 && state < max_states);
    const float top_p = valid_state ? top_p_arr[state] : 1.0f;
    const int64_t tk_raw = valid_state ? m5_read_any_int(top_k_ptr, topk_i64, state) : vocab_size;
    const int top_k = (tk_raw > 0 && tk_raw < vocab_size) ? static_cast<int>(tk_raw) : vocab_size;
    const bool has_k = (top_k > 0 && top_k < vocab_size);
    const float min_p = valid_state ? min_p_arr[state] : 0.0f;
    const float gmax = d_row_glob_max[row];
    const int shift = 24 - 8 * round_idx;

    auto read_bin = [&](int r, int b, uint32_t& c_out, double& m_out) {
        const uint32_t* rw =
            gathered_hist + (static_cast<int64_t>(r) * total_rows + row) * kSafePrefixRadixWords;
        c_out = rw[3 * b + 0];
        const uint64_t mb =
            static_cast<uint64_t>(rw[3 * b + 1]) | (static_cast<uint64_t>(rw[3 * b + 2]) << 32);
        memcpy(&m_out, &mb, sizeof(double));
    };

    if (pass_kind == 0) {
        if (round_idx == 0) {
            uint32_t tot_surv = 0U;
            double tot_m = 0.0;
            for (int b = 0; b < 256; ++b) {
                for (int r = 0; r < tp_size; ++r) {
                    uint32_t cb = 0U;
                    double mb = 0.0;
                    read_bin(r, b, cb, mb);
                    tot_surv += cb;
                    tot_m += mb;
                }
            }
            if (tot_surv <= static_cast<uint32_t>(d_row_k_rem[row])) {
                d_row_z_keep[row] = tot_m;
                d_row_z_total[row] = tot_m;
                d_row_short_k[row] = 1;
                return;
            }
        }

        uint32_t k_rem = static_cast<uint32_t>(d_row_k_rem[row]);
        double mass_above = d_row_mass_above[row];
        int b_star = 0;
        for (int b = 255; b >= 0; --b) {
            uint32_t c_tot = 0U;
            double m_tot = 0.0;
            for (int r = 0; r < tp_size; ++r) {
                uint32_t cb = 0U;
                double mb = 0.0;
                read_bin(r, b, cb, mb);
                c_tot += cb;
                m_tot += mb;
            }
            if (c_tot >= k_rem) {
                b_star = b;
                break;
            }
            k_rem -= c_tot;
            mass_above += m_tot;
        }
        const uint32_t new_pref =
            static_cast<uint32_t>(d_row_prefix_hi[row]) | (static_cast<uint32_t>(b_star) << shift);
        d_row_prefix_hi[row] = static_cast<int32_t>(new_pref);
        d_row_k_rem[row] = static_cast<int32_t>(k_rem);
        d_row_mass_above[row] = mass_above;

        if (round_idx == 3) {
            const double w_tie = isfinite(gmax)
                ? exp(static_cast<double>(m5_ord_u32_to_f32(new_pref) - gmax))
                : 1.0;
            const double z_k = mass_above + static_cast<double>(k_rem) * w_tie;
            uint32_t before = 0U;
            uint32_t my_cnt = 0U;
            for (int r = 0; r < tp_size; ++r) {
                uint32_t cb = 0U;
                double mb = 0.0;
                read_bin(r, b_star, cb, mb);
                if (r < my_tp_rank) before += cb;
                if (r == my_tp_rank) my_cnt = cb;
            }
            const uint32_t my_q = (k_rem > before) ? (my_cnt < (k_rem - before) ? my_cnt : (k_rem - before)) : 0U;
            d_row_topk_key[row] = static_cast<int32_t>(new_pref);
            d_row_topk_quota[row] = static_cast<int32_t>(my_q);
            d_row_topp_key[row] = static_cast<int32_t>(new_pref);
            d_row_topp_quota[row] = static_cast<int32_t>(my_q);
            d_row_z_keep[row] = z_k;
            d_row_z_total[row] = z_k;
        }
    } else {
        // Pass P (top_p)
        if (round_idx == 0) {
            uint32_t glob_min_k = 0xFFFFFFFFU;
            uint32_t glob_max_k = 0U;
            double z_surv = 0.0;
            for (int r = 0; r < tp_size; ++r) {
                const uint32_t* rw =
                    gathered_hist + (static_cast<int64_t>(r) * total_rows + row) * kSafePrefixRadixWords;
                if (rw[768] < glob_min_k) glob_min_k = rw[768];
                if (rw[769] > glob_max_k) glob_max_k = rw[769];
                for (int b = 0; b < 256; ++b) {
                    uint32_t cb = 0U;
                    double mb = 0.0;
                    read_bin(r, b, cb, mb);
                    z_surv += mb;
                }
            }
            if ((min_p > 0.0f && !has_k) || !has_k) {
                d_row_z_total[row] = z_surv;
            }
            if (top_p >= 1.0f || (glob_min_k == glob_max_k && !has_k)) {
                d_row_z_keep[row] = d_row_z_total[row];
                d_row_short_p[row] = 1;
                return;
            }
        }

        const double Z_base = d_row_z_total[row];
        const double M_target = static_cast<double>(top_p) * Z_base;
        double mass_above = d_row_mass_above[row];
        int b_star = -1;
        int lowest_nonempty = 0;
        for (int b = 255; b >= 0; --b) {
            uint32_t c_tot = 0U;
            double m_tot = 0.0;
            for (int r = 0; r < tp_size; ++r) {
                uint32_t cb = 0U;
                double mb = 0.0;
                read_bin(r, b, cb, mb);
                c_tot += cb;
                m_tot += mb;
            }
            if (c_tot > 0U) lowest_nonempty = b;
            if (c_tot > 0U && mass_above + m_tot >= M_target) {
                b_star = b;
                break;
            }
            mass_above += m_tot;
        }
        if (b_star < 0) {
            b_star = lowest_nonempty;
            double m_low = 0.0;
            for (int r = 0; r < tp_size; ++r) {
                uint32_t cb = 0U;
                double mb = 0.0;
                read_bin(r, b_star, cb, mb);
                m_low += mb;
            }
            mass_above -= m_low;
        }

        const uint32_t new_pref =
            static_cast<uint32_t>(d_row_prefix_hi[row]) | (static_cast<uint32_t>(b_star) << shift);
        d_row_prefix_hi[row] = static_cast<int32_t>(new_pref);
        d_row_mass_above[row] = mass_above;

        if (round_idx == 3) {
            uint32_t tot_cnt = 0U;
            uint32_t before = 0U;
            uint32_t my_cnt = 0U;
            for (int r = 0; r < tp_size; ++r) {
                uint32_t cb = 0U;
                double mb = 0.0;
                read_bin(r, b_star, cb, mb);
                tot_cnt += cb;
                if (r < my_tp_rank) before += cb;
                if (r == my_tp_rank) my_cnt = cb;
            }
            const double rem_mass = fmax(0.0, M_target - mass_above);
            const double w_tie = isfinite(gmax)
                ? exp(static_cast<double>(m5_ord_u32_to_f32(new_pref) - gmax))
                : 1.0;
            uint32_t tie_keep = tot_cnt;
            if (w_tie > 0.0 && tot_cnt > 1U) {
                const double raw_q = ceil(rem_mass / w_tie - 1e-12);
                const uint32_t q = (raw_q <= 1.0) ? 1U : static_cast<uint32_t>(raw_q);
                tie_keep = (q < tot_cnt) ? (q > 1U ? q : 1U) : tot_cnt;
            }
            const uint32_t my_q = (tie_keep > before)
                ? (my_cnt < (tie_keep - before) ? my_cnt : (tie_keep - before))
                : 0U;
            d_row_topp_key[row] = static_cast<int32_t>(new_pref);
            d_row_topp_quota[row] = static_cast<int32_t>(my_q);
            d_row_z_keep[row] = mass_above + static_cast<double>(tie_keep) * w_tie;
        }
    }
}

// Compute exact local draft probability after Pass K + Pass P (1 float per row, AllReduced/AllGathered if TP > 1)
template <typename LogitT>
__global__ void __launch_bounds__(256, 4) sm121_safeprefix_tail_draft_prob_kernel(
    float* __restrict__ draft_p_local,  // [1, M]
    const int32_t* __restrict__ d_any_tail,
    uint32_t expected_tail_gen,
    const int32_t* __restrict__ d_row_tail_flag,
    const float* __restrict__ d_row_glob_max,
    const int32_t* __restrict__ d_row_minp_key,
    const int32_t* __restrict__ d_row_topk_key,
    const int32_t* __restrict__ d_row_topk_quota,
    const int32_t* __restrict__ d_row_topp_key,
    const int32_t* __restrict__ d_row_topp_quota,
    const double* __restrict__ d_row_z_keep,
    const LogitT* __restrict__ local_logits,
    int64_t logits_stride,
    const void* __restrict__ draft_ptr,
    bool draft_i64,
    bool has_draft,
    const void* __restrict__ exp_idx_ptr,
    bool exp_idx_i64,
    const float* __restrict__ temperature,
    const void* __restrict__ top_k_ptr,
    bool topk_i64,
    int max_states,
    int vocab_start,
    int local_vocab,
    int vocab_size
) {
    if (static_cast<uint32_t>(d_any_tail[0]) != expected_tail_gen) return;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (d_row_tail_flag[row] == 0 || !has_draft) {
        if (tid == 0) draft_p_local[row] = 0.0f;
        return;
    }
    const int64_t dtok = m5_read_any_int(draft_ptr, draft_i64, row);
    if (dtok < vocab_start || dtok >= vocab_start + local_vocab) {
        if (tid == 0) draft_p_local[row] = 0.0f;
        return;
    }
    const int lcol = static_cast<int>(dtok - vocab_start);
    const int64_t state = m5_read_any_int(exp_idx_ptr, exp_idx_i64, row);
    const bool valid_state = (state >= 0 && state < max_states);
    const float raw_t = valid_state ? temperature[state] : 1.0f;
    const float inv_t = (raw_t > 0.0f) ? (1.0f / raw_t) : 1.0f;
    const int64_t tk_raw = valid_state ? m5_read_any_int(top_k_ptr, topk_i64, state) : vocab_size;
    const bool has_k = (tk_raw > 0 && tk_raw < vocab_size);

    const LogitT* row_ptr = local_logits + static_cast<int64_t>(row) * logits_stride;
    const float d_sv = m5_load_logit_f32(row_ptr, lcol) * inv_t;
    const uint32_t minp_key = static_cast<uint32_t>(d_row_minp_key[row]);
    const uint32_t topk_key = static_cast<uint32_t>(d_row_topk_key[row]);
    const uint32_t topk_quota = static_cast<uint32_t>(d_row_topk_quota[row]);
    const uint32_t topp_key = static_cast<uint32_t>(d_row_topp_key[row]);
    const uint32_t topp_quota = static_cast<uint32_t>(d_row_topp_quota[row]);
    const float gmax = d_row_glob_max[row];
    const double z_keep = d_row_z_keep[row];

    if (isnan(d_sv) || d_sv <= -INFINITY || z_keep <= 0.0) {
        if (tid == 0) draft_p_local[row] = 0.0f;
        return;
    }
    const uint32_t d_key = m5_f32_to_ord_u32(d_sv);
    if (d_key < minp_key || (has_k && d_key < topk_key) || d_key < topp_key) {
        if (tid == 0) draft_p_local[row] = 0.0f;
        return;
    }

    // Count exact number of columns < lcol tying topk_key and topp_key!
    __shared__ uint32_t s_cnt_k;
    __shared__ uint32_t s_cnt_p;
    if (tid == 0) {
        s_cnt_k = 0U;
        s_cnt_p = 0U;
    }
    __syncthreads();

    uint32_t tk_c = 0U;
    uint32_t tp_c = 0U;
    for (int col = tid; col < lcol; col += 256) {
        const float sv = m5_load_logit_f32(row_ptr, col) * inv_t;
        if (!isnan(sv) && sv > -INFINITY) {
            const uint32_t k = m5_f32_to_ord_u32(sv);
            if (k == topk_key) ++tk_c;
            if (k == topp_key) ++tp_c;
        }
    }
    if (tk_c > 0U) atomicAdd(&s_cnt_k, tk_c);
    if (tp_c > 0U) atomicAdd(&s_cnt_p, tp_c);
    __syncthreads();

    if (tid == 0) {
        bool kept = true;
        if (has_k && d_key == topk_key && s_cnt_k >= topk_quota) kept = false;
        // Note: if topk_key > topp_key, all key == topp_key are < topk_key (already excluded above);
        // if topk_key == topp_key, surviving top_k columns before lcol are min(s_cnt_k, topk_quota) == s_cnt_p!
        if (kept && d_key == topp_key && s_cnt_p >= topp_quota) kept = false;
        draft_p_local[row] = kept
            ? static_cast<float>(exp(static_cast<double>(d_sv - gmax)) / z_keep)
            : 0.0f;
    }
}

template <typename LogitT>
__global__ void __launch_bounds__(256, 2) sm121_safeprefix_tail_verify_gumbel_kernel(
    void* __restrict__ sampled_out,
    bool sampled_i64,
    int64_t sampled_stride,
    int32_t* __restrict__ num_sampled_out,
    float* __restrict__ gumbel_pair_out,  // [1, num_reqs, 4] -> 16B PACK_BYTES aligned (score_lo, score_hi, id_u32, pad0)
    const int32_t* __restrict__ d_any_tail,
    uint32_t expected_tail_gen,
    const int32_t* __restrict__ d_req_tail_flag,
    const float* __restrict__ gathered_draft_p,  // [tp_size, draft_p_stride] (16B PACK_BYTES aligned)
    const float* __restrict__ d_row_glob_max,
    const int32_t* __restrict__ d_row_minp_key,
    const int32_t* __restrict__ d_row_topk_key,
    const int32_t* __restrict__ d_row_topk_quota,
    const int32_t* __restrict__ d_row_topp_key,
    const int32_t* __restrict__ d_row_topp_quota,
    const double* __restrict__ d_row_z_keep,
    const LogitT* __restrict__ local_logits,
    int64_t logits_stride,
    const void* __restrict__ draft_ptr,
    bool draft_i64,
    bool has_draft,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ pos_ptr,
    bool pos_i64,
    const void* __restrict__ idx_mapping_ptr,
    bool idx_i64,
    const int32_t* __restrict__ dead_row_cut,
    const float* __restrict__ temperature,
    const void* __restrict__ top_k_ptr,
    bool topk_i64,
    const int64_t* __restrict__ seeds,
    const uint8_t* __restrict__ stoch_has_q,
    const int32_t* __restrict__ stoch_draft_tok,
    const float* __restrict__ stoch_q_drawn,
    const int32_t* __restrict__ stoch_q_ids,
    const float* __restrict__ stoch_q_probs,
    int max_states,
    int max_spec_steps,
    int draft_p_stride,
    int tp_size,
    int vocab_start,
    int local_vocab,
    int vocab_size
) {
    const int req = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    float* g_out = gumbel_pair_out + req * 4;

    if (static_cast<uint32_t>(d_any_tail[0]) != expected_tail_gen || d_req_tail_flag[req] == 0) {
        if (tid == 0) {
            uint64_t neg_inf_bits = 0ULL;
            const double neg_inf = -INFINITY;
            memcpy(&neg_inf_bits, &neg_inf, sizeof(uint64_t));
            g_out[0] = __uint_as_float(static_cast<uint32_t>(neg_inf_bits & 0xFFFFFFFFULL));
            g_out[1] = __uint_as_float(static_cast<uint32_t>(neg_inf_bits >> 32));
            g_out[2] = __uint_as_float(0xFFFFFFFFU);
            g_out[3] = 0.0f;
        }
        return;
    }

    __shared__ int32_t s_dtok[32];
    __shared__ float s_p[32];
    __shared__ int32_t s_qid[kStochMtpTopK];
    __shared__ float s_qprob[kStochMtpTopK];
    __shared__ int s_acc;
    __shared__ int s_rej_step;
    __shared__ uint32_t s_k_tie_tot;
    __shared__ uint32_t s_p_tie_tot;
    __shared__ uint32_t s_wtie_k[8];
    __shared__ uint32_t s_wtie_p[8];
    __shared__ double s_wbest_score[8];
    __shared__ uint32_t s_wbest_id[8];

    const int row_start = cu_num_logits[req];
    const int row_end = cu_num_logits[req + 1];
    const int n_rows = row_end - row_start;
    const int64_t state = m5_read_any_int(idx_mapping_ptr, idx_i64, req);
    const bool valid_state = (state >= 0 && state < max_states);
    const float raw_t = valid_state ? temperature[state] : 1.0f;
    const float inv_t = (raw_t > 0.0f) ? (1.0f / raw_t) : 1.0f;
    const int64_t tk_raw = valid_state ? m5_read_any_int(top_k_ptr, topk_i64, state) : vocab_size;
    const bool has_k = (tk_raw > 0 && tk_raw < vocab_size);
    const uint64_t seed = valid_state ? static_cast<uint64_t>(seeds[state]) : 0ULL;

    int max_drafts = has_draft ? (n_rows - 1) : 0;
    if (max_drafts > 31) max_drafts = 31;
    if (dead_row_cut != nullptr) {
        const int cut = dead_row_cut[req];
        if (cut < max_drafts) max_drafts = (cut > 0) ? cut : 0;
    }
    int n_live_drafts = 0;
    for (int s = 0; s < max_drafts; ++s) {
        const int64_t dt = m5_read_any_int(draft_ptr, draft_i64, row_start + s);
        if (dt < 0) break;
        if (tid == 0) {
            s_dtok[s] = static_cast<int32_t>(dt);
            float pd = 0.0f;
            for (int r = 0; r < tp_size; ++r) {
                pd += gathered_draft_p[static_cast<int64_t>(r) * draft_p_stride + row_start + s];
            }
            s_p[s] = pd;
        }
        ++n_live_drafts;
    }
    __syncthreads();

    auto step_is_stoch = [&](int s) -> bool {
        if (!valid_state || stoch_has_q == nullptr || s < 0 || s >= max_spec_steps) return false;
        const int64_t off = state * max_spec_steps + s;
        return (stoch_has_q[off] != 0U) && (stoch_draft_tok[off] == s_dtok[s]);
    };

    if (tid == 0) {
        bool any_stoch = false;
        for (int s = 0; s < n_live_drafts; ++s) {
            if (step_is_stoch(s)) {
                any_stoch = true;
                break;
            }
        }
        int acc = 0;
        int rej_s = -1;
        if (any_stoch || n_live_drafts == 0) {
            for (int s = 0; s < n_live_drafts; ++s) {
                const uint64_t p_u64 = static_cast<uint64_t>(
                    m5_read_any_int(pos_ptr, pos_i64, row_start + s)
                );
                const double u = m5_uniform_f64(seed, 0x9E3779B97F4A7C15ULL ^ (s + 1), p_u64);
                const double q_d = step_is_stoch(s)
                    ? static_cast<double>(stoch_q_drawn[state * max_spec_steps + s])
                    : 1.0;
                if (u * q_d <= static_cast<double>(s_p[s])) {
                    m5_write_any_int(sampled_out, sampled_i64, req * sampled_stride + s, s_dtok[s]);
                    acc = s + 1;
                } else {
                    rej_s = s;
                    break;
                }
            }
        } else {
            double lp_cum = 0.0;
            for (int s = 0; s < n_live_drafts; ++s) {
                const double ps = static_cast<double>(s_p[s]);
                const double lp_s = (ps > 0.0) ? log(ps) : -INFINITY;
                lp_cum = fmin(0.0, lp_cum + lp_s);
                double th = 0.0;
                if (!isfinite(lp_cum)) {
                    th = 0.0;
                } else if (s + 1 < n_live_drafts) {
                    const double p_nxt = static_cast<double>(s_p[s + 1]);
                    const double lp_nxt = (p_nxt > 0.0) ? log(p_nxt) : -INFINITY;
                    const double denom = isfinite(lp_nxt) ? (-expm1(lp_cum + lp_nxt)) : 1.0;
                    const double resid = isfinite(lp_nxt) ? (exp(lp_cum) * (-expm1(lp_nxt))) : exp(lp_cum);
                    th = (denom > 0.0) ? (resid / denom) : 1.0;
                } else {
                    th = exp(lp_cum);
                }
                const uint64_t p_u64 = static_cast<uint64_t>(
                    m5_read_any_int(pos_ptr, pos_i64, row_start + s)
                );
                const double u = m5_uniform_f64(seed, 0x9E3779B97F4A7C15ULL ^ (s + 1), p_u64);
                if (u <= th) acc = s + 1;
            }
            for (int s = 0; s < acc; ++s) {
                m5_write_any_int(sampled_out, sampled_i64, req * sampled_stride + s, s_dtok[s]);
            }
            rej_s = (acc < n_live_drafts) ? acc : -1;
        }
        num_sampled_out[req] = acc + 1;
        s_acc = acc;
        s_rej_step = rej_s;
        s_k_tie_tot = 0U;
        s_p_tie_tot = 0U;
    }
    __syncthreads();

    const int term_rel = s_acc;
    const int term_row = row_start + term_rel;
    const int rej_s = s_rej_step;
    const bool rej_stoch = (rej_s >= 0) && step_is_stoch(rej_s);
    if (rej_stoch && tid < kStochMtpTopK) {
        const int64_t q_base = (state * max_spec_steps + rej_s) * kStochMtpTopK;
        s_qid[tid] = stoch_q_ids[q_base + tid];
        s_qprob[tid] = stoch_q_probs[q_base + tid];
    }
    __syncthreads();

    const float gmax = d_row_glob_max[term_row];
    const uint32_t minp_key = static_cast<uint32_t>(d_row_minp_key[term_row]);
    const uint32_t topk_key = static_cast<uint32_t>(d_row_topk_key[term_row]);
    const uint32_t topk_quota = static_cast<uint32_t>(d_row_topk_quota[term_row]);
    const uint32_t topp_key = static_cast<uint32_t>(d_row_topp_key[term_row]);
    const uint32_t topp_quota = static_cast<uint32_t>(d_row_topp_quota[term_row]);
    const double z_keep = d_row_z_keep[term_row];
    const uint64_t pos_u64 = static_cast<uint64_t>(m5_read_any_int(pos_ptr, pos_i64, term_row));
    const LogitT* term_ptr = local_logits + static_cast<int64_t>(term_row) * logits_stride;

    double best_score = -INFINITY;
    uint32_t best_gid = 0xFFFFFFFFU;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int base_col = 0; base_col < local_vocab; base_col += 256) {
        const int col = base_col + tid;
        bool surv = (col < local_vocab) && (z_keep > 0.0);
        float sv = -INFINITY;
        uint32_t key = 0U;
        if (surv) {
            sv = m5_load_logit_f32(term_ptr, col) * inv_t;
            if (!isnan(sv) && sv > -INFINITY) {
                key = m5_f32_to_ord_u32(sv);
                if (key < minp_key) surv = false;
            } else {
                surv = false;
            }
        }

        if (has_k) {
            const bool is_kt = surv && (key == topk_key);
            if (surv && key < topk_key) surv = false;
            const uint32_t wm = __ballot_sync(0xFFFFFFFFU, is_kt);
            if (lane == 0) s_wtie_k[warp] = static_cast<uint32_t>(__popc(wm));
            __syncthreads();
            uint32_t pw = 0U;
            #pragma unroll
            for (int w = 0; w < 8; ++w) if (w < warp) pw += s_wtie_k[w];
            const uint32_t mr = s_k_tie_tot + pw + static_cast<uint32_t>(__popc(wm & ((1U << lane) - 1U)));
            if (is_kt && mr >= topk_quota) surv = false;
            __syncthreads();
            if (tid == 0) {
                uint32_t tt = 0U;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tt += s_wtie_k[w];
                s_k_tie_tot += tt;
            }
            __syncthreads();
        }

        {
            const bool is_pt = surv && (key == topp_key);
            if (surv && key < topp_key) surv = false;
            const uint32_t wm = __ballot_sync(0xFFFFFFFFU, is_pt);
            if (lane == 0) s_wtie_p[warp] = static_cast<uint32_t>(__popc(wm));
            __syncthreads();
            uint32_t pw = 0U;
            #pragma unroll
            for (int w = 0; w < 8; ++w) if (w < warp) pw += s_wtie_p[w];
            const uint32_t mr = s_p_tie_tot + pw + static_cast<uint32_t>(__popc(wm & ((1U << lane) - 1U)));
            if (is_pt && mr >= topp_quota) surv = false;
            __syncthreads();
            if (tid == 0) {
                uint32_t tt = 0U;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tt += s_wtie_p[w];
                s_p_tie_tot += tt;
            }
            __syncthreads();
        }

        if (surv) {
            const uint32_t gid = static_cast<uint32_t>(vocab_start + col);
            const double p_v = isfinite(gmax)
                ? (exp(static_cast<double>(sv - gmax)) / z_keep)
                : (1.0 / z_keep);
            double q_v = 0.0;
            if (rej_s >= 0) {
                if (rej_stoch) {
                    #pragma unroll
                    for (int j = 0; j < kStochMtpTopK; ++j) {
                        if (s_qid[j] == static_cast<int32_t>(gid)) {
                            q_v = static_cast<double>(s_qprob[j]);
                            break;
                        }
                    }
                } else if (static_cast<int32_t>(gid) == s_dtok[rej_s]) {
                    q_v = 1.0;
                }
            }
            const double rw = p_v - q_v;
            if (rw > 0.0) {
                const double gs = log(rw) + m5_gumbel_f64(seed, pos_u64, gid);
                if (gs > best_score || (gs == best_score && gid < best_gid)) {
                    best_score = gs;
                    best_gid = gid;
                }
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const double os = __shfl_xor_sync(0xFFFFFFFFU, best_score, off);
        const uint32_t oid = __shfl_xor_sync(0xFFFFFFFFU, best_gid, off);
        if (os > best_score || (os == best_score && oid < best_gid)) {
            best_score = os;
            best_gid = oid;
        }
    }
    if (lane == 0) {
        s_wbest_score[warp] = best_score;
        s_wbest_id[warp] = best_gid;
    }
    __syncthreads();

    if (tid == 0) {
        double fin_s = -INFINITY;
        uint32_t fin_id = 0xFFFFFFFFU;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_wbest_score[w] > fin_s ||
                (s_wbest_score[w] == fin_s && s_wbest_id[w] < fin_id)) {
                fin_s = s_wbest_score[w];
                fin_id = s_wbest_id[w];
            }
        }
        uint64_t s_bits = 0ULL;
        memcpy(&s_bits, &fin_s, sizeof(uint64_t));
        g_out[0] = __uint_as_float(static_cast<uint32_t>(s_bits & 0xFFFFFFFFULL));
        g_out[1] = __uint_as_float(static_cast<uint32_t>(s_bits >> 32));
        g_out[2] = __uint_as_float(fin_id);
        g_out[3] = 0.0f;
    }
}

__global__ void __launch_bounds__(32, 4) sm121_safeprefix_tail_commit_kernel(
    void* __restrict__ sampled_out,
    bool sampled_i64,
    int64_t sampled_stride,
    const int32_t* __restrict__ num_sampled_out,
    const int32_t* __restrict__ d_any_tail,
    uint32_t expected_tail_gen,
    const int32_t* __restrict__ d_req_tail_flag,
    const float* __restrict__ gathered_gumbel,  // [tp_size, num_reqs, 4] (16B PACK_BYTES aligned)
    int num_reqs,
    int tp_size
) {
    if (static_cast<uint32_t>(d_any_tail[0]) != expected_tail_gen) return;
    const int req = static_cast<int>(blockIdx.x);
    if (threadIdx.x != 0 || d_req_tail_flag[req] == 0) return;

    double best_s = -INFINITY;
    uint32_t best_id = 0U;
    for (int r = 0; r < tp_size; ++r) {
        const float* gp = gathered_gumbel + (static_cast<int64_t>(r) * num_reqs + req) * 4;
        const uint64_t sb =
            static_cast<uint64_t>(__float_as_uint(gp[0])) |
            (static_cast<uint64_t>(__float_as_uint(gp[1])) << 32);
        double sc = -INFINITY;
        memcpy(&sc, &sb, sizeof(double));
        const uint32_t gid = __float_as_uint(gp[2]);
        if (gid != 0xFFFFFFFFU && (sc > best_s || (sc == best_s && gid < best_id))) {
            best_s = sc;
            best_id = gid;
        }
    }
    const int slot = num_sampled_out[req] - 1;
    if (slot >= 0) {
        m5_write_any_int(sampled_out, sampled_i64, req * sampled_stride + slot, static_cast<int64_t>(best_id));
    }
}

void safeprefix_topp_pack_op(
    torch::Tensor local_logits,
    std::optional<torch::Tensor> draft_sampled,
    torch::Tensor expanded_idx_mapping,
    torch::Tensor temperature,
    int64_t vocab_start,
    int64_t local_vocab,
    torch::Tensor packed_out
) {
    TORCH_CHECK(local_logits.is_cuda() && packed_out.is_cuda(), "safeprefix_topp_pack expects CUDA tensors");
    const int64_t M = local_logits.size(0);
    if (M == 0) return;
    TORCH_CHECK(packed_out.numel() >= M * kSafePrefixPacketWords, "packed_out too small");

    const int dev = local_logits.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();

    const bool has_draft = draft_sampled.has_value();
    const void* d_ptr = has_draft ? draft_sampled->data_ptr() : nullptr;
    const bool d_i64 = has_draft ? (draft_sampled->scalar_type() == torch::kInt64) : false;

    if (local_logits.scalar_type() == torch::kFloat32) {
        sm121_safeprefix_topp_pack_kernel<float><<<static_cast<uint32_t>(M), 512, 0, st>>>(
            reinterpret_cast<uint32_t*>(packed_out.data_ptr<float>()),
            local_logits.data_ptr<float>(),
            local_logits.stride(0),
            d_ptr, d_i64, has_draft,
            expanded_idx_mapping.data_ptr(),
            expanded_idx_mapping.scalar_type() == torch::kInt64,
            temperature.data_ptr<float>(),
            static_cast<int>(temperature.size(0)),
            static_cast<int>(vocab_start),
            static_cast<int>(local_vocab)
        );
    } else {
        TORCH_CHECK(local_logits.scalar_type() == torch::kBFloat16, "local_logits must be float32 or bfloat16");
        sm121_safeprefix_topp_pack_kernel<uint16_t><<<static_cast<uint32_t>(M), 512, 0, st>>>(
            reinterpret_cast<uint32_t*>(packed_out.data_ptr<float>()),
            reinterpret_cast<const uint16_t*>(local_logits.data_ptr()),
            local_logits.stride(0),
            d_ptr, d_i64, has_draft,
            expanded_idx_mapping.data_ptr(),
            expanded_idx_mapping.scalar_type() == torch::kInt64,
            temperature.data_ptr<float>(),
            static_cast<int>(temperature.size(0)),
            static_cast<int>(vocab_start),
            static_cast<int>(local_vocab)
        );
    }
}

void safeprefix_topp_verify_merge_op(
    torch::Tensor sampled_out,
    torch::Tensor num_sampled_out,
    torch::Tensor gathered_packed,
    std::optional<torch::Tensor> draft_sampled,
    torch::Tensor cu_num_logits,
    torch::Tensor pos,
    torch::Tensor idx_mapping,
    std::optional<torch::Tensor> dead_row_cut,
    torch::Tensor temperature,
    torch::Tensor top_p,
    torch::Tensor top_k,
    torch::Tensor min_p,
    torch::Tensor seeds,
    std::optional<torch::Tensor> stoch_has_q,
    std::optional<torch::Tensor> stoch_draft_tok,
    std::optional<torch::Tensor> stoch_q_drawn,
    std::optional<torch::Tensor> stoch_q_ids,
    std::optional<torch::Tensor> stoch_q_probs,
    int64_t vocab_size
) {
    const int dev = sampled_out.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    const int64_t num_reqs = sampled_out.size(0);
    const int64_t tp_size = gathered_packed.size(0);
    const int64_t total_rows = gathered_packed.size(1);
    DeviceSafePrefixWorkspace& ws = get_safeprefix_workspace(
        dev, std::max<int64_t>(total_rows, 1), std::max<int64_t>(num_reqs, 1)
    );
    uint32_t tail_gen = ++ws.launch_gen;
    if (tail_gen == 0U) {
        tail_gen = ++ws.launch_gen;
        if (ws.host_any_tail != nullptr) {
            *ws.host_any_tail = 0U;
        }
        TORCH_CHECK(cudaMemsetAsync(ws.any_tail.data_ptr(), 0, sizeof(int32_t), st) == cudaSuccess, "safeprefix: cudaMemsetAsync(any_tail) failed");
    }
    ws.last_tail_gen = tail_gen;
    if (num_reqs == 0) {
        ws.last_launch_empty = true;
        ws.merge_event_recorded = false;
        return;
    }
    ws.last_launch_empty = false;

    const bool has_draft = draft_sampled.has_value();
    const bool has_stoch = stoch_has_q.has_value() && stoch_draft_tok.has_value() &&
                           stoch_q_drawn.has_value() && stoch_q_ids.has_value() &&
                           stoch_q_probs.has_value();

    sm121_safeprefix_topp_verify_merge_kernel<<<static_cast<uint32_t>(num_reqs), 256, 0, st>>>(
        sampled_out.data_ptr(),
        sampled_out.scalar_type() == torch::kInt64,
        sampled_out.dim() >= 2 ? sampled_out.stride(0) : 1,
        num_sampled_out.data_ptr<int32_t>(),
        ws.any_tail.data_ptr<int32_t>(),
        ws.dev_host_any_tail,
        tail_gen,
        ws.req_tail_flag.data_ptr<int32_t>(),
        ws.row_tail_flag.data_ptr<int32_t>(),
        ws.row_glob_max.data_ptr<float>(),
        ws.row_z_total.data_ptr<double>(),
        ws.row_minp_key.data_ptr<int32_t>(),
        ws.row_topk_key.data_ptr<int32_t>(),
        ws.row_topk_quota.data_ptr<int32_t>(),
        ws.row_topp_key.data_ptr<int32_t>(),
        ws.row_topp_quota.data_ptr<int32_t>(),
        ws.row_z_keep.data_ptr<double>(),
        ws.row_p_draft.data_ptr<float>(),
        reinterpret_cast<const uint32_t*>(gathered_packed.data_ptr<float>()),
        static_cast<int>(total_rows),
        static_cast<int>(tp_size),
        has_draft ? draft_sampled->data_ptr() : nullptr,
        has_draft ? (draft_sampled->scalar_type() == torch::kInt64) : false,
        has_draft,
        cu_num_logits.data_ptr<int32_t>(),
        pos.data_ptr(),
        pos.scalar_type() == torch::kInt64,
        idx_mapping.data_ptr(),
        idx_mapping.scalar_type() == torch::kInt64,
        dead_row_cut.has_value() ? dead_row_cut->data_ptr<int32_t>() : nullptr,
        temperature.data_ptr<float>(),
        top_p.data_ptr<float>(),
        top_k.data_ptr(),
        top_k.scalar_type() == torch::kInt64,
        min_p.data_ptr<float>(),
        seeds.data_ptr<int64_t>(),
        has_stoch ? stoch_has_q->data_ptr<uint8_t>() : nullptr,
        has_stoch ? stoch_draft_tok->data_ptr<int32_t>() : nullptr,
        has_stoch ? stoch_q_drawn->data_ptr<float>() : nullptr,
        has_stoch ? stoch_q_ids->data_ptr<int32_t>() : nullptr,
        has_stoch ? stoch_q_probs->data_ptr<float>() : nullptr,
        has_stoch ? static_cast<int>(stoch_has_q->size(0)) : static_cast<int>(temperature.size(0)),
        has_stoch ? static_cast<int>(stoch_has_q->size(1)) : 0,
        static_cast<int>(vocab_size)
    );
    if (ws.merge_done_event != nullptr && !is_stream_capturing(st)) {
        TORCH_CHECK(cudaEventRecord(ws.merge_done_event, st) == cudaSuccess, "safeprefix: cudaEventRecord failed");
        ws.merge_event_recorded = true;
    } else {
        ws.merge_event_recorded = false;
    }
}

void safeprefix_tail_radix_hist_op(
    torch::Tensor local_logits,
    std::optional<torch::Tensor> draft_sampled,
    torch::Tensor expanded_idx_mapping,
    torch::Tensor temperature,
    torch::Tensor top_k,
    int64_t vocab_start,
    int64_t local_vocab,
    int64_t vocab_size,
    int64_t pass_kind,
    int64_t round_idx,
    torch::Tensor hist_out
) {
    const int64_t M = local_logits.size(0);
    if (M == 0) return;
    TORCH_CHECK(hist_out.numel() >= M * kSafePrefixRadixWords, "hist_out too small");

    const int dev = local_logits.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    DeviceSafePrefixWorkspace& ws = get_safeprefix_workspace(dev, M, 1);

    const bool has_draft = draft_sampled.has_value();
    if (local_logits.scalar_type() == torch::kFloat32) {
        sm121_safeprefix_tail_radix_hist_kernel<float><<<static_cast<uint32_t>(M), 256, 0, st>>>(
            reinterpret_cast<uint32_t*>(hist_out.data_ptr<float>()),
            ws.any_tail.data_ptr<int32_t>(),
            ws.last_tail_gen,
            ws.row_tail_flag.data_ptr<int32_t>(),
            ws.row_glob_max.data_ptr<float>(),
            ws.row_minp_key.data_ptr<int32_t>(),
            ws.row_topk_key.data_ptr<int32_t>(),
            ws.row_topk_quota.data_ptr<int32_t>(),
            ws.row_prefix_hi.data_ptr<int32_t>(),
            ws.row_k_rem.data_ptr<int32_t>(),
            ws.row_mass_above.data_ptr<double>(),
            ws.row_short_k.data_ptr<int32_t>(),
            ws.row_short_p.data_ptr<int32_t>(),
            local_logits.data_ptr<float>(),
            local_logits.stride(0),
            has_draft ? draft_sampled->data_ptr() : nullptr,
            has_draft ? (draft_sampled->scalar_type() == torch::kInt64) : false,
            has_draft,
            expanded_idx_mapping.data_ptr(),
            expanded_idx_mapping.scalar_type() == torch::kInt64,
            temperature.data_ptr<float>(),
            top_k.data_ptr(),
            top_k.scalar_type() == torch::kInt64,
            static_cast<int>(temperature.size(0)),
            static_cast<int>(vocab_start),
            static_cast<int>(local_vocab),
            static_cast<int>(vocab_size),
            static_cast<int>(pass_kind),
            static_cast<int>(round_idx)
        );
    } else {
        sm121_safeprefix_tail_radix_hist_kernel<uint16_t><<<static_cast<uint32_t>(M), 256, 0, st>>>(
            reinterpret_cast<uint32_t*>(hist_out.data_ptr<float>()),
            ws.any_tail.data_ptr<int32_t>(),
            ws.last_tail_gen,
            ws.row_tail_flag.data_ptr<int32_t>(),
            ws.row_glob_max.data_ptr<float>(),
            ws.row_minp_key.data_ptr<int32_t>(),
            ws.row_topk_key.data_ptr<int32_t>(),
            ws.row_topk_quota.data_ptr<int32_t>(),
            ws.row_prefix_hi.data_ptr<int32_t>(),
            ws.row_k_rem.data_ptr<int32_t>(),
            ws.row_mass_above.data_ptr<double>(),
            ws.row_short_k.data_ptr<int32_t>(),
            ws.row_short_p.data_ptr<int32_t>(),
            reinterpret_cast<const uint16_t*>(local_logits.data_ptr()),
            local_logits.stride(0),
            has_draft ? draft_sampled->data_ptr() : nullptr,
            has_draft ? (draft_sampled->scalar_type() == torch::kInt64) : false,
            has_draft,
            expanded_idx_mapping.data_ptr(),
            expanded_idx_mapping.scalar_type() == torch::kInt64,
            temperature.data_ptr<float>(),
            top_k.data_ptr(),
            top_k.scalar_type() == torch::kInt64,
            static_cast<int>(temperature.size(0)),
            static_cast<int>(vocab_start),
            static_cast<int>(local_vocab),
            static_cast<int>(vocab_size),
            static_cast<int>(pass_kind),
            static_cast<int>(round_idx)
        );
    }
}

void safeprefix_tail_radix_update_op(
    torch::Tensor gathered_hist,
    torch::Tensor expanded_idx_mapping,
    torch::Tensor top_p,
    torch::Tensor top_k,
    torch::Tensor min_p,
    int64_t vocab_size,
    int64_t my_tp_rank,
    int64_t pass_kind,
    int64_t round_idx
) {
    const int64_t tp_size = gathered_hist.size(0);
    const int64_t M = gathered_hist.size(1);
    if (M == 0) return;

    const int dev = gathered_hist.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    DeviceSafePrefixWorkspace& ws = get_safeprefix_workspace(dev, M, 1);

    sm121_safeprefix_tail_radix_update_kernel<<<static_cast<uint32_t>(M), 32, 0, st>>>(
        reinterpret_cast<const uint32_t*>(gathered_hist.data_ptr<float>()),
        ws.any_tail.data_ptr<int32_t>(),
        ws.last_tail_gen,
        ws.row_tail_flag.data_ptr<int32_t>(),
        ws.row_glob_max.data_ptr<float>(),
        ws.row_z_total.data_ptr<double>(),
        ws.row_topk_key.data_ptr<int32_t>(),
        ws.row_topk_quota.data_ptr<int32_t>(),
        ws.row_topp_key.data_ptr<int32_t>(),
        ws.row_topp_quota.data_ptr<int32_t>(),
        ws.row_z_keep.data_ptr<double>(),
        ws.row_prefix_hi.data_ptr<int32_t>(),
        ws.row_k_rem.data_ptr<int32_t>(),
        ws.row_mass_above.data_ptr<double>(),
        ws.row_short_k.data_ptr<int32_t>(),
        ws.row_short_p.data_ptr<int32_t>(),
        expanded_idx_mapping.data_ptr(),
        expanded_idx_mapping.scalar_type() == torch::kInt64,
        top_p.data_ptr<float>(),
        top_k.data_ptr(),
        top_k.scalar_type() == torch::kInt64,
        min_p.data_ptr<float>(),
        static_cast<int>(top_p.size(0)),
        static_cast<int>(M),
        static_cast<int>(tp_size),
        static_cast<int>(my_tp_rank),
        static_cast<int>(vocab_size),
        static_cast<int>(pass_kind),
        static_cast<int>(round_idx)
    );
}

void safeprefix_tail_draft_prob_op(
    torch::Tensor local_logits,
    std::optional<torch::Tensor> draft_sampled,
    torch::Tensor expanded_idx_mapping,
    torch::Tensor temperature,
    torch::Tensor top_k,
    int64_t vocab_start,
    int64_t local_vocab,
    int64_t vocab_size,
    torch::Tensor draft_p_local
) {
    const int64_t M = local_logits.size(0);
    if (M == 0) return;
    const int dev = local_logits.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    DeviceSafePrefixWorkspace& ws = get_safeprefix_workspace(dev, M, 1);

    const bool has_draft = draft_sampled.has_value();
    if (local_logits.scalar_type() == torch::kFloat32) {
        sm121_safeprefix_tail_draft_prob_kernel<float><<<static_cast<uint32_t>(M), 256, 0, st>>>(
            draft_p_local.data_ptr<float>(),
            ws.any_tail.data_ptr<int32_t>(),
            ws.last_tail_gen,
            ws.row_tail_flag.data_ptr<int32_t>(),
            ws.row_glob_max.data_ptr<float>(),
            ws.row_minp_key.data_ptr<int32_t>(),
            ws.row_topk_key.data_ptr<int32_t>(),
            ws.row_topk_quota.data_ptr<int32_t>(),
            ws.row_topp_key.data_ptr<int32_t>(),
            ws.row_topp_quota.data_ptr<int32_t>(),
            ws.row_z_keep.data_ptr<double>(),
            local_logits.data_ptr<float>(),
            local_logits.stride(0),
            has_draft ? draft_sampled->data_ptr() : nullptr,
            has_draft ? (draft_sampled->scalar_type() == torch::kInt64) : false,
            has_draft,
            expanded_idx_mapping.data_ptr(),
            expanded_idx_mapping.scalar_type() == torch::kInt64,
            temperature.data_ptr<float>(),
            top_k.data_ptr(),
            top_k.scalar_type() == torch::kInt64,
            static_cast<int>(temperature.size(0)),
            static_cast<int>(vocab_start),
            static_cast<int>(local_vocab),
            static_cast<int>(vocab_size)
        );
    } else {
        sm121_safeprefix_tail_draft_prob_kernel<uint16_t><<<static_cast<uint32_t>(M), 256, 0, st>>>(
            draft_p_local.data_ptr<float>(),
            ws.any_tail.data_ptr<int32_t>(),
            ws.last_tail_gen,
            ws.row_tail_flag.data_ptr<int32_t>(),
            ws.row_glob_max.data_ptr<float>(),
            ws.row_minp_key.data_ptr<int32_t>(),
            ws.row_topk_key.data_ptr<int32_t>(),
            ws.row_topk_quota.data_ptr<int32_t>(),
            ws.row_topp_key.data_ptr<int32_t>(),
            ws.row_topp_quota.data_ptr<int32_t>(),
            ws.row_z_keep.data_ptr<double>(),
            reinterpret_cast<const uint16_t*>(local_logits.data_ptr()),
            local_logits.stride(0),
            has_draft ? draft_sampled->data_ptr() : nullptr,
            has_draft ? (draft_sampled->scalar_type() == torch::kInt64) : false,
            has_draft,
            expanded_idx_mapping.data_ptr(),
            expanded_idx_mapping.scalar_type() == torch::kInt64,
            temperature.data_ptr<float>(),
            top_k.data_ptr(),
            top_k.scalar_type() == torch::kInt64,
            static_cast<int>(temperature.size(0)),
            static_cast<int>(vocab_start),
            static_cast<int>(local_vocab),
            static_cast<int>(vocab_size)
        );
    }
}

void safeprefix_tail_verify_gumbel_op(
    torch::Tensor sampled_out,
    torch::Tensor num_sampled_out,
    torch::Tensor gumbel_pair_out,
    torch::Tensor gathered_draft_p,
    torch::Tensor local_logits,
    std::optional<torch::Tensor> draft_sampled,
    torch::Tensor cu_num_logits,
    torch::Tensor pos,
    torch::Tensor idx_mapping,
    std::optional<torch::Tensor> dead_row_cut,
    torch::Tensor temperature,
    torch::Tensor top_k,
    torch::Tensor seeds,
    std::optional<torch::Tensor> stoch_has_q,
    std::optional<torch::Tensor> stoch_draft_tok,
    std::optional<torch::Tensor> stoch_q_drawn,
    std::optional<torch::Tensor> stoch_q_ids,
    std::optional<torch::Tensor> stoch_q_probs,
    int64_t vocab_start,
    int64_t local_vocab,
    int64_t vocab_size
) {
    const int64_t num_reqs = sampled_out.size(0);
    if (num_reqs == 0) return;
    const int64_t M = local_logits.size(0);
    const int64_t tp_size = gathered_draft_p.size(0);
    const int64_t draft_p_stride = gathered_draft_p.dim() >= 2 ? gathered_draft_p.size(1) : M;
    TORCH_CHECK(draft_p_stride >= M, "gathered_draft_p row stride smaller than M");
    TORCH_CHECK(gumbel_pair_out.numel() >= num_reqs * 4, "gumbel_pair_out expects 4 floats (16B) per request");

    const int dev = sampled_out.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    DeviceSafePrefixWorkspace& ws = get_safeprefix_workspace(dev, M, num_reqs);

    const bool has_draft = draft_sampled.has_value();
    const bool has_stoch = stoch_has_q.has_value() && stoch_draft_tok.has_value() &&
                           stoch_q_drawn.has_value() && stoch_q_ids.has_value() &&
                           stoch_q_probs.has_value();

    if (local_logits.scalar_type() == torch::kFloat32) {
        sm121_safeprefix_tail_verify_gumbel_kernel<float><<<static_cast<uint32_t>(num_reqs), 256, 0, st>>>(
            sampled_out.data_ptr(),
            sampled_out.scalar_type() == torch::kInt64,
            sampled_out.dim() >= 2 ? sampled_out.stride(0) : 1,
            num_sampled_out.data_ptr<int32_t>(),
            gumbel_pair_out.data_ptr<float>(),
            ws.any_tail.data_ptr<int32_t>(),
            ws.last_tail_gen,
            ws.req_tail_flag.data_ptr<int32_t>(),
            gathered_draft_p.data_ptr<float>(),
            ws.row_glob_max.data_ptr<float>(),
            ws.row_minp_key.data_ptr<int32_t>(),
            ws.row_topk_key.data_ptr<int32_t>(),
            ws.row_topk_quota.data_ptr<int32_t>(),
            ws.row_topp_key.data_ptr<int32_t>(),
            ws.row_topp_quota.data_ptr<int32_t>(),
            ws.row_z_keep.data_ptr<double>(),
            local_logits.data_ptr<float>(),
            local_logits.stride(0),
            has_draft ? draft_sampled->data_ptr() : nullptr,
            has_draft ? (draft_sampled->scalar_type() == torch::kInt64) : false,
            has_draft,
            cu_num_logits.data_ptr<int32_t>(),
            pos.data_ptr(),
            pos.scalar_type() == torch::kInt64,
            idx_mapping.data_ptr(),
            idx_mapping.scalar_type() == torch::kInt64,
            dead_row_cut.has_value() ? dead_row_cut->data_ptr<int32_t>() : nullptr,
            temperature.data_ptr<float>(),
            top_k.data_ptr(),
            top_k.scalar_type() == torch::kInt64,
            seeds.data_ptr<int64_t>(),
            has_stoch ? stoch_has_q->data_ptr<uint8_t>() : nullptr,
            has_stoch ? stoch_draft_tok->data_ptr<int32_t>() : nullptr,
            has_stoch ? stoch_q_drawn->data_ptr<float>() : nullptr,
            has_stoch ? stoch_q_ids->data_ptr<int32_t>() : nullptr,
            has_stoch ? stoch_q_probs->data_ptr<float>() : nullptr,
            has_stoch ? static_cast<int>(stoch_has_q->size(0)) : static_cast<int>(temperature.size(0)),
            has_stoch ? static_cast<int>(stoch_has_q->size(1)) : 0,
            static_cast<int>(draft_p_stride),
            static_cast<int>(tp_size),
            static_cast<int>(vocab_start),
            static_cast<int>(local_vocab),
            static_cast<int>(vocab_size)
        );
    } else {
        sm121_safeprefix_tail_verify_gumbel_kernel<uint16_t><<<static_cast<uint32_t>(num_reqs), 256, 0, st>>>(
            sampled_out.data_ptr(),
            sampled_out.scalar_type() == torch::kInt64,
            sampled_out.dim() >= 2 ? sampled_out.stride(0) : 1,
            num_sampled_out.data_ptr<int32_t>(),
            gumbel_pair_out.data_ptr<float>(),
            ws.any_tail.data_ptr<int32_t>(),
            ws.last_tail_gen,
            ws.req_tail_flag.data_ptr<int32_t>(),
            gathered_draft_p.data_ptr<float>(),
            ws.row_glob_max.data_ptr<float>(),
            ws.row_minp_key.data_ptr<int32_t>(),
            ws.row_topk_key.data_ptr<int32_t>(),
            ws.row_topk_quota.data_ptr<int32_t>(),
            ws.row_topp_key.data_ptr<int32_t>(),
            ws.row_topp_quota.data_ptr<int32_t>(),
            ws.row_z_keep.data_ptr<double>(),
            reinterpret_cast<const uint16_t*>(local_logits.data_ptr()),
            local_logits.stride(0),
            has_draft ? draft_sampled->data_ptr() : nullptr,
            has_draft ? (draft_sampled->scalar_type() == torch::kInt64) : false,
            has_draft,
            cu_num_logits.data_ptr<int32_t>(),
            pos.data_ptr(),
            pos.scalar_type() == torch::kInt64,
            idx_mapping.data_ptr(),
            idx_mapping.scalar_type() == torch::kInt64,
            dead_row_cut.has_value() ? dead_row_cut->data_ptr<int32_t>() : nullptr,
            temperature.data_ptr<float>(),
            top_k.data_ptr(),
            top_k.scalar_type() == torch::kInt64,
            seeds.data_ptr<int64_t>(),
            has_stoch ? stoch_has_q->data_ptr<uint8_t>() : nullptr,
            has_stoch ? stoch_draft_tok->data_ptr<int32_t>() : nullptr,
            has_stoch ? stoch_q_drawn->data_ptr<float>() : nullptr,
            has_stoch ? stoch_q_ids->data_ptr<int32_t>() : nullptr,
            has_stoch ? stoch_q_probs->data_ptr<float>() : nullptr,
            has_stoch ? static_cast<int>(stoch_has_q->size(0)) : static_cast<int>(temperature.size(0)),
            has_stoch ? static_cast<int>(stoch_has_q->size(1)) : 0,
            static_cast<int>(draft_p_stride),
            static_cast<int>(tp_size),
            static_cast<int>(vocab_start),
            static_cast<int>(local_vocab),
            static_cast<int>(vocab_size)
        );
    }
}

void safeprefix_tail_commit_op(
    torch::Tensor sampled_out,
    torch::Tensor num_sampled_out,
    torch::Tensor gathered_gumbel
) {
    const int64_t num_reqs = sampled_out.size(0);
    if (num_reqs == 0) return;
    const int64_t tp_size = gathered_gumbel.size(0);
    TORCH_CHECK(gathered_gumbel.numel() >= tp_size * num_reqs * 4, "gathered_gumbel expects 4 floats (16B) per (rank, req)");

    const int dev = sampled_out.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    DeviceSafePrefixWorkspace& ws = get_safeprefix_workspace(dev, 1, num_reqs);

    sm121_safeprefix_tail_commit_kernel<<<static_cast<uint32_t>(num_reqs), 32, 0, st>>>(
        sampled_out.data_ptr(),
        sampled_out.scalar_type() == torch::kInt64,
        sampled_out.dim() >= 2 ? sampled_out.stride(0) : 1,
        num_sampled_out.data_ptr<int32_t>(),
        ws.any_tail.data_ptr<int32_t>(),
        ws.last_tail_gen,
        ws.req_tail_flag.data_ptr<int32_t>(),
        gathered_gumbel.data_ptr<float>(),
        static_cast<int>(num_reqs),
        static_cast<int>(tp_size)
    );
}


// ============================================================================
// PART 12: Wave 5A Zero-SM DirectMesh Prefill Kernels
//   1. vocab_embed_masked_bf16: 1-launch 16B-vectorized masked vocab embedding
//      (replaces 4-kernel mask + subtract + F.embedding + masked_fill_ chain)
//   2. tp2_rank_order_sum_bf16: 1-launch 16B-vectorized strict rank-order FP32
//      sum bf16(float(src0) + float(src1)) with optional fused 3-stream
//      WideResidual broadcast (repeat_streams in {1, 3}) over device/UMA views.
// ============================================================================

template <typename IdT>
__global__ void __launch_bounds__(384, 4) sm121_vocab_embed_masked_bf16_kernel(
    const IdT* __restrict__ input_ids,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ dst,
    int64_t vocab_start,
    int64_t vocab_end,
    int64_t valid_rows,
    int64_t out_rows,
    int64_t weight_stride_row,
    int64_t vec8_cols
) {
    const int64_t tid = static_cast<int64_t>(threadIdx.x);
    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
    for (int64_t r = static_cast<int64_t>(blockIdx.x); r < out_rows; r += static_cast<int64_t>(gridDim.x)) {
        uint4* dst_row4 = reinterpret_cast<uint4*>(dst + r * (vec8_cols * 8));
        int64_t tok = -1;
        if (r < valid_rows) {
            tok = static_cast<int64_t>(__ldg(input_ids + r));
        }
        if (tok >= vocab_start && tok < vocab_end) {
            const uint4* src_row4 =
                reinterpret_cast<const uint4*>(weight + (tok - vocab_start) * weight_stride_row);
            for (int64_t c = tid; c < vec8_cols; c += static_cast<int64_t>(blockDim.x)) {
                dst_row4[c] = src_row4[c];
            }
        } else {
            for (int64_t c = tid; c < vec8_cols; c += static_cast<int64_t>(blockDim.x)) {
                dst_row4[c] = zero4;
            }
        }
    }
}

void vocab_embed_masked_bf16_op(
    torch::Tensor input_ids,
    torch::Tensor weight,
    torch::Tensor dst,
    int64_t vocab_start,
    int64_t vocab_end,
    int64_t valid_rows
) {
    TORCH_CHECK(
        input_ids.is_cuda() && weight.is_cuda() && dst.is_cuda(),
        "vocab_embed_masked_bf16 tensors must be on CUDA"
    );
    TORCH_CHECK(
        input_ids.is_contiguous() && input_ids.dim() == 1,
        "vocab_embed_masked_bf16 input_ids must be 1D contiguous"
    );
    TORCH_CHECK(
        weight.scalar_type() == torch::kBFloat16 && dst.scalar_type() == torch::kBFloat16,
        "vocab_embed_masked_bf16 weight and dst must be bfloat16"
    );
    TORCH_CHECK(
        weight.dim() == 2 && weight.stride(1) == 1 && dst.dim() == 2 && dst.is_contiguous(),
        "vocab_embed_masked_bf16 expects 2D row-major weight and contiguous 2D dst"
    );
    const int64_t cols = weight.size(1);
    const int64_t out_rows = dst.size(0);
    TORCH_CHECK(dst.size(1) == cols, "vocab_embed_masked_bf16 dst cols mismatch");
    TORCH_CHECK((cols & 7) == 0, "vocab_embed_masked_bf16 requires cols divisible by 8");
    TORCH_CHECK(
        valid_rows >= 0 && valid_rows <= out_rows && valid_rows <= input_ids.size(0),
        "vocab_embed_masked_bf16 invalid valid_rows"
    );
    TORCH_CHECK(
        vocab_end >= vocab_start && (vocab_end - vocab_start) <= weight.size(0),
        "vocab_embed_masked_bf16 vocab shard range exceeds weight rows"
    );
    const int64_t weight_stride_row = weight.stride(0);
    TORCH_CHECK(
        (weight_stride_row & 7) == 0 &&
            (reinterpret_cast<uintptr_t>(weight.data_ptr()) & 15ULL) == 0ULL &&
            (reinterpret_cast<uintptr_t>(dst.data_ptr()) & 15ULL) == 0ULL,
        "vocab_embed_masked_bf16 requires 16-byte alignment on weight and dst"
    );
    if (out_rows == 0 || cols == 0) {
        return;
    }

    const int dev = dst.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    const int64_t vec8_cols = cols >> 3;
    const uint32_t threads = (vec8_cols >= 384) ? 384U : 256U;
    const uint32_t grid = static_cast<uint32_t>(std::min<int64_t>(out_rows, 4096));

    if (input_ids.scalar_type() == torch::kInt32) {
        sm121_vocab_embed_masked_bf16_kernel<int32_t><<<grid, threads, 0, st>>>(
            input_ids.data_ptr<int32_t>(),
            reinterpret_cast<const uint16_t*>(weight.data_ptr()),
            reinterpret_cast<uint16_t*>(dst.data_ptr()),
            vocab_start,
            vocab_end,
            valid_rows,
            out_rows,
            weight_stride_row,
            vec8_cols
        );
    } else if (input_ids.scalar_type() == torch::kInt64) {
        sm121_vocab_embed_masked_bf16_kernel<int64_t><<<grid, threads, 0, st>>>(
            input_ids.data_ptr<int64_t>(),
            reinterpret_cast<const uint16_t*>(weight.data_ptr()),
            reinterpret_cast<uint16_t*>(dst.data_ptr()),
            vocab_start,
            vocab_end,
            valid_rows,
            out_rows,
            weight_stride_row,
            vec8_cols
        );
    } else {
        TORCH_CHECK(false, "vocab_embed_masked_bf16 input_ids must be int32 or int64");
    }
}

M5_DEVICE uint32_t add_bf16x2_rank_order_u32(uint32_t a_u32, uint32_t b_u32) noexcept {
    const float a_lo = bf16_u16_to_f32(static_cast<uint16_t>(a_u32 & 0xFFFFU));
    const float a_hi = bf16_u16_to_f32(static_cast<uint16_t>(a_u32 >> 16U));
    const float b_lo = bf16_u16_to_f32(static_cast<uint16_t>(b_u32 & 0xFFFFU));
    const float b_hi = bf16_u16_to_f32(static_cast<uint16_t>(b_u32 >> 16U));
    const uint16_t o_lo = f32_to_bf16_u16(a_lo + b_lo);
    const uint16_t o_hi = f32_to_bf16_u16(a_hi + b_hi);
    return static_cast<uint32_t>(o_lo) | (static_cast<uint32_t>(o_hi) << 16U);
}

template <int kRepeatStreams>
__global__ void __launch_bounds__(384, 4) sm121_tp2_rank_order_sum_bf16_kernel(
    const uint16_t* __restrict__ src0,
    const uint16_t* __restrict__ src1,
    uint16_t* __restrict__ dst,
    int64_t rows,
    int64_t s0_stride_row,
    int64_t s1_stride_row,
    int64_t dst_stride_row,
    int64_t vec8_cols
) {
    const int64_t tid = static_cast<int64_t>(threadIdx.x);
    for (int64_t r = static_cast<int64_t>(blockIdx.x); r < rows; r += static_cast<int64_t>(gridDim.x)) {
        const uint4* r0 = reinterpret_cast<const uint4*>(src0 + r * s0_stride_row);
        const uint4* r1 = reinterpret_cast<const uint4*>(src1 + r * s1_stride_row);
        uint4* d_base = reinterpret_cast<uint4*>(dst + r * dst_stride_row);
        for (int64_t c = tid; c < vec8_cols; c += static_cast<int64_t>(blockDim.x)) {
            const uint4 a = r0[c];
            const uint4 b = r1[c];
            uint4 out;
            out.x = add_bf16x2_rank_order_u32(a.x, b.x);
            out.y = add_bf16x2_rank_order_u32(a.y, b.y);
            out.z = add_bf16x2_rank_order_u32(a.z, b.z);
            out.w = add_bf16x2_rank_order_u32(a.w, b.w);
            d_base[c] = out;
            if constexpr (kRepeatStreams == 3) {
                d_base[vec8_cols + c] = out;
                d_base[2 * vec8_cols + c] = out;
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) sm121_tp2_rank_order_sum_bf16_scalar_kernel(
    const uint16_t* __restrict__ src0,
    const uint16_t* __restrict__ src1,
    uint16_t* __restrict__ dst,
    int64_t rows,
    int64_t cols,
    int64_t s0_stride_row,
    int64_t s1_stride_row,
    int64_t dst_stride_row,
    int repeat_streams
) {
    const int64_t total = rows * cols;
    const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = idx0; idx < total; idx += step) {
        const int64_t r = idx / cols;
        const int64_t c = idx - r * cols;
        const float v0 = bf16_u16_to_f32(src0[r * s0_stride_row + c]);
        const float v1 = bf16_u16_to_f32(src1[r * s1_stride_row + c]);
        const uint16_t out = f32_to_bf16_u16(v0 + v1);
        uint16_t* d_row = dst + r * dst_stride_row;
        d_row[c] = out;
        if (repeat_streams == 3) {
            d_row[cols + c] = out;
            d_row[2 * cols + c] = out;
        }
    }
}

void tp2_rank_order_sum_bf16_op(
    torch::Tensor src0,
    torch::Tensor src1,
    torch::Tensor dst,
    int64_t repeat_streams
) {
    TORCH_CHECK(
        src0.is_cuda() && src1.is_cuda() && dst.is_cuda(),
        "tp2_rank_order_sum_bf16 tensors must be on CUDA"
    );
    TORCH_CHECK(
        src0.scalar_type() == torch::kBFloat16 &&
            src1.scalar_type() == torch::kBFloat16 &&
            dst.scalar_type() == torch::kBFloat16,
        "tp2_rank_order_sum_bf16 requires bfloat16 tensors"
    );
    TORCH_CHECK(
        repeat_streams == 1 || repeat_streams == 3,
        "tp2_rank_order_sum_bf16 repeat_streams must be 1 or 3"
    );
    TORCH_CHECK(
        src0.dim() == 2 && src1.dim() == 2 && dst.dim() == 2 &&
            src0.stride(1) == 1 && src1.stride(1) == 1 && dst.stride(1) == 1,
        "tp2_rank_order_sum_bf16 expects 2D row-contiguous tensors"
    );
    const int64_t rows = src0.size(0);
    const int64_t cols = src0.size(1);
    TORCH_CHECK(
        src1.size(0) == rows && src1.size(1) == cols &&
            dst.size(0) == rows && dst.size(1) == cols * repeat_streams,
        "tp2_rank_order_sum_bf16 shape mismatch"
    );
    if (rows == 0 || cols == 0) {
        return;
    }

    const int dev = dst.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    const int64_t s0_stride = src0.stride(0);
    const int64_t s1_stride = src1.stride(0);
    const int64_t dst_stride = dst.stride(0);

    const bool aligned16 =
        ((cols & 7) == 0) &&
        ((s0_stride & 7) == 0) &&
        ((s1_stride & 7) == 0) &&
        ((dst_stride & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(src0.data_ptr()) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(src1.data_ptr()) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(dst.data_ptr()) & 15ULL) == 0ULL);

    if (aligned16) {
        const int64_t vec8_cols = cols >> 3;
        const uint32_t threads = (vec8_cols >= 384) ? 384U : 256U;
        const uint32_t grid = static_cast<uint32_t>(std::min<int64_t>(rows, 4096));
        if (repeat_streams == 3) {
            sm121_tp2_rank_order_sum_bf16_kernel<3><<<grid, threads, 0, st>>>(
                reinterpret_cast<const uint16_t*>(src0.data_ptr()),
                reinterpret_cast<const uint16_t*>(src1.data_ptr()),
                reinterpret_cast<uint16_t*>(dst.data_ptr()),
                rows,
                s0_stride,
                s1_stride,
                dst_stride,
                vec8_cols
            );
        } else {
            sm121_tp2_rank_order_sum_bf16_kernel<1><<<grid, threads, 0, st>>>(
                reinterpret_cast<const uint16_t*>(src0.data_ptr()),
                reinterpret_cast<const uint16_t*>(src1.data_ptr()),
                reinterpret_cast<uint16_t*>(dst.data_ptr()),
                rows,
                s0_stride,
                s1_stride,
                dst_stride,
                vec8_cols
            );
        }
    } else {
        const int64_t total = rows * cols;
        const uint32_t grid = static_cast<uint32_t>(std::min<int64_t>((total + 255) / 256, 4096));
        sm121_tp2_rank_order_sum_bf16_scalar_kernel<<<grid, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(src0.data_ptr()),
            reinterpret_cast<const uint16_t*>(src1.data_ptr()),
            reinterpret_cast<uint16_t*>(dst.data_ptr()),
            rows,
            cols,
            s0_stride,
            s1_stride,
            dst_stride,
            static_cast<int>(repeat_streams)
        );
    }
}


// ============================================================================
// PART 11 (Wave 5B): 3-Band SP Split-Scatter MoE Ops, Fused 3-Band Rank-Order
//                    Sum + RMSNorm(768), and Native Vectorized FP8 KV Writer
// ============================================================================

struct BandedMoeActiveState {
    bool active = false;
    bool is_w2_col = false;
    bool use_router_order = false;
    bool ids_is_i64 = false;
    const uint8_t* w2_ptr = nullptr;
    torch::Tensor topk_ids_ref;
    torch::Tensor topk_weights_ref;
    uint32_t E = 0U;
    uint32_t topk = 0U;
    uint32_t M = 0U;
    uint32_t K = 0U;
    uint32_t N = 0U;
    uint32_t n_slices = 1U;
    uint32_t slice_len = 0U;
    alignas(64) CUtensorMap tm_w2{};
};

inline BandedMoeActiveState& get_banded_moe_state(int dev) {
    static BandedMoeActiveState states[16];
    TORCH_CHECK(dev >= 0 && dev < 16, "Unsupported CUDA device index: ", dev);
    return states[dev];
}

bool moe_mxfp4_banded_prep_w1_op(
    torch::Tensor hidden_states,
    std::optional<torch::Tensor> a1q_scale,
    torch::Tensor w1,
    torch::Tensor w1_scale,
    torch::Tensor w2,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    double clamp_scale
) {
    TORCH_CHECK(
        hidden_states.is_cuda() && w1.is_cuda() && w1_scale.is_cuda() &&
            w2.is_cuda() && topk_weights.is_cuda() && topk_ids.is_cuda(),
        "moe_mxfp4_banded_prep_w1 tensors must be on CUDA"
    );
    TORCH_CHECK(
        hidden_states.dim() == 2 && hidden_states.is_contiguous(),
        "hidden_states must be contiguous 2D"
    );
    TORCH_CHECK(
        hidden_states.scalar_type() == torch::kBFloat16 ||
            hidden_states.scalar_type() == torch::kFloat8_e4m3fn ||
            hidden_states.scalar_type() == torch::kUInt8,
        "Unsupported hidden_states dtype"
    );
    TORCH_CHECK(
        w1.scalar_type() == torch::kUInt8 && w1_scale.scalar_type() == torch::kUInt8 &&
            w2.scalar_type() == torch::kUInt8 && w1.is_contiguous() &&
            w2.is_contiguous() && w1.dim() == 3 && w2.dim() == 3,
        "w1/w2 must be contiguous 3D uint8 MXFP4 tensors"
    );
    TORCH_CHECK(
        topk_weights.scalar_type() == torch::kFloat32 && topk_weights.is_contiguous() &&
            topk_ids.is_contiguous() && topk_weights.dim() == 2 && topk_ids.dim() == 2 &&
            topk_weights.sizes() == topk_ids.sizes(),
        "topk_weights (fp32) and topk_ids must be matching contiguous 2D tensors"
    );

    const int dev = hidden_states.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    if (is_stream_capturing(st)) {
        return false;
    }

    const int64_t M = hidden_states.size(0);
    const int64_t K = hidden_states.size(1);
    const int64_t E = w1.size(0);
    const int64_t N = w1.size(1);
    const int64_t topk = topk_ids.size(1);
    if (M <= 0 || K != 768 || (N % 256) != 0) {
        return false;
    }

    const bool is_w2_col = (w2.size(1) == N && w2.size(2) == (K / 2));
    if (!is_w2_col && !(w2.size(1) == K && w2.size(2) == (N / 2))) {
        return false;
    }

    DeviceMoeWorkspace& ws = get_moe_workspace(dev, M, E, topk, K, N);
    BandedMoeActiveState& bst = get_banded_moe_state(dev);
    bst.active = false;

    bool ok = false;
    bool use_router_order = false;
    const bool ids_is_i64 = (topk_ids.scalar_type() == torch::kInt64);
    if (topk_ids.scalar_type() == torch::kInt32) {
        ok = try_launch_moe_tma_prep_and_w1<int32_t>(
            hidden_states, a1q_scale, w1, w1_scale, w2, is_w2_col,
            topk_weights, topk_ids, static_cast<float>(clamp_scale),
            ws, st, bst.tm_w2, bst.n_slices, bst.slice_len, use_router_order, 512U
        );
    } else if (ids_is_i64) {
        ok = try_launch_moe_tma_prep_and_w1<int64_t>(
            hidden_states, a1q_scale, w1, w1_scale, w2, is_w2_col,
            topk_weights, topk_ids, static_cast<float>(clamp_scale),
            ws, st, bst.tm_w2, bst.n_slices, bst.slice_len, use_router_order, 512U
        );
    } else {
        TORCH_CHECK(false, "topk_ids must be int32 or int64");
    }

    if (ok) {
        bst.active = true;
        bst.is_w2_col = is_w2_col;
        bst.use_router_order = use_router_order;
        bst.ids_is_i64 = ids_is_i64;
        bst.w2_ptr = w2.data_ptr<uint8_t>();
        bst.topk_ids_ref = topk_ids;
        bst.topk_weights_ref = topk_weights;
        bst.E = static_cast<uint32_t>(E);
        bst.topk = static_cast<uint32_t>(topk);
        bst.M = static_cast<uint32_t>(M);
        bst.K = static_cast<uint32_t>(K);
        bst.N = static_cast<uint32_t>(N);
    } else {
        bst.topk_ids_ref = torch::Tensor();
        bst.topk_weights_ref = torch::Tensor();
    }
    return ok;
}

void moe_mxfp4_banded_w2_op(
    torch::Tensor own_band,
    torch::Tensor peer_band,
    torch::Tensor w2_scale,
    int64_t band_idx,
    int64_t own_start,
    int64_t own_end,
    int64_t peer_start,
    int64_t peer_end
) {
    TORCH_CHECK(
        own_band.is_cuda() && peer_band.is_cuda() && w2_scale.is_cuda(),
        "moe_mxfp4_banded_w2 tensors must be on CUDA"
    );
    TORCH_CHECK(
        own_band.scalar_type() == torch::kBFloat16 &&
            peer_band.scalar_type() == torch::kBFloat16 &&
            own_band.dim() == 2 && peer_band.dim() == 2 &&
            own_band.size(1) == 256 && peer_band.size(1) == 256 &&
            own_band.stride(1) == 1 && peer_band.stride(1) == 1,
        "own_band and peer_band must be 2D [rows, 256] row-contiguous bfloat16 tensors"
    );
    const int dev = own_band.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();

    BandedMoeActiveState& bst = get_banded_moe_state(dev);
    TORCH_CHECK(bst.active, "moe_mxfp4_banded_w2 called without active moe_mxfp4_banded_prep_w1");
    const uint32_t n_bands = bst.K >> 8U;
    TORCH_CHECK(
        band_idx >= 0 && static_cast<uint32_t>(band_idx) < n_bands,
        "band_idx out of range"
    );
    TORCH_CHECK(
        own_start >= 0 && own_end >= own_start &&
            peer_start >= 0 && peer_end >= peer_start &&
            own_band.size(0) == (own_end - own_start) &&
            peer_band.size(0) == (peer_end - peer_start),
        "own/peer slice bounds mismatch"
    );
    TORCH_CHECK(
        ((own_band.stride(0) & 3) == 0) && ((peer_band.stride(0) & 3) == 0) &&
            ((reinterpret_cast<uintptr_t>(own_band.data_ptr()) & 7ULL) == 0ULL) &&
            ((reinterpret_cast<uintptr_t>(peer_band.data_ptr()) & 7ULL) == 0ULL),
        "own_band and peer_band row pointers must be 8-byte aligned"
    );

    if (bst.is_w2_col) {
        TORCH_CHECK(
            w2_scale.dim() == 3 && w2_scale.is_contiguous() &&
                static_cast<uint32_t>(w2_scale.size(1)) == (bst.N >> 5U) &&
                static_cast<uint32_t>(w2_scale.size(2)) == bst.K,
            "moe_mxfp4_banded_w2 expected 3D contiguous w2_col_scale [E, N/32, K]"
        );
    }
    DeviceMoeWorkspace& ws = get_moe_workspace(
        dev, bst.M, std::max<int64_t>(512, bst.E), std::max<int64_t>(10, bst.topk), bst.K, bst.N
    );
    launch_moe_tma_w2_single_band(
        bst.w2_ptr,
        w2_scale,
        bst.is_w2_col,
        bst.use_router_order,
        bst.topk_ids_ref.defined() ? bst.topk_ids_ref.data_ptr() : nullptr,
        bst.ids_is_i64,
        bst.topk_weights_ref.defined() ? bst.topk_weights_ref.data_ptr<float>() : nullptr,
        bst.E,
        bst.topk,
        bst.M,
        bst.K,
        bst.N,
        static_cast<uint32_t>(band_idx),
        bst.n_slices,
        bst.slice_len,
        bst.tm_w2,
        nullptr,
        0U,
        reinterpret_cast<uint16_t*>(own_band.data_ptr()),
        static_cast<size_t>(own_band.stride(0)),
        reinterpret_cast<uint16_t*>(peer_band.data_ptr()),
        static_cast<size_t>(peer_band.stride(0)),
        static_cast<uint32_t>(own_start),
        static_cast<uint32_t>(own_end),
        static_cast<uint32_t>(peer_start),
        static_cast<uint32_t>(peer_end),
        1,
        ws,
        st
    );
    if (static_cast<uint32_t>(band_idx) + 1U == n_bands) {
        bst.active = false;
        bst.topk_ids_ref = torch::Tensor();
        bst.topk_weights_ref = torch::Tensor();
    }
}

// 5B-3a: 1-launch 3-band strict rank-order BF16 sum + exact RMSNorm(768) -> [rows, 768] BF16
// Preserves the exact intermediate BF16 rounding point `r_red = bf16(float(src0) + float(src1))`
// before FP32 RMSNorm so output is 0-ULP bit-identical to tp2_rank_order_sum_bf16 + rms_norm.
__global__ void __launch_bounds__(96, 8) sm121_tp2_3band_sum_rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ s0_b0, int64_t s0_st0,
    const uint16_t* __restrict__ s0_b1, int64_t s0_st1,
    const uint16_t* __restrict__ s0_b2, int64_t s0_st2,
    const uint16_t* __restrict__ s1_b0, int64_t s1_st0,
    const uint16_t* __restrict__ s1_b1, int64_t s1_st1,
    const uint16_t* __restrict__ s1_b2, int64_t s1_st2,
    const uint16_t* __restrict__ norm_w,
    uint16_t* __restrict__ dst, int64_t dst_st,
    int64_t rows,
    float eps
) {
    __shared__ float s_warp_sq[3];
    const uint32_t tid = threadIdx.x;
    const uint32_t band = tid >> 5;   // 0, 1, 2
    const uint32_t lane = tid & 31U;  // 0..31 -> cols [band*256 + lane*8 .. +7]
    const uint32_t c_base = band * 256U + lane * 8U;

    const uint4 w_u4 = *reinterpret_cast<const uint4*>(norm_w + c_base);
    float wf[8];
    const uint32_t ww[4] = {w_u4.x, w_u4.y, w_u4.z, w_u4.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wf[2 * i] = bf16_u16_to_f32(static_cast<uint16_t>(ww[i] & 0xFFFFU));
        wf[2 * i + 1] = bf16_u16_to_f32(static_cast<uint16_t>(ww[i] >> 16));
    }

    for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const uint16_t* p0 = (band == 0U) ? (s0_b0 + r * s0_st0)
                                          : ((band == 1U) ? (s0_b1 + r * s0_st1) : (s0_b2 + r * s0_st2));
        const uint16_t* p1 = (band == 0U) ? (s1_b0 + r * s1_st0)
                                          : ((band == 1U) ? (s1_b1 + r * s1_st1) : (s1_b2 + r * s1_st2));

        uint32_t a_w[4], b_w[4];
        if (((reinterpret_cast<uintptr_t>(p0 + lane * 8U) & 15ULL) == 0ULL) &&
            ((reinterpret_cast<uintptr_t>(p1 + lane * 8U) & 15ULL) == 0ULL)) {
            const uint4 u0 = *reinterpret_cast<const uint4*>(p0 + lane * 8U);
            const uint4 u1 = *reinterpret_cast<const uint4*>(p1 + lane * 8U);
            a_w[0] = u0.x; a_w[1] = u0.y; a_w[2] = u0.z; a_w[3] = u0.w;
            b_w[0] = u1.x; b_w[1] = u1.y; b_w[2] = u1.z; b_w[3] = u1.w;
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                a_w[i] = static_cast<uint32_t>(p0[lane * 8U + 2 * i]) |
                         (static_cast<uint32_t>(p0[lane * 8U + 2 * i + 1]) << 16);
                b_w[i] = static_cast<uint32_t>(p1[lane * 8U + 2 * i]) |
                         (static_cast<uint32_t>(p1[lane * 8U + 2 * i + 1]) << 16);
            }
        }

        float x[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a_lo = bf16_u16_to_f32(static_cast<uint16_t>(a_w[i] & 0xFFFFU));
            const float a_hi = bf16_u16_to_f32(static_cast<uint16_t>(a_w[i] >> 16));
            const float b_lo = bf16_u16_to_f32(static_cast<uint16_t>(b_w[i] & 0xFFFFU));
            const float b_hi = bf16_u16_to_f32(static_cast<uint16_t>(b_w[i] >> 16));
            x[2 * i] = bf16_u16_to_f32(f32_to_bf16_u16(a_lo + b_lo));
            x[2 * i + 1] = bf16_u16_to_f32(f32_to_bf16_u16(a_hi + b_hi));
        }
        float sq = 0.0f;
        sq = fmaf(x[0], x[0], fmaf(x[1], x[1], fmaf(x[2], x[2], fmaf(x[3], x[3], sq))));
        sq = fmaf(x[4], x[4], fmaf(x[5], x[5], fmaf(x[6], x[6], fmaf(x[7], x[7], sq))));

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
        }
        if (lane == 0U) {
            s_warp_sq[band] = sq;
        }
        __syncthreads();

        const float total_sq = (s_warp_sq[0] + s_warp_sq[2]) + s_warp_sq[1];
#if defined(__CUDA_ARCH__)
        const float mean_sq = __fdiv_rn(total_sq, 768.0f);
#else
        const float mean_sq = total_sq / 768.0f;
#endif
        const float rstd = rsqrtf(mean_sq + eps);

        uint32_t out_w[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t o_lo = f32_to_bf16_u16(x[2 * i] * rstd * wf[2 * i]);
            const uint16_t o_hi = f32_to_bf16_u16(x[2 * i + 1] * rstd * wf[2 * i + 1]);
            out_w[i] = static_cast<uint32_t>(o_lo) | (static_cast<uint32_t>(o_hi) << 16);
        }

        uint16_t* dst_ptr = dst + r * dst_st + c_base;
        if ((reinterpret_cast<uintptr_t>(dst_ptr) & 15ULL) == 0ULL) {
            *reinterpret_cast<uint4*>(dst_ptr) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                dst_ptr[2 * i] = static_cast<uint16_t>(out_w[i] & 0xFFFFU);
                dst_ptr[2 * i + 1] = static_cast<uint16_t>(out_w[i] >> 16);
            }
        }
        __syncthreads();
    }
}

void tp2_3band_sum_rmsnorm_bf16_op(
    torch::Tensor s0_b0,
    torch::Tensor s0_b1,
    torch::Tensor s0_b2,
    torch::Tensor s1_b0,
    torch::Tensor s1_b1,
    torch::Tensor s1_b2,
    torch::Tensor norm_weight,
    torch::Tensor dst,
    double eps
) {
    TORCH_CHECK(
        s0_b0.is_cuda() && s0_b1.is_cuda() && s0_b2.is_cuda() &&
            s1_b0.is_cuda() && s1_b1.is_cuda() && s1_b2.is_cuda() &&
            norm_weight.is_cuda() && dst.is_cuda(),
        "tp2_3band_sum_rmsnorm_bf16 tensors must be on CUDA"
    );
    TORCH_CHECK(
        s0_b0.scalar_type() == torch::kBFloat16 && s0_b1.scalar_type() == torch::kBFloat16 &&
            s0_b2.scalar_type() == torch::kBFloat16 && s1_b0.scalar_type() == torch::kBFloat16 &&
            s1_b1.scalar_type() == torch::kBFloat16 && s1_b2.scalar_type() == torch::kBFloat16 &&
            norm_weight.scalar_type() == torch::kBFloat16 && dst.scalar_type() == torch::kBFloat16,
        "tp2_3band_sum_rmsnorm_bf16 requires bfloat16 tensors"
    );
    const int64_t rows = dst.size(0);
    TORCH_CHECK(
        dst.dim() == 2 && dst.size(1) == 768 && dst.stride(1) == 1 &&
            norm_weight.is_contiguous() && norm_weight.numel() == 768,
        "tp2_3band_sum_rmsnorm_bf16 expects dst [rows, 768] and norm_weight [768]"
    );
    for (const torch::Tensor* bp : {&s0_b0, &s0_b1, &s0_b2, &s1_b0, &s1_b1, &s1_b2}) {
        TORCH_CHECK(
            bp->dim() == 2 && bp->size(0) == rows && bp->size(1) == 256 && bp->stride(1) == 1,
            "Each band tensor must have shape [rows, 256] with stride(1) == 1"
        );
    }
    if (rows == 0) return;

    const int dev = dst.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    const uint32_t grid = static_cast<uint32_t>(std::min<int64_t>(rows, 4096));
    sm121_tp2_3band_sum_rmsnorm_bf16_kernel<<<grid, 96, 0, st>>>(
        reinterpret_cast<const uint16_t*>(s0_b0.data_ptr()), s0_b0.stride(0),
        reinterpret_cast<const uint16_t*>(s0_b1.data_ptr()), s0_b1.stride(0),
        reinterpret_cast<const uint16_t*>(s0_b2.data_ptr()), s0_b2.stride(0),
        reinterpret_cast<const uint16_t*>(s1_b0.data_ptr()), s1_b0.stride(0),
        reinterpret_cast<const uint16_t*>(s1_b1.data_ptr()), s1_b1.stride(0),
        reinterpret_cast<const uint16_t*>(s1_b2.data_ptr()), s1_b2.stride(0),
        reinterpret_cast<const uint16_t*>(norm_weight.data_ptr()),
        reinterpret_cast<uint16_t*>(dst.data_ptr()), dst.stride(0),
        rows,
        static_cast<float>(eps)
    );
}

// 5B-4a: Native SM121 4-warp/token vectorized 0-ULP FP8 Sparse-MQA KV cache writer (528 B/row).
// Bit-identical to sparse_mqa_fp8_cache.py::_write_fp8_rows_kernel across BF16 and FP16 inputs.
template <typename SlotT, bool kIsFp16>
__global__ void __launch_bounds__(256, 4) sm121_write_fp8_kv_rows_kernel(
    const uint16_t* __restrict__ key_ptr,
    const uint16_t* __restrict__ val_ptr,
    int64_t key_stride,
    int64_t val_stride,
    uint8_t* __restrict__ cache_ptr,
    int64_t block_stride,
    const SlotT* __restrict__ slot_mapping,
    int64_t block_size,
    int64_t num_tokens,
    float amax_floor
) {
    // 256 threads = 8 warps = 2 tokens/CTA x 4 warps/token (1 warp per 128-element group).
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const int64_t tok = static_cast<int64_t>(blockIdx.x) * 2 + static_cast<int64_t>(warp >> 2);
    if (tok >= num_tokens) return;

    const int64_t slot = static_cast<int64_t>(slot_mapping[tok]);
    if (slot < 0) return;

    const uint32_t grp = warp & 3U; // 0: K[0..127], 1: K[128..255], 2: V[0..127], 3: V[128..255]
    const uint16_t* src_base = ((grp & 2U) == 0U)
        ? (key_ptr + tok * key_stride + (grp & 1U) * 128U)
        : (val_ptr + tok * val_stride + (grp & 1U) * 128U);

    const uint32_t col4 = lane << 2U;
    float x[4];
    if ((reinterpret_cast<uintptr_t>(src_base + col4) & 7ULL) == 0ULL) {
        const uint2 u = *reinterpret_cast<const uint2*>(src_base + col4);
        const uint16_t h[4] = {
            static_cast<uint16_t>(u.x & 0xFFFFU),
            static_cast<uint16_t>(u.x >> 16),
            static_cast<uint16_t>(u.y & 0xFFFFU),
            static_cast<uint16_t>(u.y >> 16),
        };
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (kIsFp16) {
                x[i] = __half2float(__ushort_as_half(h[i]));
            } else {
                x[i] = bf16_u16_to_f32(h[i]);
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t hi = src_base[col4 + static_cast<uint32_t>(i)];
            if constexpr (kIsFp16) {
                x[i] = __half2float(__ushort_as_half(hi));
            } else {
                x[i] = bf16_u16_to_f32(hi);
            }
        }
    }

    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, off));
    }
    amax = fmaxf(amax, amax_floor);

#if defined(__CUDA_ARCH__)
    const float raw_scale = __fdiv_rn(amax, 448.0f);
#else
    const float raw_scale = amax / 448.0f;
#endif
    const uint32_t scale_bits = (__float_as_uint(raw_scale) + 0x7FFFFFU) & 0x7F800000U;
    const float scale = __uint_as_float(scale_bits);
#if defined(__CUDA_ARCH__)
    const float quant_scale = (scale == 0.0f) ? 0.0f : __fdiv_rn(1.0f, scale);
#else
    const float quant_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
#endif

    uint32_t packed_q4 = 0U;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    float q[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v = x[i] * quant_scale;
        if (v > 448.0f) v = 448.0f;
        if (v < -448.0f) v = -448.0f;
        q[i] = v;
    }
    uint16_t p01 = 0U, p23 = 0U;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p01) : "f"(q[1]), "f"(q[0]));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p23) : "f"(q[3]), "f"(q[2]));
    packed_q4 = static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p23) << 16);
#else
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v = x[i] * quant_scale;
        if (v > 448.0f) v = 448.0f;
        if (v < -448.0f) v = -448.0f;
        packed_q4 |= (static_cast<uint32_t>(f32_to_fp8_e4m3_rtne(v)) << (8 * i));
    }
#endif

    uint8_t* row = cache_ptr + (slot / block_size) * block_stride + (slot % block_size) * kSparseMqaRowBytes;
    *reinterpret_cast<uint32_t*>(row + grp * 128U + col4) = packed_q4;
    if (lane == 0U) {
        reinterpret_cast<float*>(row + 512U)[grp] = scale;
    }
}

void write_fp8_kv_rows_op(
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor cache,
    torch::Tensor slot_mapping,
    double scale_floor
) {
    TORCH_CHECK(
        key.is_cuda() && value.is_cuda() && cache.is_cuda() && slot_mapping.is_cuda(),
        "write_fp8_kv_rows tensors must be on CUDA"
    );
    TORCH_CHECK(
        (key.scalar_type() == torch::kBFloat16 || key.scalar_type() == torch::kHalf) &&
            key.scalar_type() == value.scalar_type(),
        "write_fp8_kv_rows requires matching bfloat16 or float16 key/value tensors"
    );
    TORCH_CHECK(
        cache.scalar_type() == torch::kUInt8 && cache.dim() == 3 &&
            cache.size(2) == kSparseMqaRowBytes &&
            cache.stride(1) == kSparseMqaRowBytes && cache.stride(2) == 1,
        "cache must be [num_blocks, block_size, 528] uint8 with contiguous block rows"
    );
    TORCH_CHECK(
        key.size(-1) == 256 && value.size(-1) == 256 &&
            key.stride(-1) == 1 && value.stride(-1) == 1,
        "key and value must have contiguous last dim 256"
    );
    TORCH_CHECK(
        slot_mapping.dim() == 1 && slot_mapping.is_contiguous() &&
            (slot_mapping.scalar_type() == torch::kInt32 || slot_mapping.scalar_type() == torch::kInt64),
        "slot_mapping must be contiguous 1D int32 or int64"
    );
    TORCH_CHECK(std::isfinite(scale_floor) && scale_floor >= 0.0, "Invalid scale_floor");

    const int64_t num_tokens = slot_mapping.size(0);
    if (num_tokens == 0) return;

    torch::Tensor key_2d = key.reshape({-1, 256});
    torch::Tensor val_2d = value.reshape({-1, 256});
    TORCH_CHECK(
        key_2d.size(0) >= num_tokens && val_2d.size(0) >= num_tokens,
        "key/value rows fewer than slot_mapping"
    );

    const int dev = cache.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();

    const uint32_t grid = static_cast<uint32_t>((num_tokens + 1) / 2);
    const float amax_floor = static_cast<float>(448.0 * scale_floor);
    const bool is_fp16 = (key.scalar_type() == torch::kHalf);

    if (slot_mapping.scalar_type() == torch::kInt64) {
        if (is_fp16) {
            sm121_write_fp8_kv_rows_kernel<int64_t, true><<<grid, 256, 0, st>>>(
                reinterpret_cast<const uint16_t*>(key_2d.data_ptr()),
                reinterpret_cast<const uint16_t*>(val_2d.data_ptr()),
                key_2d.stride(0), val_2d.stride(0),
                cache.data_ptr<uint8_t>(), cache.stride(0),
                slot_mapping.data_ptr<int64_t>(), cache.size(1), num_tokens, amax_floor
            );
        } else {
            sm121_write_fp8_kv_rows_kernel<int64_t, false><<<grid, 256, 0, st>>>(
                reinterpret_cast<const uint16_t*>(key_2d.data_ptr()),
                reinterpret_cast<const uint16_t*>(val_2d.data_ptr()),
                key_2d.stride(0), val_2d.stride(0),
                cache.data_ptr<uint8_t>(), cache.stride(0),
                slot_mapping.data_ptr<int64_t>(), cache.size(1), num_tokens, amax_floor
            );
        }
    } else {
        if (is_fp16) {
            sm121_write_fp8_kv_rows_kernel<int32_t, true><<<grid, 256, 0, st>>>(
                reinterpret_cast<const uint16_t*>(key_2d.data_ptr()),
                reinterpret_cast<const uint16_t*>(val_2d.data_ptr()),
                key_2d.stride(0), val_2d.stride(0),
                cache.data_ptr<uint8_t>(), cache.stride(0),
                slot_mapping.data_ptr<int32_t>(), cache.size(1), num_tokens, amax_floor
            );
        } else {
            sm121_write_fp8_kv_rows_kernel<int32_t, false><<<grid, 256, 0, st>>>(
                reinterpret_cast<const uint16_t*>(key_2d.data_ptr()),
                reinterpret_cast<const uint16_t*>(val_2d.data_ptr()),
                key_2d.stride(0), val_2d.stride(0),
                cache.data_ptr<uint8_t>(), cache.stride(0),
                slot_mapping.data_ptr<int32_t>(), cache.size(1), num_tokens, amax_floor
            );
        }
    }
}


// ============================================================================
// PART 12 (Wave 5C): Zero-SMEM Fused GDP Gated-RMSNorm + Swizzled MXFP8 and
//                    Zero-SMEM Fused FFN Clamped-ReLU2 + Swizzled MXFP8
// ============================================================================

template <bool kQuant, bool kNormBeforeGate>
__global__ void __launch_bounds__(256, 4) sm121_gdp_rmsnorm_gated_mxfp8_kernel(
    const uint16_t* __restrict__ x_ptr,
    int64_t x_row_stride,
    const uint16_t* __restrict__ gate_ptr,
    int64_t gate_row_stride,
    const uint16_t* __restrict__ weight_ptr,
    uint16_t* __restrict__ out_bf16_ptr,
    int64_t out_bf16_stride,
    [[maybe_unused]] uint8_t* __restrict__ out_fp8_ptr,
    [[maybe_unused]] uint8_t* __restrict__ out_scale_ptr,
    uint32_t num_rows,
    uint32_t padded_rows,
    uint32_t cols,
    uint32_t group_size,
    float eps,
    bool store_bf16
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t n_groups = cols >> 5;
    const uint32_t n_u4 = cols >> 3;
    const float inv_gs = (group_size == 128U) ? (1.0f / 128.0f) : (1.0f / 64.0f);
    const bool gs128 = (group_size == 128U);

    for (uint32_t row = blockIdx.x; row < padded_rows; row += gridDim.x) {
        if (row >= num_rows) {
            if constexpr (kQuant) {
                for (uint32_t g = tid; g < n_groups; g += blockDim.x) {
                    const size_t sf_off =
                        static_cast<size_t>(g & 3U) +
                        (static_cast<size_t>(g >> 2) << 9) +
                        (static_cast<size_t>(row & 31U) << 4) +
                        (static_cast<size_t>((row & 127U) >> 5) << 2) +
                        static_cast<size_t>(row >> 7) * (128ULL * static_cast<size_t>(n_groups));
                    out_scale_ptr[sf_off] = 0U;
                }
            }
            continue;
        }

        const uint16_t* xr = x_ptr + static_cast<size_t>(row) * static_cast<size_t>(x_row_stride);
        const uint16_t* gr = gate_ptr + static_cast<size_t>(row) * static_cast<size_t>(gate_row_stride);

        for (uint32_t c_u4 = tid; c_u4 < n_u4; c_u4 += blockDim.x) {
            const uint32_t col0 = c_u4 << 3;
            const uint4 xv = m5_load_bf16x8_safe(xr + col0);
            const uint4 gv = m5_load_bf16x8_safe(gr + col0);
            const uint4 wv = m5_load_bf16x8_safe(weight_ptr + col0);

            float xf[8], gf[8], wf[8];
            wide_unpack_bf16x8(xv, xf);
            wide_unpack_bf16x8(gv, gf);
            wide_unpack_bf16x8(wv, wf);

            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                gf[i] = m5_silu_f32(gf[i]);
                if constexpr (!kNormBeforeGate) {
                    xf[i] *= gf[i];
                }
                sq = fmaf(xf[i], xf[i], sq);
            }

            const uint32_t rem_lanes = n_u4 - (c_u4 & ~31U);
            const uint32_t shfl_mask = (rem_lanes >= 32U) ? 0xFFFFFFFFU : ((1U << rem_lanes) - 1U);
            if (gs128) {
                sq += __shfl_xor_sync(shfl_mask, sq, 8);
            }
            sq += __shfl_xor_sync(shfl_mask, sq, 4);
            sq += __shfl_xor_sync(shfl_mask, sq, 2);
            sq += __shfl_xor_sync(shfl_mask, sq, 1);
            const float rstd = rsqrtf(sq * inv_gs + eps);

            uint16_t ob[8];
            [[maybe_unused]] float yf[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float val = xf[i] * rstd * wf[i];
                if constexpr (kNormBeforeGate) {
                    val *= gf[i];
                }
                ob[i] = f32_to_bf16_u16(val);
                if constexpr (kQuant) {
                    yf[i] = bf16_u16_to_f32(ob[i]);
                }
            }

            if (store_bf16) {
                uint16_t* dst = out_bf16_ptr + static_cast<size_t>(row) * static_cast<size_t>(out_bf16_stride) + col0;
                if ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL) {
                    uint4 ov;
                    ov.x = static_cast<uint32_t>(ob[0]) | (static_cast<uint32_t>(ob[1]) << 16);
                    ov.y = static_cast<uint32_t>(ob[2]) | (static_cast<uint32_t>(ob[3]) << 16);
                    ov.z = static_cast<uint32_t>(ob[4]) | (static_cast<uint32_t>(ob[5]) << 16);
                    ov.w = static_cast<uint32_t>(ob[6]) | (static_cast<uint32_t>(ob[7]) << 16);
                    *reinterpret_cast<uint4*>(dst) = ov;
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dst[i] = ob[i];
                }
            }

            if constexpr (kQuant) {
                float amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    amax = fmaxf(amax, fabsf(yf[i]));
                }
                amax = fmaxf(amax, __shfl_xor_sync(shfl_mask, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(shfl_mask, amax, 1));

                const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFFU);
                const uint32_t mantissa = bits & 0x7FFFFFU;
                const int32_t round_up =
                    ((mantissa != 0U) && ((exponent != 0) || (mantissa > 0x400000U))) ? 1 : 0;
                const int32_t e8m0 = (exponent + round_up < 254) ? (exponent + round_up) : 254;
                const float inv_scale =
                    (e8m0 == 0) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254 - e8m0) << 23);

                const uint2 qv = wide_pack_f32x8_to_fp8_e4m3(yf, inv_scale);
                *reinterpret_cast<uint2*>(
                    out_fp8_ptr + static_cast<size_t>(row) * static_cast<size_t>(cols) + col0
                ) = qv;

                if ((c_u4 & 3U) == 0U) {
                    const uint32_t g = c_u4 >> 2;
                    const size_t sf_off =
                        static_cast<size_t>(g & 3U) +
                        (static_cast<size_t>(g >> 2) << 9) +
                        (static_cast<size_t>(row & 31U) << 4) +
                        (static_cast<size_t>((row & 127U) >> 5) << 2) +
                        static_cast<size_t>(row >> 7) * (128ULL * static_cast<size_t>(n_groups));
                    out_scale_ptr[sf_off] = static_cast<uint8_t>(e8m0);
                }
            }
        }
    }
}

void gdp_rmsnorm_gated_mxfp8_op(
    torch::Tensor x,
    torch::Tensor gate,
    torch::Tensor weight,
    std::optional<torch::Tensor> out_bf16,
    std::optional<torch::Tensor> out_fp8,
    std::optional<torch::Tensor> out_scale,
    double eps,
    int64_t group_size,
    bool norm_before_gate,
    bool quantize
) {
    TORCH_CHECK(
        x.is_cuda() && gate.is_cuda() && weight.is_cuda(),
        "gdp_rmsnorm_gated_mxfp8 inputs must be on CUDA"
    );
    TORCH_CHECK(
        x.dim() == 2 && gate.dim() == 2 && x.sizes() == gate.sizes() &&
            x.scalar_type() == torch::kBFloat16 && gate.scalar_type() == torch::kBFloat16 &&
            weight.scalar_type() == torch::kBFloat16 && weight.is_contiguous() &&
            x.stride(1) == 1 && gate.stride(1) == 1,
        "x and gate must be matching 2D row-contiguous bfloat16 tensors"
    );
    const int64_t rows = x.size(0);
    const int64_t cols = x.size(1);
    TORCH_CHECK(
        cols >= 128 && (cols % 128) == 0 && weight.numel() == cols &&
            (group_size == 64 || group_size == 128),
        "gdp_rmsnorm_gated_mxfp8 requires cols % 128 == 0 and group_size in {64, 128}"
    );
    if (rows == 0) return;

    const bool store_bf16 = out_bf16.has_value();
    TORCH_CHECK(store_bf16 || quantize, "gdp_rmsnorm_gated_mxfp8 requires out_bf16 or quantize");
    uint16_t* bf16_ptr = nullptr;
    int64_t bf16_stride = 0;
    if (store_bf16) {
        TORCH_CHECK(
            out_bf16->is_cuda() && out_bf16->scalar_type() == torch::kBFloat16 &&
                out_bf16->sizes() == x.sizes() && out_bf16->stride(1) == 1,
            "out_bf16 shape/dtype mismatch"
        );
        bf16_ptr = reinterpret_cast<uint16_t*>(out_bf16->data_ptr());
        bf16_stride = out_bf16->stride(0);
    }

    const int64_t padded_rows = quantize ? (((rows + 127) / 128) * 128) : rows;
    uint8_t* fp8_ptr = nullptr;
    uint8_t* sc_ptr = nullptr;
    if (quantize) {
        TORCH_CHECK(
            out_fp8.has_value() && out_scale.has_value() &&
                out_fp8->is_cuda() && out_scale->is_cuda() &&
                out_fp8->is_contiguous() && out_scale->is_contiguous() &&
                out_fp8->sizes() == x.sizes() && out_fp8->element_size() == 1 &&
                out_scale->scalar_type() == torch::kUInt8 &&
                out_scale->numel() == padded_rows * (cols / 32),
            "out_fp8 / out_scale shape mismatch for F8_128x4 MXFP8"
        );
        fp8_ptr = reinterpret_cast<uint8_t*>(out_fp8->data_ptr());
        sc_ptr = out_scale->data_ptr<uint8_t>();
    }

    const int dev = x.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();

    // Exact multiple of 16 lanes (32-aligned warps): 96 threads for K=768, 192 for K=1536, max 256.
    const uint32_t raw_threads = static_cast<uint32_t>(cols >> 3);
    const uint32_t threads = (raw_threads <= 96U) ? 96U : ((raw_threads <= 192U) ? 192U : 256U);
    const uint32_t grid = static_cast<uint32_t>(std::min<int64_t>(padded_rows, 4096));

    auto launch = [&](auto q_tag, auto nbg_tag) {
        constexpr bool kQ = decltype(q_tag)::value;
        constexpr bool kNbg = decltype(nbg_tag)::value;
        sm121_gdp_rmsnorm_gated_mxfp8_kernel<kQ, kNbg><<<grid, threads, 0, st>>>(
            reinterpret_cast<const uint16_t*>(x.data_ptr()),
            x.stride(0),
            reinterpret_cast<const uint16_t*>(gate.data_ptr()),
            gate.stride(0),
            reinterpret_cast<const uint16_t*>(weight.data_ptr()),
            bf16_ptr,
            bf16_stride,
            fp8_ptr,
            sc_ptr,
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(padded_rows),
            static_cast<uint32_t>(cols),
            static_cast<uint32_t>(group_size),
            static_cast<float>(eps),
            store_bf16
        );
    };

    if (quantize) {
        if (norm_before_gate) launch(std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{});
    } else {
        if (norm_before_gate) launch(std::false_type{}, std::true_type{});
        else launch(std::false_type{}, std::false_type{});
    }
}

__global__ void __launch_bounds__(256, 4) sm121_clamped_relu2_mxfp8_kernel(
    const uint16_t* __restrict__ x_ptr,
    int64_t x_row_stride,
    uint8_t* __restrict__ out_fp8_ptr,
    uint8_t* __restrict__ out_scale_ptr,
    uint32_t num_rows,
    uint32_t padded_rows,
    uint32_t cols,
    float clamp_scale,
    float inv_clamp_scale
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t n_groups = cols >> 5;
    const uint32_t n_u4 = cols >> 3;

    for (uint32_t row = blockIdx.x; row < padded_rows; row += gridDim.x) {
        if (row >= num_rows) {
            for (uint32_t g = tid; g < n_groups; g += 256U) {
                const size_t sf_off =
                    static_cast<size_t>(g & 3U) +
                    (static_cast<size_t>(g >> 2) << 9) +
                    (static_cast<size_t>(row & 31U) << 4) +
                    (static_cast<size_t>((row & 127U) >> 5) << 2) +
                    static_cast<size_t>(row >> 7) * (128ULL * static_cast<size_t>(n_groups));
                out_scale_ptr[sf_off] = 0U;
            }
            continue;
        }

        const uint16_t* xr = x_ptr + static_cast<size_t>(row) * static_cast<size_t>(x_row_stride);
        for (uint32_t c_u4 = tid; c_u4 < n_u4; c_u4 += 256U) {
            const uint32_t col0 = c_u4 << 3;
            const uint4 xv = m5_load_bf16x8_safe(xr + col0);
            float xf[8];
            wide_unpack_bf16x8(xv, xf);

            float yf[8];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                // Match mlp.py::_clamped_relu2_kernel exact BF16 intermediate rounding point!
                const float clamped = clamp_scale * tanhf(xf[i] * inv_clamp_scale);
                const float r = (clamped > 0.0f) ? clamped : 0.0f;
                const uint16_t ob = f32_to_bf16_u16(r * r);
                yf[i] = bf16_u16_to_f32(ob);
                amax = fmaxf(amax, yf[i]);
            }
            const uint32_t rem_lanes = n_u4 - (c_u4 & ~31U);
            const uint32_t shfl_mask = (rem_lanes >= 32U) ? 0xFFFFFFFFU : ((1U << rem_lanes) - 1U);
            amax = fmaxf(amax, __shfl_xor_sync(shfl_mask, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(shfl_mask, amax, 1));

            const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
            const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFFU);
            const uint32_t mantissa = bits & 0x7FFFFFU;
            const int32_t round_up =
                ((mantissa != 0U) && ((exponent != 0) || (mantissa > 0x400000U))) ? 1 : 0;
            const int32_t e8m0 = (exponent + round_up < 254) ? (exponent + round_up) : 254;
            const float inv_scale =
                (e8m0 == 0) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254 - e8m0) << 23);

            const uint2 qv = wide_pack_f32x8_to_fp8_e4m3(yf, inv_scale);
            *reinterpret_cast<uint2*>(
                out_fp8_ptr + static_cast<size_t>(row) * static_cast<size_t>(cols) + col0
            ) = qv;

            if ((c_u4 & 3U) == 0U) {
                const uint32_t g = c_u4 >> 2;
                const size_t sf_off =
                    static_cast<size_t>(g & 3U) +
                    (static_cast<size_t>(g >> 2) << 9) +
                    (static_cast<size_t>(row & 31U) << 4) +
                    (static_cast<size_t>((row & 127U) >> 5) << 2) +
                    static_cast<size_t>(row >> 7) * (128ULL * static_cast<size_t>(n_groups));
                out_scale_ptr[sf_off] = static_cast<uint8_t>(e8m0);
            }
        }
    }
}

void clamped_relu2_mxfp8_op(
    torch::Tensor x,
    torch::Tensor out_fp8,
    torch::Tensor out_scale,
    double clamp_scale
) {
    TORCH_CHECK(
        x.is_cuda() && out_fp8.is_cuda() && out_scale.is_cuda(),
        "clamped_relu2_mxfp8 tensors must be on CUDA"
    );
    TORCH_CHECK(
        x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.stride(1) == 1,
        "x must be 2D row-contiguous bfloat16"
    );
    const int64_t rows = x.size(0);
    const int64_t cols = x.size(1);
    TORCH_CHECK(
        cols >= 128 && (cols % 128) == 0 && clamp_scale > 0.0,
        "clamped_relu2_mxfp8 requires cols % 128 == 0 and clamp_scale > 0"
    );
    if (rows == 0) return;

    const int64_t padded_rows = ((rows + 127) / 128) * 128;
    TORCH_CHECK(
        out_fp8.is_contiguous() && out_scale.is_contiguous() &&
            out_fp8.sizes() == x.sizes() && out_fp8.element_size() == 1 &&
            out_scale.scalar_type() == torch::kUInt8 &&
            out_scale.numel() == padded_rows * (cols / 32),
        "out_fp8 / out_scale shape mismatch for F8_128x4 MXFP8"
    );

    const int dev = x.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();

    const uint32_t grid = static_cast<uint32_t>(std::min<int64_t>(padded_rows, 4096));
    const float cs = static_cast<float>(clamp_scale);
    sm121_clamped_relu2_mxfp8_kernel<<<grid, 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(x.data_ptr()),
        x.stride(0),
        reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
        out_scale.data_ptr<uint8_t>(),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(padded_rows),
        static_cast<uint32_t>(cols),
        cs,
        1.0f / cs
    );
}


template <bool kQuant, bool kHasNorm>
__global__ void __launch_bounds__(256, 4) sm121_mtp_dual_rmsnorm_cat_mxfp8_kernel(
    const uint16_t* __restrict__ e_ptr,
    int64_t e_row_stride,
    const uint16_t* __restrict__ h_ptr,
    int64_t h_row_stride,
    const uint16_t* __restrict__ nw_e_ptr,
    const uint16_t* __restrict__ nw_h_ptr,
    uint16_t* __restrict__ out_bf16_ptr,
    int64_t out_bf16_stride,
    uint8_t* __restrict__ out_fp8_ptr,
    uint8_t* __restrict__ out_scale_ptr,
    uint32_t num_rows,
    uint32_t padded_rows,
    uint32_t half_cols,
    float inv_half_cols,
    float eps,
    bool store_bf16
) {
    __shared__ float s_warp_sq[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t half_idx = tid >> 7;      // 0 -> inputs_embeds, 1 -> hidden_states
    const uint32_t sub_tid = tid & 127U;     // 0..127 (4 warps per half)
    const uint32_t out_cols = half_cols << 1;
    const uint32_t n_groups = out_cols >> 5;
    const uint32_t half_groups = half_cols >> 5;
    const uint32_t half_u4 = half_cols >> 3;

    for (uint32_t row = blockIdx.x; row < padded_rows; row += gridDim.x) {
        if (row >= num_rows) {
            if constexpr (kQuant) {
                for (uint32_t g = tid; g < n_groups; g += 256U) {
                    const size_t sf_off =
                        static_cast<size_t>(g & 3U) +
                        (static_cast<size_t>(g >> 2) << 9) +
                        (static_cast<size_t>(row & 31U) << 4) +
                        (static_cast<size_t>((row & 127U) >> 5) << 2) +
                        static_cast<size_t>(row >> 7) * (128ULL * static_cast<size_t>(n_groups));
                    out_scale_ptr[sf_off] = 0U;
                }
            }
            continue;
        }

        const uint16_t* src = (half_idx == 0U)
            ? (e_ptr + static_cast<size_t>(row) * static_cast<size_t>(e_row_stride))
            : (h_ptr + static_cast<size_t>(row) * static_cast<size_t>(h_row_stride));
        const uint16_t* nw = (half_idx == 0U) ? nw_e_ptr : nw_h_ptr;

        auto emit_vec8 = [&](uint32_t c_u4, const uint4& xv, float rstd) {
            const uint32_t col_local = c_u4 << 3;
            const uint32_t col_global = half_idx * half_cols + col_local;
            float xf[8];
            wide_unpack_bf16x8(xv, xf);

            float wf[8];
            if constexpr (kHasNorm) {
                const uint4 wv = m5_load_bf16x8_safe(nw + col_local);
                wide_unpack_bf16x8(wv, wf);
            }

            uint16_t ob[8];
            [[maybe_unused]] float yf[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float val = kHasNorm ? (xf[i] * rstd * wf[i]) : xf[i];
                ob[i] = f32_to_bf16_u16(val);
                if constexpr (kQuant) {
                    yf[i] = bf16_u16_to_f32(ob[i]);
                }
            }

            if (store_bf16) {
                uint16_t* dst =
                    out_bf16_ptr + static_cast<size_t>(row) * static_cast<size_t>(out_bf16_stride) + col_global;
                if ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL) {
                    uint4 ov;
                    ov.x = static_cast<uint32_t>(ob[0]) | (static_cast<uint32_t>(ob[1]) << 16);
                    ov.y = static_cast<uint32_t>(ob[2]) | (static_cast<uint32_t>(ob[3]) << 16);
                    ov.z = static_cast<uint32_t>(ob[4]) | (static_cast<uint32_t>(ob[5]) << 16);
                    ov.w = static_cast<uint32_t>(ob[6]) | (static_cast<uint32_t>(ob[7]) << 16);
                    *reinterpret_cast<uint4*>(dst) = ov;
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dst[i] = ob[i];
                }
            }

            if constexpr (kQuant) {
                const uint32_t rem_lanes = half_u4 - (c_u4 & ~31U);
                const uint32_t shfl_mask = (rem_lanes >= 32U) ? 0xFFFFFFFFU : ((1U << rem_lanes) - 1U);
                float amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    amax = fmaxf(amax, fabsf(yf[i]));
                }
                amax = fmaxf(amax, __shfl_xor_sync(shfl_mask, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(shfl_mask, amax, 1));

                const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFFU);
                const uint32_t mantissa = bits & 0x7FFFFFU;
                const int32_t round_up =
                    ((mantissa != 0U) && ((exponent != 0) || (mantissa > 0x400000U))) ? 1 : 0;
                const int32_t e8m0 = (exponent + round_up < 254) ? (exponent + round_up) : 254;
                const float inv_scale =
                    (e8m0 == 0) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254 - e8m0) << 23);

                const uint2 qv = wide_pack_f32x8_to_fp8_e4m3(yf, inv_scale);
                *reinterpret_cast<uint2*>(
                    out_fp8_ptr + static_cast<size_t>(row) * static_cast<size_t>(out_cols) + col_global
                ) = qv;

                if ((c_u4 & 3U) == 0U) {
                    const uint32_t g = half_idx * half_groups + (c_u4 >> 2);
                    const size_t sf_off =
                        static_cast<size_t>(g & 3U) +
                        (static_cast<size_t>(g >> 2) << 9) +
                        (static_cast<size_t>(row & 31U) << 4) +
                        (static_cast<size_t>((row & 127U) >> 5) << 2) +
                        static_cast<size_t>(row >> 7) * (128ULL * static_cast<size_t>(n_groups));
                    out_scale_ptr[sf_off] = static_cast<uint8_t>(e8m0);
                }
            }
        };

        if (half_cols == 3072U) {
            // Single-read register-cached fast path for ML5 D=3072 (3 x uint4 = 24 BF16/thread).
            const uint4 v0 = m5_load_bf16x8_safe(src + (sub_tid << 3));
            const uint4 v1 = m5_load_bf16x8_safe(src + ((sub_tid + 128U) << 3));
            const uint4 v2 = m5_load_bf16x8_safe(src + ((sub_tid + 256U) << 3));
            float rstd = 1.0f;
            if constexpr (kHasNorm) {
                float sq = 0.0f;
                auto acc_sq = [&](const uint4& v) {
                    float f[8];
                    wide_unpack_bf16x8(v, f);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sq = fmaf(f[i], f[i], sq);
                };
                acc_sq(v0);
                acc_sq(v1);
                acc_sq(v2);
                sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 16);
                sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 8);
                sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 4);
                sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 2);
                sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 1);
                if (lane == 0U) s_warp_sq[warp] = sq;
                __syncthreads();
                const uint32_t w0 = half_idx << 2;
                const float total_sq =
                    (s_warp_sq[w0] + s_warp_sq[w0 + 1U]) + (s_warp_sq[w0 + 2U] + s_warp_sq[w0 + 3U]);
                rstd = rsqrtf(total_sq * (1.0f / 3072.0f) + eps);
            }
            emit_vec8(sub_tid, v0, rstd);
            emit_vec8(sub_tid + 128U, v1, rstd);
            emit_vec8(sub_tid + 256U, v2, rstd);
            if constexpr (kHasNorm) {
                __syncthreads();
            }
        } else {
            float rstd = 1.0f;
            if constexpr (kHasNorm) {
                float sq = 0.0f;
                for (uint32_t c_u4 = sub_tid; c_u4 < half_u4; c_u4 += 128U) {
                    const uint4 xv = m5_load_bf16x8_safe(src + (c_u4 << 3));
                    float xf[8];
                    wide_unpack_bf16x8(xv, xf);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sq = fmaf(xf[i], xf[i], sq);
                }
                sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 16);
                sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 8);
                sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 4);
                sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 2);
                sq += __shfl_xor_sync(0xFFFFFFFFU, sq, 1);
                if (lane == 0U) s_warp_sq[warp] = sq;
                __syncthreads();
                const uint32_t w0 = half_idx << 2;
                const float total_sq =
                    (s_warp_sq[w0] + s_warp_sq[w0 + 1U]) + (s_warp_sq[w0 + 2U] + s_warp_sq[w0 + 3U]);
                rstd = rsqrtf(total_sq * inv_half_cols + eps);
            }
            for (uint32_t c_u4 = sub_tid; c_u4 < half_u4; c_u4 += 128U) {
                const uint4 xv = m5_load_bf16x8_safe(src + (c_u4 << 3));
                emit_vec8(c_u4, xv, rstd);
            }
            if constexpr (kHasNorm) {
                __syncthreads();
            }
        }
    }
}

void mtp_dual_rmsnorm_cat_mxfp8_op(
    torch::Tensor inputs_embeds,
    torch::Tensor hidden_states,
    std::optional<torch::Tensor> norm_e_weight,
    std::optional<torch::Tensor> norm_h_weight,
    std::optional<torch::Tensor> out_bf16,
    std::optional<torch::Tensor> out_fp8,
    std::optional<torch::Tensor> out_scale,
    double eps,
    bool quantize
) {
    TORCH_CHECK(
        inputs_embeds.is_cuda() && hidden_states.is_cuda(),
        "mtp_dual_rmsnorm_cat_mxfp8 inputs must be on CUDA"
    );
    TORCH_CHECK(
        inputs_embeds.dim() == 2 && hidden_states.dim() == 2 &&
            inputs_embeds.sizes() == hidden_states.sizes() &&
            inputs_embeds.scalar_type() == torch::kBFloat16 &&
            hidden_states.scalar_type() == torch::kBFloat16 &&
            inputs_embeds.stride(1) == 1 && hidden_states.stride(1) == 1,
        "inputs_embeds and hidden_states must be matching 2D row-contiguous bfloat16 tensors"
    );
    const int64_t rows = inputs_embeds.size(0);
    const int64_t half_cols = inputs_embeds.size(1);
    const int64_t out_cols = half_cols * 2;
    TORCH_CHECK(
        half_cols >= 64 && (half_cols % 64) == 0 && (out_cols % 128) == 0,
        "mtp_dual_rmsnorm_cat_mxfp8 requires half_cols % 64 == 0 and (2 * half_cols) % 128 == 0"
    );

    const bool has_norm = norm_e_weight.has_value() || norm_h_weight.has_value();
    const uint16_t* nw_e_ptr = nullptr;
    const uint16_t* nw_h_ptr = nullptr;
    if (has_norm) {
        TORCH_CHECK(
            norm_e_weight.has_value() && norm_h_weight.has_value() &&
                norm_e_weight->is_cuda() && norm_h_weight->is_cuda() &&
                norm_e_weight->is_contiguous() && norm_h_weight->is_contiguous() &&
                norm_e_weight->scalar_type() == torch::kBFloat16 &&
                norm_h_weight->scalar_type() == torch::kBFloat16 &&
                norm_e_weight->numel() == half_cols && norm_h_weight->numel() == half_cols,
            "norm_e_weight and norm_h_weight must be contiguous CUDA bfloat16[half_cols]"
        );
        nw_e_ptr = reinterpret_cast<const uint16_t*>(norm_e_weight->data_ptr());
        nw_h_ptr = reinterpret_cast<const uint16_t*>(norm_h_weight->data_ptr());
    }
    if (rows == 0) return;

    const bool store_bf16 = out_bf16.has_value();
    TORCH_CHECK(store_bf16 || quantize, "mtp_dual_rmsnorm_cat_mxfp8 requires out_bf16 or quantize");
    uint16_t* bf16_ptr = nullptr;
    int64_t bf16_stride = 0;
    if (store_bf16) {
        TORCH_CHECK(
            out_bf16->is_cuda() && out_bf16->scalar_type() == torch::kBFloat16 &&
                out_bf16->dim() == 2 && out_bf16->size(0) == rows &&
                out_bf16->size(1) == out_cols && out_bf16->stride(1) == 1,
            "out_bf16 shape/dtype mismatch"
        );
        bf16_ptr = reinterpret_cast<uint16_t*>(out_bf16->data_ptr());
        bf16_stride = out_bf16->stride(0);
    }

    const int64_t padded_rows = quantize ? (((rows + 127) / 128) * 128) : rows;
    uint8_t* fp8_ptr = nullptr;
    uint8_t* sc_ptr = nullptr;
    if (quantize) {
        TORCH_CHECK(
            out_fp8.has_value() && out_scale.has_value() &&
                out_fp8->is_cuda() && out_scale->is_cuda() &&
                out_fp8->is_contiguous() && out_scale->is_contiguous() &&
                out_fp8->dim() == 2 && out_fp8->size(0) == rows &&
                out_fp8->size(1) == out_cols && out_fp8->element_size() == 1 &&
                out_scale->scalar_type() == torch::kUInt8 &&
                out_scale->numel() == padded_rows * (out_cols / 32),
            "out_fp8 / out_scale shape mismatch for F8_128x4 MXFP8"
        );
        fp8_ptr = reinterpret_cast<uint8_t*>(out_fp8->data_ptr());
        sc_ptr = out_scale->data_ptr<uint8_t>();
    }

    const int dev = inputs_embeds.get_device();
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(dev).stream();
    const uint32_t grid = static_cast<uint32_t>(std::min<int64_t>(padded_rows, 4096));

    auto launch = [&](auto q_tag, auto n_tag) {
        constexpr bool kQ = decltype(q_tag)::value;
        constexpr bool kN = decltype(n_tag)::value;
        sm121_mtp_dual_rmsnorm_cat_mxfp8_kernel<kQ, kN><<<grid, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(inputs_embeds.data_ptr()),
            inputs_embeds.stride(0),
            reinterpret_cast<const uint16_t*>(hidden_states.data_ptr()),
            hidden_states.stride(0),
            nw_e_ptr,
            nw_h_ptr,
            bf16_ptr,
            bf16_stride,
            fp8_ptr,
            sc_ptr,
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(padded_rows),
            static_cast<uint32_t>(half_cols),
            1.0f / static_cast<float>(half_cols),
            static_cast<float>(eps),
            store_bf16
        );
    };

    if (quantize) {
        if (has_norm) launch(std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{});
    } else {
        if (has_norm) launch(std::false_type{}, std::true_type{});
        else launch(std::false_type{}, std::false_type{});
    }
}

} // namespace
} // namespace spark_m5nano

TORCH_LIBRARY(m5nano_sm121, m) {
    m.def(
        "moe_reserve_workspace(int max_tokens, int num_experts, int top_k, int hidden_dim, int inter_dim, Device device) -> ()",
        &spark_m5nano::moe_reserve_workspace_op
    );
    m.def(
        "moe_mxfp4_forward(Tensor(a!) output, Tensor hidden_states, Tensor? a1q_scale, Tensor w1, Tensor w1_scale, Tensor w2, Tensor w2_scale, Tensor topk_weights, Tensor topk_ids, float clamp_scale) -> ()"
    );
    m.def(
        "cake_gdp_mtp(Tensor q, Tensor k, Tensor v, Tensor(a!) ssm_state, Tensor read_slots, Tensor a_log, Tensor decay, Tensor dt_bias, Tensor beta_updates, Tensor? snapshot_slots, Tensor? query_start_loc, Tensor(b!) output, float lower_bound, bool has_lower_bound, Tensor? ytree_ctrl=None) -> ()"
    );
    m.def(
        "gdp_prefill_in_pool(Tensor q, Tensor k, Tensor v, Tensor decay, Tensor beta_logits, Tensor a_log, Tensor dt_bias, Tensor(a!) ssm_state, Tensor state_indices, Tensor? has_initial_state, Tensor cu_seqlens, Tensor(b!) out, float lower_bound, bool has_lower_bound, Tensor? checkpoint_offsets=None, Tensor? checkpoint_state_indices=None, Tensor? checkpoint_indptr=None) -> ()"
    );
    m.def(
        "mxfp4_linear(Tensor x, Tensor weight, Tensor weight_scale, Tensor(a!) output) -> ()"
    );
    m.def(
        "wide_write_read_rmsnorm_mxfp8(Tensor streams, Tensor? update, Tensor? extra_update, Tensor? write_logit, Tensor? retention_logit, float max_forget, Tensor read_logit1, Tensor weight1, float eps1, bool store_normed1, bool quantize1, Tensor(a!) out1, Tensor(b!) q1, Tensor(c!) scale1, Tensor? read_logit2, Tensor? weight2, float eps2, bool store_normed2, bool quantize2, Tensor(d!) out2, Tensor(e!) q2, Tensor(f!) scale2, Tensor(g!) new_streams, Tensor? glp_dirs=None, Tensor? glp_alphas=None, Tensor? glp_rows=None) -> ()"
    );
    m.def(
        "sparse_mqa_reserve_workspace(int max_tokens, int max_heads, Device device) -> ()",
        &spark_m5nano::sparse_mqa_reserve_workspace_op
    );
    m.def(
        "sparse_mqa_fp8_decode(Tensor q, Tensor kv, Tensor indices, Tensor? topk_length, Tensor(a!) out, float sm_scale) -> ()"
    );
    m.def(
        "lm_head_reserve_screen_workspace(int max_rows, int local_vocab, Device device) -> ()",
        &spark_m5nano::lm_head_reserve_screen_workspace_op
    );
    m.def(
        "lm_head_build_exact_screen(Tensor weight_bf16) -> Tensor"
    );
    m.def(
        "lm_head_exact_screen_argmax(Tensor x_bf16, Tensor weight_bf16, Tensor screen_buf, int vocab_start, Tensor(a!) out_max_logit, Tensor(b!) out_best_id) -> ()"
    );
    m.def(
        "mxfp8_small_m_gemv(Tensor? x_bf16, Tensor? q_fp8, Tensor? q_scale, Tensor weight, Tensor weight_scale, Tensor? bias, Tensor(a!) output) -> ()"
    );
    m.def(
        "dsa_indexer_reserve_workspace(int score_budget_bytes, Device device) -> ()",
        &spark_m5nano::dsa_indexer_reserve_workspace_op
    );
    m.def(
        "dsa_indexer_score_4h_prefill(Tensor q_fp8, Tensor weights, Tensor k_quant, Tensor k_scale, Tensor cu_seqlen_ks, Tensor cu_seqlen_ke) -> Tensor"
    );
    m.def(
        "dsa_indexer_topk_prefill(Tensor scores, Tensor cu_seqlen_ks, Tensor cu_seqlen_ke, Tensor(a!) out_indices, int topk_tokens) -> ()"
    );
    m.def(
        "bf16_small_m_gemv(Tensor x_bf16, Tensor weight, Tensor? bias, Tensor? norm_weight, Tensor? gate, float eps, int group_size, int norm_mode, Tensor(a!) output) -> ()"
    );
    m.def(
        "bf16_dual_gemv(Tensor x_bf16, Tensor w0, Tensor w1, Tensor(a!) out0, Tensor(a!) out1) -> ()"
    );
    m.def(
        "sparse_mqa_fp8_prefill(Tensor q, Tensor kv, Tensor indices, Tensor? topk_length, Tensor(a!) out, float sm_scale) -> ()"
    );
    m.def(
        "gdp_conv_wy_prefill_in_pool(Tensor raw_mixed_qkv, Tensor conv_weight, Tensor(a!) conv_state, Tensor decay, Tensor beta_logits, Tensor a_log, Tensor dt_bias, Tensor(b!) ssm_state, Tensor state_indices, Tensor? has_initial_state, Tensor cu_seqlens, Tensor(c!) out, float lower_bound, bool has_lower_bound, int null_state_idx, Tensor? checkpoint_offsets=None, Tensor? checkpoint_state_indices=None, Tensor? checkpoint_indptr=None, Tensor? checkpoint_query_indices=None) -> ()"
    );
    m.def(
        "strided_rmsnorm_bf16(Tensor(a!) out, Tensor input, Tensor weight, float eps) -> ()"
    );
    m.def(
        "strided_fused_add_rmsnorm_bf16(Tensor(a!) out, Tensor input, Tensor(b!) residual, Tensor weight, float eps) -> ()"
    );
    m.def(
        "mtp_stoch_draft_reduce(Tensor blk_raw_max, Tensor blk_best_id, Tensor blk_s_max, Tensor blk_s_sum, Tensor(a!) stats_out) -> ()"
    );
    m.def(
        "mtp_stoch_draft_combine(Tensor(a!) sampled_out, Tensor(b!) shard_maxes, Tensor(c!) shard_sums, Tensor(d!) primary_probs, Tensor(e!) runner_up_ids, Tensor(f!) runner_up_probs, Tensor(g!) stoch_has_q, Tensor(h!) stoch_draft_tok, Tensor(i!) stoch_q_drawn, Tensor(j!) stoch_q_ids, Tensor(k!) stoch_q_probs, Tensor gathered_stats, Tensor sample_src_positions, Tensor idx_mapping, Tensor draft_step, Tensor temperature, Tensor top_p, Tensor top_k, Tensor min_p, Tensor seeds, Tensor? stoch_eligible, int vocab_size, bool enable_stoch, bool store_runner_up) -> ()"
    );
    m.def(
        "mtp_stoch_clear_mask(Tensor(a!) stoch_has_q, Tensor idx_mapping, Tensor? copy_int_state, int copy_state_stride, int clear_from_step, bool copy_only) -> ()"
    );
    m.def(
        "safeprefix_reserve_workspace(int max_rows, int max_reqs, Device device) -> ()",
        &spark_m5nano::safeprefix_reserve_workspace_op
    );
    m.def(
        "safeprefix_workspace_row_p_draft(int num_rows, Device device) -> Tensor",
        &spark_m5nano::safeprefix_workspace_row_p_draft_op
    );
    m.def(
        "safeprefix_need_tail_sync(Device device) -> bool",
        &spark_m5nano::safeprefix_need_tail_sync_op
    );
    m.def(
        "safeprefix_sync_stats(Device device, bool reset=False) -> (int, int)",
        &spark_m5nano::safeprefix_sync_stats_op
    );
    m.def(
        "safeprefix_topp_pack(Tensor local_logits, Tensor? draft_sampled, Tensor expanded_idx_mapping, Tensor temperature, int vocab_start, int local_vocab, Tensor(a!) packed_out) -> ()"
    );
    m.def(
        "safeprefix_topp_verify_merge(Tensor(a!) sampled_out, Tensor(b!) num_sampled_out, Tensor gathered_packed, Tensor? draft_sampled, Tensor cu_num_logits, Tensor pos, Tensor idx_mapping, Tensor? dead_row_cut, Tensor temperature, Tensor top_p, Tensor top_k, Tensor min_p, Tensor seeds, Tensor? stoch_has_q, Tensor? stoch_draft_tok, Tensor? stoch_q_drawn, Tensor? stoch_q_ids, Tensor? stoch_q_probs, int vocab_size) -> ()"
    );
    m.def(
        "safeprefix_tail_radix_hist(Tensor local_logits, Tensor? draft_sampled, Tensor expanded_idx_mapping, Tensor temperature, Tensor top_k, int vocab_start, int local_vocab, int vocab_size, int pass_kind, int round_idx, Tensor(a!) hist_out) -> ()"
    );
    m.def(
        "safeprefix_tail_radix_update(Tensor gathered_hist, Tensor expanded_idx_mapping, Tensor top_p, Tensor top_k, Tensor min_p, int vocab_size, int my_tp_rank, int pass_kind, int round_idx) -> ()"
    );
    m.def(
        "safeprefix_tail_draft_prob(Tensor local_logits, Tensor? draft_sampled, Tensor expanded_idx_mapping, Tensor temperature, Tensor top_k, int vocab_start, int local_vocab, int vocab_size, Tensor(a!) draft_p_local) -> ()"
    );
    m.def(
        "safeprefix_tail_verify_gumbel(Tensor(a!) sampled_out, Tensor(b!) num_sampled_out, Tensor(c!) gumbel_pair_out, Tensor gathered_draft_p, Tensor local_logits, Tensor? draft_sampled, Tensor cu_num_logits, Tensor pos, Tensor idx_mapping, Tensor? dead_row_cut, Tensor temperature, Tensor top_k, Tensor seeds, Tensor? stoch_has_q, Tensor? stoch_draft_tok, Tensor? stoch_q_drawn, Tensor? stoch_q_ids, Tensor? stoch_q_probs, int vocab_start, int local_vocab, int vocab_size) -> ()"
    );
    m.def(
        "safeprefix_tail_commit(Tensor(a!) sampled_out, Tensor num_sampled_out, Tensor gathered_gumbel) -> ()"
    );
    m.def(
        "vocab_embed_masked_bf16(Tensor input_ids, Tensor weight, Tensor(a!) dst, int vocab_start, int vocab_end, int valid_rows) -> ()"
    );
    m.def(
        "tp2_rank_order_sum_bf16(Tensor src0, Tensor src1, Tensor(a!) dst, int repeat_streams=1) -> ()"
    );
    m.def(
        "moe_mxfp4_banded_prep_w1(Tensor hidden_states, Tensor? a1q_scale, Tensor w1, Tensor w1_scale, Tensor w2, Tensor topk_weights, Tensor topk_ids, float clamp_scale) -> bool"
    );
    m.def(
        "moe_mxfp4_banded_w2(Tensor(a!) own_band, Tensor(b!) peer_band, Tensor w2_scale, int band_idx, int own_start, int own_end, int peer_start, int peer_end) -> ()"
    );
    m.def(
        "tp2_3band_sum_rmsnorm_bf16(Tensor s0_b0, Tensor s0_b1, Tensor s0_b2, Tensor s1_b0, Tensor s1_b1, Tensor s1_b2, Tensor norm_weight, Tensor(a!) dst, float eps) -> ()"
    );
    m.def(
        "write_fp8_kv_rows(Tensor key, Tensor value, Tensor(a!) cache, Tensor slot_mapping, float scale_floor=0.0) -> ()"
    );
    m.def(
        "gdp_rmsnorm_gated_mxfp8(Tensor x, Tensor gate, Tensor weight, Tensor(a!)? out_bf16, Tensor(b!)? out_fp8, Tensor(c!)? out_scale, float eps, int group_size, bool norm_before_gate, bool quantize) -> ()"
    );
    m.def(
        "clamped_relu2_mxfp8(Tensor x, Tensor(a!) out_fp8, Tensor(b!) out_scale, float clamp_scale) -> ()"
    );
    m.def(
        "mtp_dual_rmsnorm_cat_mxfp8(Tensor inputs_embeds, Tensor hidden_states, Tensor? norm_e_weight, Tensor? norm_h_weight, Tensor(a!)? out_bf16, Tensor(b!)? out_fp8, Tensor(c!)? out_scale, float eps, bool quantize) -> ()"
    );
    m.def(
        "moe_pack_w2_col(Tensor(a!) dst_w2_col, Tensor(b!) dst_w2_col_scale, Tensor src_w2_row, Tensor src_w2_scale) -> ()"
    );
    m.def(
        "mtp_q2_build_draft_head(Tensor weight_bf16) -> Tensor"
    );
    m.def(
        "mtp_q2_draft_block_stats(Tensor x_bf16, Tensor weight_bf16, Tensor q2_buf, Tensor idx_mapping, Tensor temperature, int vocab_start, Tensor(a!) blk_raw_max, Tensor(b!) blk_best_id, Tensor(c!) blk_s_max, Tensor(d!) blk_s_sum) -> ()"
    );
}

TORCH_LIBRARY_IMPL(m5nano_sm121, CUDA, m) {
    m.impl("moe_mxfp4_forward", &spark_m5nano::moe_mxfp4_forward_op);
    m.impl("cake_gdp_mtp", &spark_m5nano::cake_gdp_mtp_op);
    m.impl("gdp_prefill_in_pool", &spark_m5nano::gdp_prefill_in_pool_op);
    m.impl("mxfp4_linear", &spark_m5nano::mxfp4_linear_op);
    m.impl("wide_write_read_rmsnorm_mxfp8", &spark_m5nano::wide_write_read_rmsnorm_mxfp8_op);
    m.impl("sparse_mqa_fp8_decode", &spark_m5nano::sparse_mqa_fp8_decode_op);
    m.impl("lm_head_build_exact_screen", &spark_m5nano::lm_head_build_exact_screen_op);
    m.impl("lm_head_exact_screen_argmax", &spark_m5nano::lm_head_exact_screen_argmax_op);
    m.impl("mxfp8_small_m_gemv", &spark_m5nano::mxfp8_small_m_gemv_op);
    m.impl("dsa_indexer_score_4h_prefill", &spark_m5nano::dsa_indexer_score_4h_prefill_op);
    m.impl("dsa_indexer_topk_prefill", &spark_m5nano::dsa_indexer_topk_prefill_op);
    m.impl("bf16_small_m_gemv", &spark_m5nano::bf16_small_m_gemv_op);
    m.impl("bf16_dual_gemv", &spark_m5nano::bf16_dual_gemv_op);
    m.impl("sparse_mqa_fp8_prefill", &spark_m5nano::sparse_mqa_fp8_prefill_op);
    m.impl("gdp_conv_wy_prefill_in_pool", &spark_m5nano::gdp_conv_wy_prefill_in_pool_op);
    m.impl("strided_rmsnorm_bf16", &spark_m5nano::strided_rmsnorm_bf16_op);
    m.impl("strided_fused_add_rmsnorm_bf16", &spark_m5nano::strided_fused_add_rmsnorm_bf16_op);
    m.impl("mtp_stoch_draft_reduce", &spark_m5nano::mtp_stoch_draft_reduce_op);
    m.impl("mtp_stoch_draft_combine", &spark_m5nano::mtp_stoch_draft_combine_op);
    m.impl("mtp_stoch_clear_mask", &spark_m5nano::mtp_stoch_clear_mask_op);
    m.impl("safeprefix_topp_pack", &spark_m5nano::safeprefix_topp_pack_op);
    m.impl("safeprefix_topp_verify_merge", &spark_m5nano::safeprefix_topp_verify_merge_op);
    m.impl("safeprefix_tail_radix_hist", &spark_m5nano::safeprefix_tail_radix_hist_op);
    m.impl("safeprefix_tail_radix_update", &spark_m5nano::safeprefix_tail_radix_update_op);
    m.impl("safeprefix_tail_draft_prob", &spark_m5nano::safeprefix_tail_draft_prob_op);
    m.impl("safeprefix_tail_verify_gumbel", &spark_m5nano::safeprefix_tail_verify_gumbel_op);
    m.impl("safeprefix_tail_commit", &spark_m5nano::safeprefix_tail_commit_op);
    m.impl("vocab_embed_masked_bf16", &spark_m5nano::vocab_embed_masked_bf16_op);
    m.impl("tp2_rank_order_sum_bf16", &spark_m5nano::tp2_rank_order_sum_bf16_op);
    m.impl("moe_mxfp4_banded_prep_w1", &spark_m5nano::moe_mxfp4_banded_prep_w1_op);
    m.impl("moe_mxfp4_banded_w2", &spark_m5nano::moe_mxfp4_banded_w2_op);
    m.impl("tp2_3band_sum_rmsnorm_bf16", &spark_m5nano::tp2_3band_sum_rmsnorm_bf16_op);
    m.impl("write_fp8_kv_rows", &spark_m5nano::write_fp8_kv_rows_op);
    m.impl("gdp_rmsnorm_gated_mxfp8", &spark_m5nano::gdp_rmsnorm_gated_mxfp8_op);
    m.impl("clamped_relu2_mxfp8", &spark_m5nano::clamped_relu2_mxfp8_op);
    m.impl("mtp_dual_rmsnorm_cat_mxfp8", &spark_m5nano::mtp_dual_rmsnorm_cat_mxfp8_op);
    m.impl("moe_pack_w2_col", &spark_m5nano::moe_pack_w2_col_op);
    m.impl("mtp_q2_build_draft_head", &spark_m5nano::mtp_q2_build_draft_head_op);
    m.impl("mtp_q2_draft_block_stats", &spark_m5nano::mtp_q2_draft_block_stats_op);
}
