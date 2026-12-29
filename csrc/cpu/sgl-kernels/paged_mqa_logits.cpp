// Adapted from
// https://github.com/sgl-project/sglang/tree/main/sgl-kernel/csrc/cpu:
// `fp8_paged_mqa_logits_cpu`/`fp8_paged_mqa_logits_cpu_impl` (generalized to
// `paged_mqa_logits_cpu` to support both FP8 and BF16).
//
// Reads the paged indexer K-cache directly via `page_table` -- no separate
// eager gather step -- across both decode and prefill batches. Supports:
//  - DeepSeek-V4 scaled FP8 K-cache (`[num_pages, block_size * 132]` uint8
//    with trailing FP32 per-token scales) + per-head FP32 `weight`.
//  - Qwen4Exp scale-free / weight-free FP8 or BF16 K-cache
//  (`has_k_scale=false`,
//    `weight=None`, uniform `score_scale = 1 / sqrt(128)`, optional
//    `token_to_req` request indirection).
//
// Differences from upstream:
//  - `block_size` is a runtime argument instead of hardcoded `kBlockSize = 64`.
//  - `q_fp8`/`weight` drop the redundant `S_q=1` dimension (`[batch, heads,
//    128]`/`[batch, heads]`); `weight` is fp32-only and optional.
//  - Packs a page of K tokens for brgemm and scores it against all consecutive
//    rows that read it, instead of scoring one row at a time.

#include <algorithm>
#include <limits>
#include <optional>
#include <type_traits>

#include "common.h"
#include "gemm.h"
#include "vec.h"
#include "vec_pack.h"

#if !defined(CPU_CAPABILITY_AVX512)
static_assert(false,
              "paged_mqa_logits.cpp is only ever compiled into the "
              "AVX512+AMX-flagged _C target (see cmake/cpu_extension.cmake's "
              "VLLM_EXT_SRC_SGL) and relies on that unconditionally -- "
              "CPU_CAPABILITY_AVX512 must be defined here.");
#endif

namespace {

constexpr int64_t kIndexHeadDim = 128;
constexpr int64_t kIndexHeadDimWithScaleBytes = 132;

// Queries per brgemm call: keeps the dot products in L1.
constexpr int64_t kCallQueries = 64;
// Most queries to score per packed page: keeps them in L2.
constexpr int64_t kGroupQueries = 2048;
constexpr int64_t kMinTasksPerThread = 8;

// Pack a page of K tokens from [block_size, 128] to VNNI layout
// [64, block_size, 2].
template <typename scalar_t>
inline void pack_page(at::BFloat16* __restrict__ dst,
                      const scalar_t* __restrict__ page, int64_t block_size) {
  if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
    pack_vnni(dst, page, block_size, kIndexHeadDim, kIndexHeadDim, block_size);
  } else {
    alignas(64) at::BFloat16 keys[16 * kIndexHeadDim];
    for (int64_t k = 0; k < block_size; k += 16) {
      const int64_t num_keys = std::min<int64_t>(16, block_size - k);
      for (int64_t i = 0; i < num_keys * kIndexHeadDim; i += 32) {
        const __m256i fp8 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(page + k * kIndexHeadDim + i));
        _mm512_store_si512(keys + i, (__m512i)CVT_FP8_TO_BF16(fp8));
      }
      pack_vnni(dst + k * 2, keys, num_keys, kIndexHeadDim, kIndexHeadDim,
                block_size);
    }
  }
}

// out[k] = sum_h(relu(dots[h][k]) * weight[h]) * key_scale[k] * score_scale
template <bool HasWeight, bool HasScale>
inline void reduce_heads(float* __restrict__ out,
                         const float* __restrict__ dots, int64_t ld_dots,
                         const float* __restrict__ weight,
                         const float* __restrict__ key_scale, float score_scale,
                         int64_t num_heads, int64_t num_keys) {
  using Vec = at::vec::Vectorized<float>;
  for (int64_t k = 0; k < num_keys; k += Vec::size()) {
    const int64_t size = std::min<int64_t>(Vec::size(), num_keys - k);
    Vec score(0.0f);
    for (int64_t h = 0; h < num_heads; ++h) {
      const Vec dot = at::vec::clamp_min(
          Vec::loadu(dots + h * ld_dots + k, size), Vec(0.0f));
      score =
          HasWeight ? at::vec::fmadd(dot, Vec(weight[h]), score) : score + dot;
    }
    if constexpr (HasScale) {
      score = score * Vec::loadu(key_scale + k, size);
    }
    (score * Vec(score_scale)).store(out + k, size);
  }
}

template <typename scalar_t, typename seq_t, typename page_t, bool HasWeight,
          bool HasScale>
void paged_mqa_logits_cpu_impl(
    const at::BFloat16* __restrict__ q_ptr,
    const scalar_t* __restrict__ cache_ptr, int64_t page_stride,
    const float* __restrict__ weight_ptr, const seq_t* __restrict__ seq_ptr,
    const page_t* __restrict__ page_ptr, int64_t pt_req_stride,
    const int32_t* __restrict__ row_req_ptr, float* __restrict__ out_ptr,
    int64_t batch_size, int64_t num_heads, int64_t num_pages, int64_t num_reqs,
    int64_t pages_per_req, int64_t block_size, int64_t max_seq_len,
    float score_scale) {
  const int64_t num_logical_pages = div_up(max_seq_len, block_size);
  const int64_t rows_per_call = std::max<int64_t>(1, kCallQueries / num_heads);
  const int64_t rows_per_group =
      std::clamp<int64_t>(batch_size * num_logical_pages /
                              (kMinTasksPerThread * at::get_num_threads()),
                          1, std::max<int64_t>(1, kGroupQueries / num_heads));
  const int64_t num_groups = div_up(batch_size, rows_per_group);

#pragma omp parallel
  {
    at::Tensor packed_buffer =
        at::empty({block_size, kIndexHeadDim}, at::kBFloat16);
    at::Tensor dots_buffer =
        at::empty({rows_per_call * num_heads, block_size}, at::kFloat);
    at::BFloat16* packed = packed_buffer.data_ptr<at::BFloat16>();
    float* dots = dots_buffer.data_ptr<float>();

    // Rows see different numbers of pages: deal the pages out in turn.
#pragma omp for collapse(2) schedule(static, 1)
    for (int64_t group = 0; group < num_groups; ++group) {
      for (int64_t logical_page = 0; logical_page < num_logical_pages;
           ++logical_page) {
        const int64_t col_start = logical_page * block_size;
        auto num_visible = [&](int64_t row) {
          const int64_t seq_len = std::min<int64_t>(seq_ptr[row], max_seq_len);
          return std::clamp<int64_t>(seq_len - col_start, 0, block_size);
        };
        auto find_page = [&](int64_t row) -> const scalar_t* {
          const int64_t req = row_req_ptr != nullptr ? row_req_ptr[row] : row;
          if (num_visible(row) == 0 || req < 0 || req >= num_reqs ||
              logical_page >= pages_per_req) {
            return nullptr;
          }
          const int64_t phys_page =
              page_ptr[req * pt_req_stride + logical_page];
          return phys_page >= 0 && phys_page < num_pages
                     ? cache_ptr + phys_page * page_stride
                     : nullptr;
        };

        const scalar_t* packed_page = nullptr;
        const int64_t group_end =
            std::min((group + 1) * rows_per_group, batch_size);
        int64_t row_end;
        for (int64_t row = group * rows_per_group; row < group_end;
             row = row_end) {
          // Consecutive rows that read the same page share a brgemm call.
          const scalar_t* page = find_page(row);
          const int64_t call_end = std::min(row + rows_per_call, group_end);
          row_end = row + 1;
          while (row_end < call_end && find_page(row_end) == page) {
            ++row_end;
          }

          if (page == nullptr) {
            for (int64_t r = row; r < row_end; ++r) {
              std::fill_n(out_ptr + r * max_seq_len + col_start, num_visible(r),
                          -std::numeric_limits<float>::infinity());
            }
            continue;
          }
          if (page != packed_page) {
            pack_page(packed, page, block_size);
            packed_page = page;
          }
          at::native::cpublas::brgemm(
              (row_end - row) * num_heads, block_size, kIndexHeadDim,
              kIndexHeadDim, block_size, block_size, /* add_C */ false,
              q_ptr + row * num_heads * kIndexHeadDim, packed, dots);
          const float* key_scale =
              reinterpret_cast<const float*>(page + block_size * kIndexHeadDim);
          for (int64_t r = row; r < row_end; ++r) {
            reduce_heads<HasWeight, HasScale>(
                out_ptr + r * max_seq_len + col_start,
                dots + (r - row) * num_heads * block_size, block_size,
                HasWeight ? weight_ptr + r * num_heads : nullptr, key_scale,
                score_scale, num_heads, num_visible(r));
          }
        }
      }
    }
    at::native::cpublas::brgemm_release();
  }
}

template <typename scalar_t, typename seq_t, typename page_t>
void dispatch_weight_scale(const at::Tensor& q, const at::Tensor& kvcache,
                           const float* weight_ptr, bool has_k_scale,
                           const at::Tensor& seq_lens,
                           const at::Tensor& page_table,
                           const int32_t* row_req_ptr, at::Tensor& logits,
                           int64_t block_size, int64_t max_seq_len,
                           float score_scale) {
  const at::Tensor q_bf16 = q.to(at::kBFloat16).contiguous();
  const auto* cache_ptr =
      reinterpret_cast<const scalar_t*>(kvcache.const_data_ptr());
  const auto* seq_ptr = seq_lens.const_data_ptr<seq_t>();
  const auto* page_ptr = page_table.const_data_ptr<page_t>();
  auto* out_ptr = logits.data_ptr<float>();
  const bool has_weight = (weight_ptr != nullptr);
  AT_DISPATCH_BOOL2(has_weight, kHasWeight, has_k_scale, kHasScale, [&] {
    paged_mqa_logits_cpu_impl<scalar_t, seq_t, page_t, kHasWeight, kHasScale>(
        q_bf16.const_data_ptr<at::BFloat16>(), cache_ptr, kvcache.stride(0),
        weight_ptr, seq_ptr, page_ptr, page_table.stride(0), row_req_ptr,
        out_ptr, q.size(0), q.size(1), kvcache.size(0), page_table.size(0),
        page_table.size(1), block_size, max_seq_len, score_scale);
  });
}

template <typename scalar_t, typename seq_t>
void dispatch_page_type(const at::Tensor& q, const at::Tensor& kvcache,
                        const float* weight_ptr, bool has_k_scale,
                        const at::Tensor& seq_lens,
                        const at::Tensor& page_table,
                        const int32_t* row_req_ptr, at::Tensor& logits,
                        int64_t block_size, int64_t max_seq_len,
                        float score_scale) {
  if (page_table.scalar_type() == at::kInt) {
    dispatch_weight_scale<scalar_t, seq_t, int32_t>(
        q, kvcache, weight_ptr, has_k_scale, seq_lens, page_table, row_req_ptr,
        logits, block_size, max_seq_len, score_scale);
  } else if (page_table.scalar_type() == at::kLong) {
    dispatch_weight_scale<scalar_t, seq_t, int64_t>(
        q, kvcache, weight_ptr, has_k_scale, seq_lens, page_table, row_req_ptr,
        logits, block_size, max_seq_len, score_scale);
  } else {
    TORCH_CHECK(false, "page_table must be int32 or int64");
  }
}

template <typename scalar_t>
void dispatch_seq_type(const at::Tensor& q, const at::Tensor& kvcache,
                       const float* weight_ptr, bool has_k_scale,
                       const at::Tensor& seq_lens, const at::Tensor& page_table,
                       const int32_t* row_req_ptr, at::Tensor& logits,
                       int64_t block_size, int64_t max_seq_len,
                       float score_scale) {
  if (seq_lens.scalar_type() == at::kInt) {
    dispatch_page_type<scalar_t, int32_t>(
        q, kvcache, weight_ptr, has_k_scale, seq_lens, page_table, row_req_ptr,
        logits, block_size, max_seq_len, score_scale);
  } else if (seq_lens.scalar_type() == at::kLong) {
    dispatch_page_type<scalar_t, int64_t>(
        q, kvcache, weight_ptr, has_k_scale, seq_lens, page_table, row_req_ptr,
        logits, block_size, max_seq_len, score_scale);
  } else {
    TORCH_CHECK(false, "seq_lens must be int32 or int64");
  }
}

}  // namespace

at::Tensor paged_mqa_logits_cpu(at::Tensor& q, at::Tensor& kvcache,
                                const std::optional<at::Tensor>& weight,
                                at::Tensor& seq_lens, at::Tensor& page_table,
                                int64_t block_size, int64_t max_seq_len,
                                bool has_k_scale, double score_scale,
                                const std::optional<at::Tensor>& token_to_req) {
  const auto st = q.scalar_type();
  const bool is_bf16 = (st == at::kBFloat16);
  TORCH_CHECK(q.dim() == 3 && q.size(1) > 0 && q.size(2) == kIndexHeadDim &&
                  (st == at::kFloat8_e4m3fn || is_bf16) && q.stride(2) == 1,
              "paged_mqa_logits_cpu: q must be a 3D float8_e4m3fn or bfloat16 "
              "tensor [batch, heads, 128] contiguous in head_dim");
  const bool valid_kv_dtype =
      is_bf16 ? (kvcache.scalar_type() == at::kBFloat16 && !has_k_scale)
              : (kvcache.scalar_type() == at::kByte ||
                 kvcache.scalar_type() == at::kFloat8_e4m3fn);
  const int64_t min_width = has_k_scale
                                ? block_size * kIndexHeadDimWithScaleBytes
                                : block_size * kIndexHeadDim;
  TORCH_CHECK(kvcache.dim() == 2 && valid_kv_dtype && kvcache.stride(1) == 1 &&
                  kvcache.stride(0) >= kvcache.size(1) && block_size > 0 &&
                  kvcache.size(1) >= min_width,
              "paged_mqa_logits_cpu: invalid kvcache layout, dtype, or "
              "block_size");

  const int64_t batch_size = q.size(0);
  const int64_t num_heads = q.size(1);
  const float* weight_ptr = nullptr;
  if (weight.has_value()) {
    const at::Tensor& w = weight.value();
    TORCH_CHECK(w.is_contiguous() && w.dim() == 2 &&
                    w.scalar_type() == at::kFloat && w.size(0) == batch_size &&
                    w.size(1) == num_heads,
                "paged_mqa_logits_cpu: weight must be a contiguous 2D fp32 "
                "tensor [batch, heads]");
    weight_ptr = w.const_data_ptr<float>();
  }
  TORCH_CHECK(seq_lens.is_contiguous() && seq_lens.dim() == 1 &&
                  seq_lens.size(0) == batch_size && max_seq_len >= 0,
              "paged_mqa_logits_cpu: seq_lens must be a contiguous 1D tensor "
              "[batch] and max_seq_len must be non-negative");
  TORCH_CHECK(page_table.dim() == 2 && page_table.stride(1) == 1,
              "paged_mqa_logits_cpu: page_table must be a 2D tensor [reqs, "
              "pages] contiguous in pages");

  const int32_t* row_req_ptr = nullptr;
  if (token_to_req.has_value()) {
    const at::Tensor& t2r = token_to_req.value();
    TORCH_CHECK(t2r.is_contiguous() && t2r.dim() == 1 &&
                    t2r.size(0) == batch_size && t2r.scalar_type() == at::kInt,
                "paged_mqa_logits_cpu: token_to_req must be a contiguous 1D "
                "int32 tensor [batch]");
    row_req_ptr = t2r.const_data_ptr<int32_t>();
  } else {
    TORCH_CHECK(page_table.size(0) == batch_size,
                "paged_mqa_logits_cpu: page_table rows must match batch "
                "when token_to_req is not provided");
  }

  // Positions with token >= seq_len are never written by the kernel and
  // topk_transform_512_cpu never reads them.
  auto logits =
      at::empty({batch_size, max_seq_len}, q.options().dtype(at::kFloat));
  if (batch_size == 0 || max_seq_len == 0) {
    return logits;
  }

  const float score_scale_f = static_cast<float>(score_scale);
  if (st == at::kBFloat16) {
    dispatch_seq_type<at::BFloat16>(q, kvcache, weight_ptr, has_k_scale,
                                    seq_lens, page_table, row_req_ptr, logits,
                                    block_size, max_seq_len, score_scale_f);
  } else {
    dispatch_seq_type<uint8_t>(q, kvcache, weight_ptr, has_k_scale, seq_lens,
                               page_table, row_req_ptr, logits, block_size,
                               max_seq_len, score_scale_f);
  }

  return logits;
}
