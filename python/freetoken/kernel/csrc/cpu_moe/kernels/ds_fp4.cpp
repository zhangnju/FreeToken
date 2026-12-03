#include <vector>

#include "../format.h"

namespace freetoken::cpu_moe {
namespace {

// ----------------------- DeepSeek-V4 ds_fp4 (W4A8) ---------------------------
// Row-major e2m1 (2/byte, low nibble first) + e8m0 per-32 block scale, no global
// (w = E2M1[code] * 2^(e8m0-127)); activations are FP8-e4m3 round-tripped (per-128
// block, ue8m0 scale) before each GEMM. Matches kernel/triton/dsv4 (fused_moe +
// fp8_linear): silu(clamp(gate,max=lim)) * clamp(up,-lim,lim), router weight on the
// down output.

// Activations are pre-deinterleaved to fp32 (xe[m]=x[2m], xo[m]=x[2m+1]) once per
// token/route and reused across all output rows. This drops the hot dot to one
// vpmovzxbd + two vpermps per 32 weights (1.5 shuffle ops / 16 vs 4 for a bf16,
// dup-permute, per-element gather), so the row-major fp4 GEMV stops being port-5
// bound and approaches the bf16 memory-bandwidth ceiling.
using dsdot_fn = float (*)(const uint8_t*, const uint8_t*, const float*, const float*, int,
                           const float*, const float*);

float dot_dsfp4_scalar(const uint8_t* packed, const uint8_t* scale, const float* xe,
                       const float* xo, int K, const float* e2m1, const float* e8m0) {
  float acc = 0.0f;
  const int nb = K / 32;
  for (int b = 0; b < nb; ++b) {
    const float sc = e8m0[scale[b]];
    const uint8_t* pk = packed + (size_t)b * 16;  // 16 bytes = 32 codes
    const float* xeb = xe + (size_t)b * 16;
    const float* xob = xo + (size_t)b * 16;
    float bsum = 0.0f;
    for (int j = 0; j < 16; ++j) {
      const uint8_t byte = pk[j];
      bsum += e2m1[byte & 0xF] * xeb[j];   // low nibble  -> even-K activation
      bsum += e2m1[byte >> 4] * xob[j];    // high nibble -> odd-K activation
    }
    acc += sc * bsum;
  }
  return acc;
}

#if CPU_MOE_X86
// One 32-block: 16 bytes -> 16 low + 16 high nibble values via two vpermps, times
// the pre-split even/odd fp32 activations, folded by the per-32 e8m0 scale.
CPU_MOE_TARGET("avx512f")
inline __m512 dsfp4_blk(const uint8_t* pk, const float* xeb, const float* xob, __m512 lut,
                        __m512i loma, float sc) {
  __m512i wi = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pk)));
  __m512 vlo = _mm512_permutexvar_ps(_mm512_and_si512(wi, loma), lut);
  __m512 vhi = _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi, 4), loma), lut);
  __m512 prod = _mm512_fmadd_ps(vlo, _mm512_loadu_ps(xeb), _mm512_mul_ps(vhi, _mm512_loadu_ps(xob)));
  return _mm512_mul_ps(prod, _mm512_set1_ps(sc));
}

CPU_MOE_TARGET("avx512f")
float dot_dsfp4_avx512(const uint8_t* packed, const uint8_t* scale, const float* xe,
                       const float* xo, int K, const float* e2m1, const float* e8m0) {
  const __m512 lut = _mm512_loadu_ps(e2m1);
  const __m512i loma = _mm512_set1_epi32(0xF);
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
  const int nb = K / 32;  // 16 packed bytes + one e8m0 scale per block
  int b = 0;
  for (; b + 2 <= nb; b += 2) {  // two independent accumulators hide FMA latency
    acc0 = _mm512_add_ps(acc0, dsfp4_blk(packed + (size_t)b * 16, xe + (size_t)b * 16,
                                         xo + (size_t)b * 16, lut, loma, e8m0[scale[b]]));
    acc1 = _mm512_add_ps(acc1, dsfp4_blk(packed + (size_t)(b + 1) * 16, xe + (size_t)(b + 1) * 16,
                                         xo + (size_t)(b + 1) * 16, lut, loma, e8m0[scale[b + 1]]));
  }
  for (; b < nb; ++b)
    acc0 = _mm512_add_ps(acc0, dsfp4_blk(packed + (size_t)b * 16, xe + (size_t)b * 16,
                                         xo + (size_t)b * 16, lut, loma, e8m0[scale[b]]));
  return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

// AVX2: a 32-K block is 16 bytes -> two 8-lane halves (8 even + 8 odd each).
CPU_MOE_TARGET("avx2,fma")
inline __m256 dsfp4_half_avx2(const uint8_t* pk, const float* xeb, const float* xob, __m256 mag8) {
  __m256i wi = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pk)));
  __m256 vlo = e2m1_decode8(_mm256_and_si256(wi, _mm256_set1_epi32(0xF)), mag8);
  __m256 vhi = e2m1_decode8(_mm256_srli_epi32(wi, 4), mag8);
  return _mm256_fmadd_ps(vlo, _mm256_loadu_ps(xeb), _mm256_mul_ps(vhi, _mm256_loadu_ps(xob)));
}

CPU_MOE_TARGET("avx2,fma")
float dot_dsfp4_avx2(const uint8_t* packed, const uint8_t* scale, const float* xe,
                     const float* xo, int K, const float* e2m1, const float* e8m0) {
  const __m256 mag8 = _mm256_loadu_ps(e2m1);
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  const int nb = K / 32;
  for (int b = 0; b < nb; ++b) {
    const uint8_t* pk = packed + (size_t)b * 16;
    const float* xeb = xe + (size_t)b * 16;
    const float* xob = xo + (size_t)b * 16;
    const __m256 sc = _mm256_set1_ps(e8m0[scale[b]]);
    acc0 = _mm256_fmadd_ps(dsfp4_half_avx2(pk, xeb, xob, mag8), sc, acc0);
    acc1 = _mm256_fmadd_ps(dsfp4_half_avx2(pk + 8, xeb + 8, xob + 8, mag8), sc, acc1);
  }
  return hsum256(_mm256_add_ps(acc0, acc1));
}
#endif

// ---- ds_fp4 W4A8 with int8 activations (AVX-512 VNNI) --------------------------------------
// The weights are e2m1 (x2 -> exact int8 via a PSHUFB LUT) with one e8m0 scale per 32 K; the activations (already on
// the fp8-e4m3 grid of the reference) are re-expressed as int8 with a power-of-two scale per 32 K, so a block's int8
// dot is one VPDPBUSD chain and the e8m0 x activation scales apply once per block. The int8 grid is exact for every
// element within 3 binades of the block maximum; smaller ones round with an error of at most max/254 -- far below the
// e4m3 rounding the reference already applied. Layout per 128 K (4 blocks): [even(16) x 4 | odd(16) x 4] int8, which
// pairs a 64-byte packed load (one 128-bit lane per block: low nibbles = even K, high = odd K) with two 64-byte loads.
alignas(16) const int8_t kE2M1x2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

using dsi8dot_fn = float (*)(const uint8_t*, const uint8_t*, const int8_t*, const float*, int, const float*);

// IEEE ceil(log2(v)) for v>0 (declared again below; kept local so this block is self-contained).
inline int i8_ceil_log2(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, sizeof(bits));
  return (int)((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0 ? 1 : 0);
}

// bf16 activations [K] (K % 128 == 0) -> int8 [K] in the layout above + one fp32 power-of-two scale per 32 K.
void quant_act_i8(const bf16_t* src, int8_t* dst, float* sb, int K) {
  for (int g = 0; g < K / 128; ++g) {
    for (int blk = 0; blk < 4; ++blk) {
      const bf16_t* x = src + (size_t)g * 128 + blk * 32;
      float amax = 0.0f;
      for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(bf16_to_f32(x[i])));
      const float scale = amax > 0.0f ? std::ldexp(1.0f, i8_ceil_log2(amax * (1.0f / 127.0f))) : 1.0f;
      const float inv = 1.0f / scale;
      sb[g * 4 + blk] = scale;
      int8_t* de = dst + (size_t)g * 128 + blk * 16;
      int8_t* dod = de + 64;
      for (int j = 0; j < 16; ++j) {
        de[j] = (int8_t)std::max(-127.0f, std::min(127.0f, std::nearbyint(bf16_to_f32(x[2 * j]) * inv)));
        dod[j] = (int8_t)std::max(-127.0f, std::min(127.0f, std::nearbyint(bf16_to_f32(x[2 * j + 1]) * inv)));
      }
    }
  }
}

float dot_dsfp4_i8_scalar(const uint8_t* packed, const uint8_t* scale, const int8_t* ai8, const float* asb, int K,
                          const float* e8m0) {
  float acc = 0.0f;
  for (int g = 0; g < K / 128; ++g) {
    for (int blk = 0; blk < 4; ++blk) {
      const int b = g * 4 + blk;
      const uint8_t* pk = packed + (size_t)b * 16;
      const int8_t* ae = ai8 + (size_t)g * 128 + blk * 16;
      const int8_t* ao = ae + 64;
      int isum = 0;
      for (int j = 0; j < 16; ++j)
        isum += (int)kE2M1x2[pk[j] & 0xF] * (int)ae[j] + (int)kE2M1x2[pk[j] >> 4] * (int)ao[j];
      acc += (e8m0[scale[b]] * asb[b]) * (float)isum;
    }
  }
  return acc * 0.5f;
}

#if CPU_MOE_X86 && defined(CPU_MOE_HAS_AVX512VNNI)
CPU_MOE_TARGET("avx512f,avx512bw,avx512vnni,avx2")
static inline __m512 dsfp4_i8_grp4(const uint8_t* packed, const uint8_t* scale, const int8_t* ai8, const float* asb,
                                   const float* e8m0, int g, __m512i lut, __m512i mask0F, __m512i idxsc) {
  const __m512i src = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(packed + (size_t)g * 64));
  const __m512i wl = _mm512_shuffle_epi8(lut, _mm512_and_si512(src, mask0F));
  const __m512i wh = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(src, 4), mask0F));
  const __m512i ae = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ai8 + (size_t)g * 128));
  const __m512i ao = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ai8 + (size_t)g * 128 + 64));
  // u8 x s8: |w| unsigned, the sign moved onto the activation (moot where w == 0)
  const __m512i zero = _mm512_setzero_si512();
  const __m512i sae = _mm512_mask_sub_epi8(ae, _mm512_movepi8_mask(wl), zero, ae);
  const __m512i sao = _mm512_mask_sub_epi8(ao, _mm512_movepi8_mask(wh), zero, ao);
  __m512i di = _mm512_dpbusd_epi32(zero, _mm512_abs_epi8(wl), sae);
  di = _mm512_dpbusd_epi32(di, _mm512_abs_epi8(wh), sao);  // int32[4i..4i+3] -> block 4g+i
  int sc_raw;
  std::memcpy(&sc_raw, scale + (size_t)g * 4, 4);
  const __m128i sc4 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(sc_raw));
  const __m128 s4 = _mm_mul_ps(_mm_i32gather_ps(e8m0, sc4, 4), _mm_loadu_ps(asb + (size_t)g * 4));
  const __m512 scv = _mm512_permutexvar_ps(idxsc, _mm512_castps128_ps512(s4));
  return _mm512_mul_ps(_mm512_cvtepi32_ps(di), scv);
}

CPU_MOE_TARGET("avx512f,avx512bw,avx512vnni,avx2")
float dot_dsfp4_i8_avx512vnni(const uint8_t* packed, const uint8_t* scale, const int8_t* ai8, const float* asb, int K,
                              const float* e8m0) {
  const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2M1x2)));
  const __m512i mask0F = _mm512_set1_epi8(0x0F);
  const __m512i idxsc = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps(), acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
  const int ng = K / 128;  // 4 blocks (64 packed bytes) per group
  const size_t pf = std::min<size_t>(4096, (size_t)K);  // two rows ahead, capped (prefetch never faults)
  int g = 0;
  for (; g + 4 <= ng; g += 4) {
    _mm_prefetch(reinterpret_cast<const char*>(packed + (size_t)g * 64 + pf), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(packed + (size_t)g * 64 + pf + 64), _MM_HINT_T0);
    acc0 = _mm512_add_ps(acc0, dsfp4_i8_grp4(packed, scale, ai8, asb, e8m0, g, lut, mask0F, idxsc));
    acc1 = _mm512_add_ps(acc1, dsfp4_i8_grp4(packed, scale, ai8, asb, e8m0, g + 1, lut, mask0F, idxsc));
    acc2 = _mm512_add_ps(acc2, dsfp4_i8_grp4(packed, scale, ai8, asb, e8m0, g + 2, lut, mask0F, idxsc));
    acc3 = _mm512_add_ps(acc3, dsfp4_i8_grp4(packed, scale, ai8, asb, e8m0, g + 3, lut, mask0F, idxsc));
  }
  for (; g < ng; ++g) acc0 = _mm512_add_ps(acc0, dsfp4_i8_grp4(packed, scale, ai8, asb, e8m0, g, lut, mask0F, idxsc));
  return 0.5f * _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3)));
}
#endif

// nullptr unless FREETOKEN_DSFP4_I8=1 and AVX-512 VNNI is available: the fp32 dot above is used. Opt-in because on the
// R9700 hosts (2x EPYC 9334) it is no faster end to end (the loop is not bound by the dot's instruction mix, see
// tests/moe/test_cpu_moe.py benchmarks in the analysis doc) and its int8 activation grid costs ~2% max-relative error
// against the GPU reference (0.06% for the fp32 path).
dsi8dot_fn select_dsi8dot() {
  const char* on = std::getenv("FREETOKEN_DSFP4_I8");
  if (!on || on[0] != '1') return nullptr;
#if CPU_MOE_X86 && defined(CPU_MOE_HAS_AVX512VNNI)
  if (cpu_has_avx512vnni() && __builtin_cpu_supports("avx512bw")) return dot_dsfp4_i8_avx512vnni;
#endif
  return nullptr;
}

dsdot_fn select_dsdot() {
  const IsaTier t = pick_isa();
#if CPU_MOE_X86
  if (t >= ISA_AVX512) return dot_dsfp4_avx512;
  if (t >= ISA_AVX2) return dot_dsfp4_avx2;
#endif
  (void)t;
  return dot_dsfp4_scalar;
}

// Round a clamped |x|<=448 to nearest float8-e4m3 (RNE), back to fp32. Matches
// torch.float8_e4m3fn / triton .to(float8e4nv).
inline float e4m3_round(float x) {
  const float sign = x < 0.0f ? -1.0f : 1.0f;
  const float a = std::fabs(x);
  if (a == 0.0f) return 0.0f;
  if (a >= 448.0f) return sign * 448.0f;
  int e;
  std::frexp(a, &e);  // a in [2^(e-1), 2^e)
  float step = std::ldexp(1.0f, e - 4);
  const float min_step = std::ldexp(1.0f, -9);  // e4m3 subnormal step (2^-9)
  if (step < min_step) step = min_step;
  float r = std::nearbyint(a / step) * step;
  if (r > 448.0f) r = 448.0f;
  return sign * r;
}

// IEEE ceil(log2(v)) for v>0 (matches dsv4 _log2_ceil / fast_round_scale).
inline int ceil_log2_pos(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, sizeof(bits));
  const int exp = (int)((bits >> 23) & 0xFF);
  const int man = (int)(bits & 0x7FFFFF);
  return exp - 127 + (man != 0 ? 1 : 0);
}

// DeepSeek-V4 / V4.1 activation FP8 round-trip (bf16 in/out): per `block` (the checkpoint's
// fp8 block: 128 on V4, 32 on V4.1), s = 2^ceil(log2(max(|x|,1e-4)/448));
// y = round_e4m3(clamp(x/s,+-448)) * s.
void fp8_roundtrip_bf16(const bf16_t* src, bf16_t* dst, int K, int block) {
  for (int b0 = 0; b0 < K; b0 += block) {
    const int b1 = std::min(K, b0 + block);
    float amax = 1e-4f;
    for (int i = b0; i < b1; ++i) amax = std::max(amax, std::fabs(bf16_to_f32(src[i])));
    const float s = std::ldexp(1.0f, ceil_log2_pos(amax * (1.0f / 448.0f)));
    const float inv_s = 1.0f / s;
    for (int i = b0; i < b1; ++i) {
      float q = bf16_to_f32(src[i]) * inv_s;
      q = std::min(448.0f, std::max(-448.0f, q));
      dst[i] = f32_to_bf16(e4m3_round(q) * s);
    }
  }
}

class DsFp4Format final : public MoeFormat {
 public:
  DsFp4Format(const MoeParams& p, const FormatArgs& a) : MoeFormat(p), dot_(select_dsdot()), dot_i8_(select_dsi8dot()) {
    if (p.H % 128 != 0 || p.I % 128 != 0) dot_i8_ = nullptr;
    gate_up_ = a.bank("gate_up");
    gu_scale_ = a.bank("gate_up_scale");
    down_ = a.bank("down");
    dn_scale_ = a.bank("down_scale");
    act_block_ = static_cast<int>(a.option("act_block"));
    input_prequant_ = a.option("input_prequant", 0) != 0;
    const size_t tokens = p.max_tokens, routes = (size_t)p.max_tokens * p.top_k;
    xq_.resize(tokens * p.H);
    if (dot_i8_) {
      xi8_.resize(tokens * p.H);
      xsb_.resize(tokens * (p.H / 32));
      gi8_.resize(routes * p.I);
      gsb_.resize(routes * (p.I / 32));
    } else {
      xe_.resize(tokens * (p.H / 2));
      xo_.resize(tokens * (p.H / 2));
      ge_.resize(routes * (p.I / 2));
      go_.resize(routes * (p.I / 2));
    }
    for (int i = 0; i < 16; ++i) e2m1_lut_[i] = kE2M1[i];
    for (int i = 0; i < 256; ++i) e8m0_lut_[i] = std::ldexp(1.0f, std::min(i, 254) - 127);
  }

  std::string isa_name() const override { return std::string(tier_name(pick_isa())) + (dot_i8_ ? "+i8vnni" : ""); }


  // DSV4 FP8-round-trips the input before the gate_up GEMV, unless the GPU already did.
  void prep_input(int tok, const bf16_t* x) override {
    const bf16_t* src = x;
    if (!input_prequant_) {
      bf16_t* xq = xq_.data() + (size_t)tok * p.H;
      fp8_roundtrip_bf16(x, xq, p.H, act_block_);
      src = xq;
    }
    if (dot_i8_) {
      quant_act_i8(src, xi8_.data() + (size_t)tok * p.H, xsb_.data() + (size_t)tok * (p.H / 32), p.H);
      return;
    }
    deinterleave_bf16_f32(src, xe_.data() + (size_t)tok * (p.H / 2), xo_.data() + (size_t)tok * (p.H / 2), p.H);
  }

  bool preps_inter() const override { return true; }

  void prep_inter(int64_t r, bf16_t* g) override {
    fp8_roundtrip_bf16(g, g, p.I, act_block_);
    if (dot_i8_) {
      quant_act_i8(g, gi8_.data() + (size_t)r * p.I, gsb_.data() + (size_t)r * (p.I / 32), p.I);
      return;
    }
    deinterleave_bf16_f32(g, ge_.data() + (size_t)r * (p.I / 2), go_.data() + (size_t)r * (p.I / 2), p.I);
  }

  void gate_up(int layer, int e, int tok, int i0, int i1, const bf16_t* /*x*/, float /*w_in*/,
               bf16_t* g) const override {
    const int H = p.H, I = p.I;
    const uint8_t* gu_packed_l = static_cast<const uint8_t*>(tbl_at(gate_up_, layer));
    const uint8_t* gu_scale_l = static_cast<const uint8_t*>(tbl_at(gu_scale_, layer));
    const int N2 = 2 * I, Hh = H / 2, Hs = H / 32;
    const float* xe = dot_i8_ ? nullptr : xe_.data() + (size_t)tok * (H / 2);
    const float* xo = dot_i8_ ? nullptr : xo_.data() + (size_t)tok * (H / 2);
    const int8_t* xi = dot_i8_ ? xi8_.data() + (size_t)tok * H : nullptr;
    const float* xs = dot_i8_ ? xsb_.data() + (size_t)tok * (H / 32) : nullptr;
    const uint8_t* gp = gu_packed_l + (size_t)e * N2 * Hh;
    const uint8_t* gs = gu_scale_l + (size_t)e * N2 * Hs;
    const float lim = p.swiglu_limit;
    for (int i = i0; i < i1; ++i) {
      // gate_up is stored bf16 by the reference GEMV before swiglu; round to match.
      float gate_raw, up_raw;
      if (dot_i8_) {
        gate_raw = dot_i8_(gp + (size_t)i * Hh, gs + (size_t)i * Hs, xi, xs, H, e8m0_lut_);
        up_raw = dot_i8_(gp + (size_t)(I + i) * Hh, gs + (size_t)(I + i) * Hs, xi, xs, H, e8m0_lut_);
      } else {
        gate_raw = dot_(gp + (size_t)i * Hh, gs + (size_t)i * Hs, xe, xo, H, e2m1_lut_, e8m0_lut_);
        up_raw = dot_(gp + (size_t)(I + i) * Hh, gs + (size_t)(I + i) * Hs, xe, xo, H, e2m1_lut_, e8m0_lut_);
      }
      float gate = bf16_to_f32(f32_to_bf16(gate_raw));
      float up = bf16_to_f32(f32_to_bf16(up_raw));
      if (lim > 0.0f) {
        if (gate > lim) gate = lim;
        if (up > lim) up = lim;
        else if (up < -lim) up = -lim;
      }
      const float glu = gate / (1.0f + std::exp(-gate));  // silu(gate)
      g[i] = f32_to_bf16(glu * up);
    }
  }

  void down(int layer, int h0, int h1, const DownRoute* routes, int n, float* out) const override {
    const int H = p.H, I = p.I, Ih = I / 2, Is = I / 32;
    const uint8_t* dn_packed_l = static_cast<const uint8_t*>(tbl_at(down_, layer));
    const uint8_t* dn_scale_l = static_cast<const uint8_t*>(tbl_at(dn_scale_, layer));
    for (int h = h0; h < h1; ++h) {
      for (int j = 0; j < n; ++j) {
        const size_t e = (size_t)routes[j].e, r = (size_t)routes[j].r;
        const uint8_t* dp = dn_packed_l + e * (size_t)H * Ih + (size_t)h * Ih;
        const uint8_t* ds = dn_scale_l + e * (size_t)H * Is + (size_t)h * Is;
        out[j * kRowBlock + h - h0] =
            dot_i8_ ? dot_i8_(dp, ds, gi8_.data() + r * I, gsb_.data() + r * Is, I, e8m0_lut_)
                    : dot_(dp, ds, ge_.data() + r * Ih, go_.data() + r * Ih, I, e2m1_lut_, e8m0_lut_);
      }
    }
  }

  // The reference rounds each route's weighted down output to bf16 before the fp32 sum over routes.
  bool rounds_routes() const override { return true; }

 private:
  dsdot_fn dot_;
  dsi8dot_fn dot_i8_;  // int8-activation VNNI dot, or nullptr
  // e2m1 rows [E,2I,H/2] with e8m0 scales per 32 along K [E,2I,H/32]; down likewise with K = I.
  const uint64_t* gate_up_ = nullptr;
  const uint64_t* gu_scale_ = nullptr;
  const uint64_t* down_ = nullptr;
  const uint64_t* dn_scale_ = nullptr;
  // Activation FP8 round-trip block, the checkpoint's fp8 block.
  int act_block_ = 128;
  // The caller already FP8-round-tripped the input activations on the GPU
  // (same reference grid), so prep_input must not repeat it on the host-callback
  // thread. That scalar per-element pass is single-threaded ON THE DECODE CRITICAL
  // PATH (~0.3ms/layer at H=4096, every worker and the GPU waiting on it); moving
  // it to a captured GPU elementwise kernel removes it while keeping the official
  // W4A8 numerics bit-exact (see cpu_executor.py).
  bool input_prequant_ = false;
  float e2m1_lut_[16];
  float e8m0_lut_[256];
  AlignedVector<bf16_t> xq_;
  AlignedVector<float> xe_, xo_, ge_, go_;
  AlignedVector<int8_t> xi8_, gi8_;
  AlignedVector<float> xsb_, gsb_;
};

}  // namespace

std::unique_ptr<MoeFormat> make_ds_fp4_format(const MoeParams& p, const FormatArgs& a) {
  return std::make_unique<DsFp4Format>(p, a);
}

}  // namespace freetoken::cpu_moe
