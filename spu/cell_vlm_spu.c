/*
 * cell_vlm_spu.c - Bare-Metal Cell Broadband Engine Multimodal VLM SPE Worker:
 *   - CELL_CMD_MATVEC         : Q4 x Q11 integer mpya/mpyhha matvec (4-deep 128B-aligned DMA)
 *   - CELL_CMD_LM_ARGMAX      : LM head + branchless SIMD argmax + rep-penalty bitmap (any M%4==0)
 *   - CELL_CMD_GATE_UP_SWIGLU : Fused gate+up matvec + in-register SIMD SiLU(gate)*up
 *   - CELL_CMD_SWIGLU         : Standalone 4-wide SIMD SiLU(gate)*up
 *   - CELL_CMD_ATTN           : Text Q8 KV Cache GQA-paired FlashAttention-2
 *   - CELL_CMD_GEMM_Q4        : Batched Q4 x Q11 GEMM (B<=8) + fused bias + SIMD GELU_tanh (SigLIP/Connector)
 *   - CELL_CMD_VIS_ATTN       : 100% Local-Store-resident 6-SPE SigLIP Bidirectional Attention (12 heads, N=1024)
 */
#include "../include/cell_vlm_ipc.h"
#include <spu_intrinsics.h>
#include <spu_mfcio.h>
#include <stdint.h>

#define MAX_K         2048u
#define MAX_GROUPS    (MAX_K / 32u)
#define W_BUF_BYTES   16384u
#define MAX_OUT_CHUNK 1024u

#define ATTN_BLK      128u
#define KV_STEP_B     80u

/* Vision GEMM & Attention constants */
#define GEMM_W_BYTES  32768u /* supports up to K=12288 (1 tile = 30,720B) */
#define GEMM_XQ_VECS  3072u  /* 48 KiB: holds B=8 @ K<=3072 (3072 vecs) OR B=2 @ K=12288 (3072 vecs) */
#define GEMM_MAX_G    768u   /* holds B=8*96=768 OR B=2*384=768 per-group scales/sums */
#define GEMM_MAX_B    8u
#define GEMM_MAX_M_SPE 512u  /* max output rows/SPE: 3072/6 = 512 */
#define VIS_N_MAX     1024u

#define TAG_CTRL  0u
#define TAG_W0    1u
#define TAG_W1    2u
#define TAG_W2    3u
#define TAG_W3    4u
#define TAG_PUT0  5u

static cell_spe_init_t g_init __attribute__((aligned(128)));
static cell_job_t      g_job  __attribute__((aligned(128)));
static cell_spe_stat_t g_stat __attribute__((aligned(128)));

/* Permanent small buffers (~3 KiB) */
static uint8_t    g_seen[1056u] __attribute__((aligned(128)));
static vec_float4 g_qvec[32u]   __attribute__((aligned(128)));
static vec_float4 g_ovec[32u]   __attribute__((aligned(128)));

/* Disjoint mode LS arena (~148 KiB max -> total SPU footprint ~190 KiB / 256 KiB!) */
static union {
    struct {
        vec_float4 x[MAX_K / 4u];
        vec_short8 xq[MAX_GROUPS * 4u];
        int32_t    xsum128_i[MAX_GROUPS + 16u];
        float      xscale[MAX_GROUPS + 16u];
        uint8_t    wbuf[4][W_BUF_BYTES];
        vec_float4 ybuf[MAX_OUT_CHUNK / 4u];
        vec_float4 gate_ls[512u];
    } llm;
    struct {
        uint8_t    kbuf[2][ATTN_BLK * KV_STEP_B];
        uint8_t    vbuf[2][ATTN_BLK * KV_STEP_B];
    } attn;
    struct {
        uint8_t    wbuf[2][GEMM_W_BYTES];                      /* 64 KiB */
        vec_short8 xq[GEMM_XQ_VECS];                           /* 48 KiB */
        int32_t    xsum128_i[GEMM_MAX_G];                      /*  3 KiB */
        float      xscale[GEMM_MAX_G];                         /*  3 KiB */
        vec_float4 bias[GEMM_MAX_M_SPE / 4u];                  /*  2 KiB */
        vec_float4 x_tmp[1024u];                               /* 16 KiB (4096 floats chunked DMA) */
        vec_float4 y_out[GEMM_MAX_B][GEMM_MAX_M_SPE / 4u];     /* 16 KiB */
    } gemm;                                                    /* Total: 152 KiB */
    struct {
        uint8_t    k_q8[VIS_N_MAX * 64u];                      /* 64 KiB */
        uint8_t    v_q8[VIS_N_MAX * 64u];                      /* 64 KiB */
        float      k_sc[VIS_N_MAX];                            /*  4 KiB */
        float      v_sc[VIS_N_MAX];                            /*  4 KiB */
        vec_float4 q_blk[8u * 16u];                            /*  2 KiB */
        vec_float4 o_blk[8u * 16u];                            /*  2 KiB */
        float      scores2[2][VIS_N_MAX + 4u];                 /*  8 KiB */
    } vis;                                                     /* Total: 148 KiB */
} g_ls __attribute__((aligned(128)));

static inline void dma_wait(uint32_t mask) {
    mfc_write_tag_mask(mask);
    mfc_read_tag_status_all();
}

/* Chunked MFC GET supporting >16 KiB transfers (all sizes 16B aligned) */
static inline void dma_get_large(void *ls, uint64_t ea, uint32_t bytes, uint32_t tag) {
    uint8_t *dst = (uint8_t *)ls;
    while (bytes > 0u) {
        uint32_t chunk = bytes > 16384u ? 16384u : bytes;
        mfc_get(dst, ea, chunk, tag, 0, 0);
        dst += chunk;
        ea += chunk;
        bytes -= chunk;
    }
}

static inline vec_float4 spu_fast_expf(vec_float4 x) {
    const vec_float4 lo    = spu_splats(-87.0f);
    const vec_float4 hi    = spu_splats(88.0f);
    const vec_float4 log2e = spu_splats(1.4426950408889634f);
    const vec_float4 ln2   = spu_splats(0.6931471805599453f);
    const vec_float4 half  = spu_splats(0.5f);
    const vec_float4 nhalf = spu_splats(-0.5f);
    const vec_float4 zero  = spu_splats(0.0f);
    const vec_float4 c1    = spu_splats(1.0f);
    const vec_float4 c2    = spu_splats(0.5f);
    const vec_float4 c3    = spu_splats(0.16666667f);
    const vec_float4 c4    = spu_splats(0.041666668f);
    const vec_float4 c5    = spu_splats(0.008333334f);
    const vec_int4   bias  = spu_splats(127);

    vec_uint4 under = spu_cmpgt(lo, x);
    x = spu_sel(x, lo, under);
    x = spu_sel(x, hi, spu_cmpgt(x, hi));

    vec_float4 fx = spu_mul(x, log2e);
    vec_float4 rnd = spu_sel(nhalf, half, spu_cmpgt(fx, zero));
    vec_int4 k = spu_convts(spu_add(fx, rnd), 0);
    vec_float4 kf = spu_convtf(k, 0);
    vec_float4 r = spu_nmsub(kf, ln2, x);

    vec_float4 p = spu_madd(r, c5, c4);
    p = spu_madd(r, p, c3);
    p = spu_madd(r, p, c2);
    p = spu_madd(r, p, c1);
    p = spu_madd(r, p, c1);

    vec_float4 pow2k = (vec_float4)spu_sl(spu_add(k, bias), 23u);
    vec_float4 res = spu_mul(p, pow2k);
    return spu_sel(res, zero, under);
}

static inline vec_float4 spu_fast_recip(vec_float4 a) {
    vec_float4 y = spu_re(a);
    const vec_float4 one = spu_splats(1.0f);
    y = spu_madd(spu_nmsub(a, y, one), y, y);
    y = spu_madd(spu_nmsub(a, y, one), y, y);
    return y;
}

/* 4-wide SIMD gelu_pytorch_tanh: 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3))) */
static inline vec_float4 spu_gelu_tanh(vec_float4 x) {
    const vec_float4 one   = spu_splats(1.0f);
    const vec_float4 two   = spu_splats(2.0f);
    const vec_float4 c0    = spu_splats(0.7978845608028654f); /* sqrt(2/pi) */
    const vec_float4 c1    = spu_splats(0.044715f);
    const vec_float4 neg2  = spu_splats(-2.0f);
    const vec_float4 zero  = spu_splats(0.0f);

    vec_float4 x2 = spu_mul(x, x);
    vec_float4 inner = spu_mul(c0, spu_madd(spu_mul(c1, x2), x, x));
    /* Numerically stable sigmoid(2*inner) = 0.5*(1 + tanh(inner)):
       if inner >= 0: 1 / (1 + exp(-2*inner))
       if inner <  0: exp(2*inner) / (1 + exp(2*inner)) */
    vec_uint4 is_pos = spu_cmpgt(inner, zero);
    vec_float4 arg = spu_sel(spu_mul(two, inner), spu_mul(neg2, inner), is_pos);
    vec_float4 e = spu_fast_expf(arg);
    vec_float4 inv = spu_fast_recip(spu_add(one, e));
    vec_float4 sig = spu_sel(spu_mul(e, inv), inv, is_pos);
    return spu_mul(x, sig);
}

static inline int32_t hsum_i4(vec_int4 v) {
    vec_int4 s1 = spu_add(v, spu_rlqwbyte(v, 8));
    vec_int4 s2 = spu_add(s1, spu_rlqwbyte(s1, 4));
    return spu_extract(s2, 0);
}

static inline float hmax_f4(vec_float4 v) {
    vec_float4 v1 = spu_rlqwbyte(v, 8);
    v = spu_sel(v1, v, spu_cmpgt(v, v1));
    vec_float4 v2 = spu_rlqwbyte(v, 4);
    v = spu_sel(v2, v, spu_cmpgt(v, v2));
    return spu_extract(v, 0);
}

static inline float scalar_fast_expf(float x) {
    return spu_extract(spu_fast_expf(spu_splats(x)), 0);
}

/* Quantize n_groups*32 floats from src -> dst_xq (4 vec_short8/group), dst_xsum128, dst_xscale */
static void quantize_groups(const vec_float4 *src, uint32_t n_groups,
                            vec_short8 *dst_xq, int32_t *dst_xsum128, float *dst_xscale) {
    const vec_uint4  absmask = spu_splats(0x7FFFFFFFu);
    const vec_float4 zero    = spu_splats(0.0f);
    const vec_float4 half    = spu_splats(0.5f);
    const vec_float4 nhalf   = spu_splats(-0.5f);
    const vec_uchar16 pack_s16 = {
         2, 3, 18,19,
         6, 7, 22,23,
        10,11, 26,27,
        14,15, 30,31
    };

    const vec_float4 *xp = src;
    vec_short8 *qp = dst_xq;

    for (uint32_t g = 0; g < n_groups; g++) {
        vec_float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        vec_float4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        xp += 8;

        vec_float4 a0 = (vec_float4)spu_and((vec_uint4)x0, absmask);
        vec_float4 a1 = (vec_float4)spu_and((vec_uint4)x1, absmask);
        vec_float4 a2 = (vec_float4)spu_and((vec_uint4)x2, absmask);
        vec_float4 a3 = (vec_float4)spu_and((vec_uint4)x3, absmask);
        vec_float4 a4 = (vec_float4)spu_and((vec_uint4)x4, absmask);
        vec_float4 a5 = (vec_float4)spu_and((vec_uint4)x5, absmask);
        vec_float4 a6 = (vec_float4)spu_and((vec_uint4)x6, absmask);
        vec_float4 a7 = (vec_float4)spu_and((vec_uint4)x7, absmask);

        vec_float4 m0 = spu_sel(a1, a0, spu_cmpgt(a0, a1));
        vec_float4 m1 = spu_sel(a3, a2, spu_cmpgt(a2, a3));
        vec_float4 m2 = spu_sel(a5, a4, spu_cmpgt(a4, a5));
        vec_float4 m3 = spu_sel(a7, a6, spu_cmpgt(a6, a7));
        vec_float4 m4 = spu_sel(m1, m0, spu_cmpgt(m0, m1));
        vec_float4 m5 = spu_sel(m3, m2, spu_cmpgt(m2, m3));
        float max_abs = hmax_f4(spu_sel(m5, m4, spu_cmpgt(m4, m5)));

        float inv = (max_abs > 1e-30f) ? (2047.0f * spu_extract(spu_fast_recip(spu_splats(max_abs)), 0)) : 0.0f;
        dst_xscale[g] = max_abs * (1.0f / 32752.0f);
        vec_float4 vinv = spu_splats(inv);

        vec_float4 f0 = spu_mul(x0, vinv), f1 = spu_mul(x1, vinv);
        vec_float4 f2 = spu_mul(x2, vinv), f3 = spu_mul(x3, vinv);
        vec_float4 f4 = spu_mul(x4, vinv), f5 = spu_mul(x5, vinv);
        vec_float4 f6 = spu_mul(x6, vinv), f7 = spu_mul(x7, vinv);

        vec_int4 q0 = spu_convts(spu_add(f0, spu_sel(nhalf, half, spu_cmpgt(f0, zero))), 0);
        vec_int4 q1 = spu_convts(spu_add(f1, spu_sel(nhalf, half, spu_cmpgt(f1, zero))), 0);
        vec_int4 q2 = spu_convts(spu_add(f2, spu_sel(nhalf, half, spu_cmpgt(f2, zero))), 0);
        vec_int4 q3 = spu_convts(spu_add(f3, spu_sel(nhalf, half, spu_cmpgt(f3, zero))), 0);
        vec_int4 q4 = spu_convts(spu_add(f4, spu_sel(nhalf, half, spu_cmpgt(f4, zero))), 0);
        vec_int4 q5 = spu_convts(spu_add(f5, spu_sel(nhalf, half, spu_cmpgt(f5, zero))), 0);
        vec_int4 q6 = spu_convts(spu_add(f6, spu_sel(nhalf, half, spu_cmpgt(f6, zero))), 0);
        vec_int4 q7 = spu_convts(spu_add(f7, spu_sel(nhalf, half, spu_cmpgt(f7, zero))), 0);

        vec_int4 s0 = spu_add(spu_add(q0, q1), spu_add(q2, q3));
        vec_int4 s1 = spu_add(spu_add(q4, q5), spu_add(q6, q7));
        dst_xsum128[g] = hsum_i4(spu_add(s0, s1)) << 7;

        qp[0] = (vec_short8)spu_shuffle(spu_sl(q0, 4u), spu_sl(q2, 4u), pack_s16);
        qp[1] = (vec_short8)spu_shuffle(spu_sl(q4, 4u), spu_sl(q6, 4u), pack_s16);
        qp[2] = (vec_short8)spu_shuffle(q1, q3, pack_s16);
        qp[3] = (vec_short8)spu_shuffle(q5, q7, pack_s16);
        qp += 4;
    }
}

/* ==================== Single-vector Q4 x Q11 matvec_4rows (150.7 tok/s v6) ==================== */
static inline vec_float4 matvec_4rows(const vec_uint4 *tile, uint32_t n_groups) {
    const vec_uint4 mask0f = spu_splats(0x0F0F0F0Fu);
    const vec_uint4 maskf0 = spu_splats(0xF0F0F0F0u);
    const vec_uint4 vzero  = spu_splats(0u);

    const vec_uchar16 sh_32 = { 0,19, 0,18,  0,23, 0,22,  0,27, 0,26,  0,31, 0,30 };
    const vec_uchar16 sh_10 = { 0,17, 0,16,  0,21, 0,20,  0,25, 0,24,  0,29, 0,28 };

    const vec_uchar16 sh_lo = { 0,1,2,3, 16,17,18,19, 4,5,6,7, 20,21,22,23 };
    const vec_uchar16 sh_hi = { 8,9,10,11, 24,25,26,27, 12,13,14,15, 28,29,30,31 };
    const vec_uchar16 sh_p0 = { 0,1,2,3, 4,5,6,7, 16,17,18,19, 20,21,22,23 };
    const vec_uchar16 sh_p1 = { 8,9,10,11, 12,13,14,15, 24,25,26,27, 28,29,30,31 };

    vec_float4 total = spu_splats(0.0f);
    const vec_short8 *qp = g_ls.llm.xq;

    #pragma GCC unroll 2
    for (uint32_t g = 0; g < n_groups; g++) {
        vec_float4 scales = (vec_float4)tile[0];
        vec_uint4 pk0 = tile[1], pk1 = tile[2], pk2 = tile[3], pk3 = tile[4];
        tile += 5;

        vec_short8 xl0 = qp[0], xl1 = qp[1], xh0 = qp[2], xh1 = qp[3];
        qp += 4;

        vec_uint4 lo0 = spu_and(pk0, mask0f), lo1 = spu_and(pk1, mask0f);
        vec_uint4 lo2 = spu_and(pk2, mask0f), lo3 = spu_and(pk3, mask0f);
        vec_uint4 hi0 = spu_and(pk0, maskf0), hi1 = spu_and(pk1, maskf0);
        vec_uint4 hi2 = spu_and(pk2, maskf0), hi3 = spu_and(pk3, maskf0);

        vec_short8 w0 = (vec_short8)spu_shuffle(vzero, lo0, sh_32);
        vec_short8 w1 = (vec_short8)spu_shuffle(vzero, lo1, sh_32);
        vec_short8 w2 = (vec_short8)spu_shuffle(vzero, lo2, sh_32);
        vec_short8 w3 = (vec_short8)spu_shuffle(vzero, lo3, sh_32);

        vec_int4 a0 = spu_mule(w0, xl0), a1 = spu_mule(w1, xl0);
        vec_int4 a2 = spu_mule(w2, xl0), a3 = spu_mule(w3, xl0);
        vec_int4 b0 = spu_mulo(w0, xl0), b1 = spu_mulo(w1, xl0);
        vec_int4 b2 = spu_mulo(w2, xl0), b3 = spu_mulo(w3, xl0);

        w0 = (vec_short8)spu_shuffle(vzero, lo0, sh_10);
        w1 = (vec_short8)spu_shuffle(vzero, lo1, sh_10);
        w2 = (vec_short8)spu_shuffle(vzero, lo2, sh_10);
        w3 = (vec_short8)spu_shuffle(vzero, lo3, sh_10);

        a0 = spu_mhhadd(w0, xl1, a0); a1 = spu_mhhadd(w1, xl1, a1);
        a2 = spu_mhhadd(w2, xl1, a2); a3 = spu_mhhadd(w3, xl1, a3);
        b0 = spu_madd(w0, xl1, b0);   b1 = spu_madd(w1, xl1, b1);
        b2 = spu_madd(w2, xl1, b2);   b3 = spu_madd(w3, xl1, b3);

        w0 = (vec_short8)spu_shuffle(vzero, hi0, sh_32);
        w1 = (vec_short8)spu_shuffle(vzero, hi1, sh_32);
        w2 = (vec_short8)spu_shuffle(vzero, hi2, sh_32);
        w3 = (vec_short8)spu_shuffle(vzero, hi3, sh_32);

        a0 = spu_mhhadd(w0, xh0, a0); a1 = spu_mhhadd(w1, xh0, a1);
        a2 = spu_mhhadd(w2, xh0, a2); a3 = spu_mhhadd(w3, xh0, a3);
        b0 = spu_madd(w0, xh0, b0);   b1 = spu_madd(w1, xh0, b1);
        b2 = spu_madd(w2, xh0, b2);   b3 = spu_madd(w3, xh0, b3);

        w0 = (vec_short8)spu_shuffle(vzero, hi0, sh_10);
        w1 = (vec_short8)spu_shuffle(vzero, hi1, sh_10);
        w2 = (vec_short8)spu_shuffle(vzero, hi2, sh_10);
        w3 = (vec_short8)spu_shuffle(vzero, hi3, sh_10);

        a0 = spu_mhhadd(w0, xh1, a0); a1 = spu_mhhadd(w1, xh1, a1);
        a2 = spu_mhhadd(w2, xh1, a2); a3 = spu_mhhadd(w3, xh1, a3);
        b0 = spu_madd(w0, xh1, b0);   b1 = spu_madd(w1, xh1, b1);
        b2 = spu_madd(w2, xh1, b2);   b3 = spu_madd(w3, xh1, b3);

        a0 = spu_add(a0, b0); a1 = spu_add(a1, b1);
        a2 = spu_add(a2, b2); a3 = spu_add(a3, b3);

        vec_int4 t0 = spu_shuffle(a0, a1, sh_lo), t1 = spu_shuffle(a0, a1, sh_hi);
        vec_int4 t2 = spu_shuffle(a2, a3, sh_lo), t3 = spu_shuffle(a2, a3, sh_hi);
        vec_int4 c0 = spu_shuffle(t0, t2, sh_p0), c1 = spu_shuffle(t0, t2, sh_p1);
        vec_int4 c2 = spu_shuffle(t1, t3, sh_p0), c3 = spu_shuffle(t1, t3, sh_p1);

        vec_int4 rsum = spu_add(spu_add(c0, c1), spu_add(c2, c3));
        vec_int4 adj_i = spu_sub(rsum, spu_splats(g_ls.llm.xsum128_i[g]));
        vec_float4 eff_s = spu_mul(scales, spu_splats(g_ls.llm.xscale[g]));
        total = spu_madd(spu_convtf(adj_i, 0), eff_s, total);
    }
    return total;
}

static void run_matvec_out(void) {
    uint32_t K = g_job.K;
    uint32_t n_groups = K >> 5;
    uint32_t tile_bytes = n_groups * 80u;

    uint32_t tiles_per_spe = g_job.p0;
    uint32_t batch_tiles   = g_job.p1;
    uint32_t tile_start    = g_init.spe_id * tiles_per_spe;

    uint32_t x_bytes = K * 4u;
    mfc_get(g_ls.llm.x, g_job.ea_x, x_bytes, TAG_CTRL, 0, 0);

    uint64_t ea_w = g_job.ea_w + (uint64_t)tile_start * (uint64_t)tile_bytes;
    uint64_t ea_y = g_job.ea_y + (uint64_t)tile_start * 16ULL;

    uint32_t rem_tiles = tiles_per_spe;
    uint32_t slot_tiles[4] = {0, 0, 0, 0};

    for (uint32_t s = 0; s < 3u && rem_tiles > 0; s++) {
        uint32_t take = rem_tiles > batch_tiles ? batch_tiles : rem_tiles;
        mfc_get(g_ls.llm.wbuf[s], ea_w, take * tile_bytes, TAG_W0 + s, 0, 0);
        ea_w += (uint64_t)take * (uint64_t)tile_bytes;
        rem_tiles -= take;
        slot_tiles[s] = take;
    }

    dma_wait(1u << TAG_CTRL);
    quantize_groups(g_ls.llm.x, n_groups, g_ls.llm.xq, g_ls.llm.xsum128_i, g_ls.llm.xscale);

    uint32_t cur = 0, out_idx = 0;
    while (slot_tiles[cur] > 0) {
        uint32_t cur_tiles = slot_tiles[cur];
        slot_tiles[cur] = 0;
        uint32_t pf = (cur + 3u) & 3u;
        if (rem_tiles > 0) {
            uint32_t take = rem_tiles > batch_tiles ? batch_tiles : rem_tiles;
            mfc_get(g_ls.llm.wbuf[pf], ea_w, take * tile_bytes, TAG_W0 + pf, 0, 0);
            ea_w += (uint64_t)take * (uint64_t)tile_bytes;
            rem_tiles -= take;
            slot_tiles[pf] = take;
        }
        dma_wait(1u << (TAG_W0 + cur));
        const uint8_t *wp = g_ls.llm.wbuf[cur];
        vec_float4 *yp = g_ls.llm.ybuf + out_idx;
        for (uint32_t t = 0; t < cur_tiles; t++) {
            yp[t] = matvec_4rows((const vec_uint4 *)wp, n_groups);
            wp += tile_bytes;
        }
        out_idx += cur_tiles;
        cur = (cur + 1u) & 3u;
    }

    mfc_put(g_ls.llm.ybuf, ea_y, tiles_per_spe * 16u, TAG_PUT0, 0, 0);
    dma_wait(1u << TAG_PUT0);

    g_stat.total_bytes += (uint64_t)tiles_per_spe * (uint64_t)tile_bytes + x_bytes;
    g_stat.total_flops += 2ULL * (uint64_t)(tiles_per_spe * 4u) * (uint64_t)K;
    g_stat.jobs_done++;
}

static void run_lm_argmax(void) {
    uint32_t K = g_job.K;
    uint32_t n_groups = K >> 5;
    uint32_t tile_bytes = n_groups * 80u;

    /* 128-byte cache-line aligned quad-tile partitioning across all 6 SPEs!
       For M=49280 -> 12320 tiles = 3080 quad-tiles -> 514,514,513,513,513,513 quads (all 128B aligned!) */
    uint32_t total_tiles = g_job.M >> 2;
    uint32_t total_quads = total_tiles >> 2;
    uint32_t base_q = total_quads / g_job.spe_count;
    uint32_t rem_q  = total_quads % g_job.spe_count;
    uint32_t tiles_per_spe = (base_q + (g_init.spe_id < rem_q ? 1u : 0u)) << 2;
    uint32_t tile_start = (g_init.spe_id * base_q + (g_init.spe_id < rem_q ? g_init.spe_id : rem_q)) << 2;
    if (g_init.spe_id == g_job.spe_count - 1u) {
        tiles_per_spe += (total_tiles & 3u);
    }
    uint32_t batch_tiles = g_job.p1;

    uint32_t x_bytes = K * 4u;
    mfc_get(g_ls.llm.x, g_job.ea_x, x_bytes, TAG_CTRL, 0, 0);

    int use_rep = (g_job.ea_xsum8 != 0ULL && g_job.p2 != 0u);
    uint32_t seen_bit_base = 0u;
    if (use_rep) {
        uint32_t row_start = tile_start * 4u;
        uint32_t byte_start_aligned = (row_start >> 3) & ~15u;
        uint32_t byte_end_aligned = (((row_start + tiles_per_spe * 4u + 7u) >> 3) + 15u) & ~15u;
        uint32_t fetch_bytes = byte_end_aligned - byte_start_aligned;
        if (fetch_bytes > sizeof(g_seen)) fetch_bytes = sizeof(g_seen);
        seen_bit_base = row_start - (byte_start_aligned << 3);
        mfc_get(g_seen, g_job.ea_xsum8 + byte_start_aligned, fetch_bytes, TAG_CTRL, 0, 0);
    }

    uint64_t ea_w = g_job.ea_w + (uint64_t)tile_start * (uint64_t)tile_bytes;

    uint32_t rem_tiles = tiles_per_spe;
    uint32_t slot_tiles[4] = {0, 0, 0, 0};

    for (uint32_t s = 0; s < 3u && rem_tiles > 0; s++) {
        uint32_t take = rem_tiles > batch_tiles ? batch_tiles : rem_tiles;
        mfc_get(g_ls.llm.wbuf[s], ea_w, take * tile_bytes, TAG_W0 + s, 0, 0);
        ea_w += (uint64_t)take * (uint64_t)tile_bytes;
        rem_tiles -= take;
        slot_tiles[s] = take;
    }

    dma_wait(1u << TAG_CTRL);
    quantize_groups(g_ls.llm.x, n_groups, g_ls.llm.xq, g_ls.llm.xsum128_i, g_ls.llm.xscale);

    uint32_t cur = 0;
    uint32_t row_base = tile_start * 4u;
    vec_float4 vbest = spu_splats(-1e30f);
    vec_uint4  vidx  = { row_base, row_base + 1u, row_base + 2u, row_base + 3u };
    vec_uint4  vcur  = vidx;
    const vec_uint4 vfour = spu_splats(4u);
    uint32_t bit_pos = seen_bit_base;
    const float rep_pen = 1.18f;
    const float inv_rep = 1.0f / 1.18f;

    while (slot_tiles[cur] > 0) {
        uint32_t cur_tiles = slot_tiles[cur];
        slot_tiles[cur] = 0;
        uint32_t pf = (cur + 3u) & 3u;
        if (rem_tiles > 0) {
            uint32_t take = rem_tiles > batch_tiles ? batch_tiles : rem_tiles;
            mfc_get(g_ls.llm.wbuf[pf], ea_w, take * tile_bytes, TAG_W0 + pf, 0, 0);
            ea_w += (uint64_t)take * (uint64_t)tile_bytes;
            rem_tiles -= take;
            slot_tiles[pf] = take;
        }
        dma_wait(1u << (TAG_W0 + cur));

        const uint8_t *wp = g_ls.llm.wbuf[cur];
        for (uint32_t t = 0; t < cur_tiles; t++) {
            vec_float4 r = matvec_4rows((const vec_uint4 *)wp, n_groups);
            wp += tile_bytes;
            if (use_rep) {
                uint32_t bits = (g_seen[bit_pos >> 3] >> (bit_pos & 7u)) & 15u;
                if (__builtin_expect(bits != 0u, 0)) {
                    float v0 = spu_extract(r, 0), v1 = spu_extract(r, 1);
                    float v2 = spu_extract(r, 2), v3 = spu_extract(r, 3);
                    if (bits & 1u) v0 = (v0 > 0.0f) ? (v0 * inv_rep) : (v0 * rep_pen);
                    if (bits & 2u) v1 = (v1 > 0.0f) ? (v1 * inv_rep) : (v1 * rep_pen);
                    if (bits & 4u) v2 = (v2 > 0.0f) ? (v2 * inv_rep) : (v2 * rep_pen);
                    if (bits & 8u) v3 = (v3 > 0.0f) ? (v3 * inv_rep) : (v3 * rep_pen);
                    vec_float4 rr = { v0, v1, v2, v3 };
                    r = rr;
                }
                bit_pos += 4u;
            }
            vec_uint4 gt = spu_cmpgt(r, vbest);
            vbest = spu_sel(vbest, r, gt);
            vidx  = spu_sel(vidx, vcur, gt);
            vcur  = spu_add(vcur, vfour);
        }
        cur = (cur + 1u) & 3u;
    }

    float best_v = spu_extract(vbest, 0);
    uint32_t best_i = spu_extract(vidx, 0);
    for (int lane = 1; lane < 4; lane++) {
        float v = spu_extract(vbest, lane);
        if (v > best_v) { best_v = v; best_i = spu_extract(vidx, lane); }
    }
    g_stat.best_idx = best_i;
    g_stat.best_val = best_v;

    g_stat.total_bytes += (uint64_t)tiles_per_spe * (uint64_t)tile_bytes + x_bytes;
    g_stat.total_flops += 2ULL * (uint64_t)(tiles_per_spe * 4u) * (uint64_t)K;
    g_stat.jobs_done++;
}

static void run_gate_up_swiglu(void) {
    uint32_t K = g_job.K;
    uint32_t n_groups = K >> 5;
    uint32_t tile_bytes = n_groups * 80u;

    uint32_t tiles_per_spe = g_job.p0;
    uint32_t batch_tiles   = g_job.p1;
    uint32_t tile_start    = g_init.spe_id * tiles_per_spe;
    uint64_t up_byte_off   = g_job.ea_xsum8;

    uint32_t x_bytes = K * 4u;
    mfc_get(g_ls.llm.x, g_job.ea_x, x_bytes, TAG_CTRL, 0, 0);

    uint64_t ea_gate = g_job.ea_w + (uint64_t)tile_start * (uint64_t)tile_bytes;
    uint64_t ea_up   = g_job.ea_w + up_byte_off + (uint64_t)tile_start * (uint64_t)tile_bytes;
    uint64_t ea_y    = g_job.ea_y + (uint64_t)tile_start * 16ULL;

    uint32_t rem_g = tiles_per_spe, rem_u = tiles_per_spe;
    uint32_t slot_tiles[4] = {0, 0, 0, 0};
    uint32_t slot_phase[4] = {0, 0, 0, 0};

    for (uint32_t s = 0; s < 3u; s++) {
        if (rem_g > 0) {
            uint32_t take = rem_g > batch_tiles ? batch_tiles : rem_g;
            mfc_get(g_ls.llm.wbuf[s], ea_gate, take * tile_bytes, TAG_W0 + s, 0, 0);
            ea_gate += (uint64_t)take * (uint64_t)tile_bytes;
            rem_g -= take; slot_tiles[s] = take; slot_phase[s] = 0u;
        } else if (rem_u > 0) {
            uint32_t take = rem_u > batch_tiles ? batch_tiles : rem_u;
            mfc_get(g_ls.llm.wbuf[s], ea_up, take * tile_bytes, TAG_W0 + s, 0, 0);
            ea_up += (uint64_t)take * (uint64_t)tile_bytes;
            rem_u -= take; slot_tiles[s] = take; slot_phase[s] = 1u;
        }
    }

    dma_wait(1u << TAG_CTRL);
    quantize_groups(g_ls.llm.x, n_groups, g_ls.llm.xq, g_ls.llm.xsum128_i, g_ls.llm.xscale);

    const vec_float4 one = spu_splats(1.0f);
    const vec_float4 neg = spu_splats(-1.0f);

    uint32_t cur = 0, g_out_idx = 0, u_out_idx = 0;
    while (slot_tiles[cur] > 0) {
        uint32_t cur_tiles = slot_tiles[cur];
        uint32_t cur_ph    = slot_phase[cur];
        slot_tiles[cur] = 0;

        uint32_t pf = (cur + 3u) & 3u;
        if (rem_g > 0) {
            uint32_t take = rem_g > batch_tiles ? batch_tiles : rem_g;
            mfc_get(g_ls.llm.wbuf[pf], ea_gate, take * tile_bytes, TAG_W0 + pf, 0, 0);
            ea_gate += (uint64_t)take * (uint64_t)tile_bytes;
            rem_g -= take; slot_tiles[pf] = take; slot_phase[pf] = 0u;
        } else if (rem_u > 0) {
            uint32_t take = rem_u > batch_tiles ? batch_tiles : rem_u;
            mfc_get(g_ls.llm.wbuf[pf], ea_up, take * tile_bytes, TAG_W0 + pf, 0, 0);
            ea_up += (uint64_t)take * (uint64_t)tile_bytes;
            rem_u -= take; slot_tiles[pf] = take; slot_phase[pf] = 1u;
        }

        dma_wait(1u << (TAG_W0 + cur));
        const uint8_t *wp = g_ls.llm.wbuf[cur];
        if (cur_ph == 0u) {
            for (uint32_t t = 0; t < cur_tiles; t++) {
                g_ls.llm.gate_ls[g_out_idx++] = matvec_4rows((const vec_uint4 *)wp, n_groups);
                wp += tile_bytes;
            }
        } else {
            for (uint32_t t = 0; t < cur_tiles; t++) {
                vec_float4 u = matvec_4rows((const vec_uint4 *)wp, n_groups);
                wp += tile_bytes;
                vec_float4 gv = g_ls.llm.gate_ls[u_out_idx];
                vec_float4 e  = spu_fast_expf(spu_mul(gv, neg));
                vec_float4 sig = spu_fast_recip(spu_add(one, e));
                g_ls.llm.ybuf[u_out_idx++] = spu_mul(spu_mul(gv, sig), u);
            }
        }
        cur = (cur + 1u) & 3u;
    }

    mfc_put(g_ls.llm.ybuf, ea_y, tiles_per_spe * 16u, TAG_PUT0, 0, 0);
    dma_wait(1u << TAG_PUT0);

    g_stat.total_bytes += 2ULL * (uint64_t)tiles_per_spe * (uint64_t)tile_bytes + x_bytes;
    g_stat.total_flops += 4ULL * (uint64_t)(tiles_per_spe * 4u) * (uint64_t)K;
    g_stat.jobs_done++;
}

/* ==================== CELL_CMD_GEMM_Q4 (Batched Vision / Connector GEMM!) ==================== */
/*
 * Multiplies B input vectors X[B, K] by W_q4[M, K]^T + optional bias[M] + optional GELU_tanh,
 * reading each Q4 weight tile ONCE from XDR DRAM and reusing the unpacked nibbles across all B vectors!
 * Requirements: M % (4 * spe_count) == 0, K % 32 == 0, M/spe_count <= 512.
 */
static void gemm_4rows_batch(const vec_uint4 *tile, uint32_t n_groups, uint32_t B,
                             vec_float4 *acc_out) {
    const vec_uint4 mask0f = spu_splats(0x0F0F0F0Fu);
    const vec_uint4 maskf0 = spu_splats(0xF0F0F0F0u);
    const vec_uint4 vzero  = spu_splats(0u);

    const vec_uchar16 sh_32 = { 0,19, 0,18,  0,23, 0,22,  0,27, 0,26,  0,31, 0,30 };
    const vec_uchar16 sh_10 = { 0,17, 0,16,  0,21, 0,20,  0,25, 0,24,  0,29, 0,28 };

    const vec_uchar16 sh_lo = { 0,1,2,3, 16,17,18,19, 4,5,6,7, 20,21,22,23 };
    const vec_uchar16 sh_hi = { 8,9,10,11, 24,25,26,27, 12,13,14,15, 28,29,30,31 };
    const vec_uchar16 sh_p0 = { 0,1,2,3, 4,5,6,7, 16,17,18,19, 20,21,22,23 };
    const vec_uchar16 sh_p1 = { 8,9,10,11, 12,13,14,15, 24,25,26,27, 28,29,30,31 };

    vec_float4 acc[GEMM_MAX_B];
    for (uint32_t b = 0; b < B; b++) acc[b] = spu_splats(0.0f);

    uint32_t xq_stride = n_groups << 2;

    for (uint32_t g = 0; g < n_groups; g++) {
        vec_float4 scales = (vec_float4)tile[0];
        vec_uint4 pk0 = tile[1], pk1 = tile[2], pk2 = tile[3], pk3 = tile[4];
        tile += 5;

        /* Unpack all 4 rows' Q4 nibbles ONCE and reuse across all B tokens! */
        vec_uint4 lo0 = spu_and(pk0, mask0f), lo1 = spu_and(pk1, mask0f);
        vec_uint4 lo2 = spu_and(pk2, mask0f), lo3 = spu_and(pk3, mask0f);
        vec_uint4 hi0 = spu_and(pk0, maskf0), hi1 = spu_and(pk1, maskf0);
        vec_uint4 hi2 = spu_and(pk2, maskf0), hi3 = spu_and(pk3, maskf0);

        vec_short8 wl0_0 = (vec_short8)spu_shuffle(vzero, lo0, sh_32);
        vec_short8 wl1_0 = (vec_short8)spu_shuffle(vzero, lo1, sh_32);
        vec_short8 wl2_0 = (vec_short8)spu_shuffle(vzero, lo2, sh_32);
        vec_short8 wl3_0 = (vec_short8)spu_shuffle(vzero, lo3, sh_32);

        vec_short8 wl0_1 = (vec_short8)spu_shuffle(vzero, lo0, sh_10);
        vec_short8 wl1_1 = (vec_short8)spu_shuffle(vzero, lo1, sh_10);
        vec_short8 wl2_1 = (vec_short8)spu_shuffle(vzero, lo2, sh_10);
        vec_short8 wl3_1 = (vec_short8)spu_shuffle(vzero, lo3, sh_10);

        vec_short8 wh0_0 = (vec_short8)spu_shuffle(vzero, hi0, sh_32);
        vec_short8 wh1_0 = (vec_short8)spu_shuffle(vzero, hi1, sh_32);
        vec_short8 wh2_0 = (vec_short8)spu_shuffle(vzero, hi2, sh_32);
        vec_short8 wh3_0 = (vec_short8)spu_shuffle(vzero, hi3, sh_32);

        vec_short8 wh0_1 = (vec_short8)spu_shuffle(vzero, hi0, sh_10);
        vec_short8 wh1_1 = (vec_short8)spu_shuffle(vzero, hi1, sh_10);
        vec_short8 wh2_1 = (vec_short8)spu_shuffle(vzero, hi2, sh_10);
        vec_short8 wh3_1 = (vec_short8)spu_shuffle(vzero, hi3, sh_10);

        const vec_short8 *qp = g_ls.gemm.xq + (g << 2);
        const int32_t *sp_sum = g_ls.gemm.xsum128_i + g;
        const float   *sp_sc  = g_ls.gemm.xscale + g;

        for (uint32_t b = 0; b < B; b++) {
            vec_short8 xl0 = qp[0], xl1 = qp[1], xh0 = qp[2], xh1 = qp[3];
            qp += xq_stride;

            vec_int4 a0 = spu_mule(wl0_0, xl0), a1 = spu_mule(wl1_0, xl0);
            vec_int4 a2 = spu_mule(wl2_0, xl0), a3 = spu_mule(wl3_0, xl0);
            vec_int4 b0 = spu_mulo(wl0_0, xl0), b1 = spu_mulo(wl1_0, xl0);
            vec_int4 b2 = spu_mulo(wl2_0, xl0), b3 = spu_mulo(wl3_0, xl0);

            a0 = spu_mhhadd(wl0_1, xl1, a0); a1 = spu_mhhadd(wl1_1, xl1, a1);
            a2 = spu_mhhadd(wl2_1, xl1, a2); a3 = spu_mhhadd(wl3_1, xl1, a3);
            b0 = spu_madd(wl0_1, xl1, b0);   b1 = spu_madd(wl1_1, xl1, b1);
            b2 = spu_madd(wl2_1, xl1, b2);   b3 = spu_madd(wl3_1, xl1, b3);

            a0 = spu_mhhadd(wh0_0, xh0, a0); a1 = spu_mhhadd(wh1_0, xh0, a1);
            a2 = spu_mhhadd(wh2_0, xh0, a2); a3 = spu_mhhadd(wh3_0, xh0, a3);
            b0 = spu_madd(wh0_0, xh0, b0);   b1 = spu_madd(wh1_0, xh0, b1);
            b2 = spu_madd(wh2_0, xh0, b2);   b3 = spu_madd(wh3_0, xh0, b3);

            a0 = spu_mhhadd(wh0_1, xh1, a0); a1 = spu_mhhadd(wh1_1, xh1, a1);
            a2 = spu_mhhadd(wh2_1, xh1, a2); a3 = spu_mhhadd(wh3_1, xh1, a3);
            b0 = spu_madd(wh0_1, xh1, b0);   b1 = spu_madd(wh1_1, xh1, b1);
            b2 = spu_madd(wh2_1, xh1, b2);   b3 = spu_madd(wh3_1, xh1, b3);

            a0 = spu_add(a0, b0); a1 = spu_add(a1, b1);
            a2 = spu_add(a2, b2); a3 = spu_add(a3, b3);

            vec_int4 t0 = spu_shuffle(a0, a1, sh_lo), t1 = spu_shuffle(a0, a1, sh_hi);
            vec_int4 t2 = spu_shuffle(a2, a3, sh_lo), t3 = spu_shuffle(a2, a3, sh_hi);
            vec_int4 c0 = spu_shuffle(t0, t2, sh_p0), c1 = spu_shuffle(t0, t2, sh_p1);
            vec_int4 c2 = spu_shuffle(t1, t3, sh_p0), c3 = spu_shuffle(t1, t3, sh_p1);

            vec_int4 rsum = spu_add(spu_add(c0, c1), spu_add(c2, c3));
            vec_int4 adj_i = spu_sub(rsum, spu_splats(*sp_sum));
            vec_float4 eff_s = spu_mul(scales, spu_splats(*sp_sc));
            acc[b] = spu_madd(spu_convtf(adj_i, 0), eff_s, acc[b]);

            sp_sum += n_groups;
            sp_sc  += n_groups;
        }
    }

    for (uint32_t b = 0; b < B; b++) acc_out[b] = acc[b];
}

static void run_gemm_q4(void) {
    uint32_t M = g_job.M;
    uint32_t K = g_job.K;
    uint32_t B_total = g_job.p0;
    uint32_t act_flag = g_job.p1;
    uint32_t out_stride = g_job.p2; /* floats between output rows (>= M) */

    uint32_t n_groups = K >> 5;
    uint32_t tile_bytes = n_groups * 80u;
    uint32_t tiles_per_spe = (M >> 2) / g_job.spe_count;
    uint32_t tile_start = g_init.spe_id * tiles_per_spe;
    uint32_t rows_per_spe = tiles_per_spe << 2;

    /* Determine max batch size that fits in LS xq/xscale buffers */
    uint32_t max_b = GEMM_MAX_G / n_groups;
    if (max_b > GEMM_MAX_B) max_b = GEMM_MAX_B;
    if (max_b == 0u) max_b = 1u;

    /* Weight batch size per double-buffer slot (128B aligned when possible) */
    uint32_t batch_tiles = GEMM_W_BYTES / tile_bytes;
    if (batch_tiles >= 4u) batch_tiles &= ~3u;
    if (batch_tiles == 0u) batch_tiles = 1u;
    if (batch_tiles > tiles_per_spe) batch_tiles = tiles_per_spe;

    /* Fetch bias slice once if provided */
    int has_bias = (g_job.ea_xsum8 != 0ULL);
    if (has_bias) {
        mfc_get(g_ls.gemm.bias, g_job.ea_xsum8 + (uint64_t)tile_start * 16ULL,
                tiles_per_spe * 16u, TAG_CTRL, 0, 0);
        dma_wait(1u << TAG_CTRL);
    }

    uint64_t ea_w_base = g_job.ea_w + (uint64_t)tile_start * (uint64_t)tile_bytes;

    for (uint32_t b0 = 0; b0 < B_total; b0 += max_b) {
        uint32_t B = B_total - b0;
        if (B > max_b) B = max_b;

        /* Fetch and quantize B input rows (chunking K in 4096-float slices if K > 4096) */
        for (uint32_t b = 0; b < B; b++) {
            uint64_t ea_xb = g_job.ea_x + (uint64_t)(b0 + b) * (uint64_t)K * 4ULL;
            vec_short8 *dst_xq = g_ls.gemm.xq + b * (n_groups << 2);
            int32_t    *dst_sm = g_ls.gemm.xsum128_i + b * n_groups;
            float      *dst_sc = g_ls.gemm.xscale + b * n_groups;

            uint32_t g_done = 0;
            while (g_done < n_groups) {
                uint32_t g_take = n_groups - g_done;
                if (g_take > 128u) g_take = 128u; /* 128 * 32 = 4096 floats = 16 KiB */
                mfc_get(g_ls.gemm.x_tmp, ea_xb + (uint64_t)g_done * 128ULL,
                        g_take * 128u, TAG_CTRL, 0, 0);
                dma_wait(1u << TAG_CTRL);
                quantize_groups(g_ls.gemm.x_tmp, g_take,
                                dst_xq + (g_done << 2),
                                dst_sm + g_done,
                                dst_sc + g_done);
                g_done += g_take;
            }
        }

        /* Double-buffered weight sweep across all tiles_per_spe */
        uint64_t ea_w = ea_w_base;
        uint32_t rem = tiles_per_spe;
        uint32_t slot_n[2] = {0, 0};

        uint32_t take0 = rem > batch_tiles ? batch_tiles : rem;
        dma_get_large(g_ls.gemm.wbuf[0], ea_w, take0 * tile_bytes, TAG_W0);
        ea_w += (uint64_t)take0 * (uint64_t)tile_bytes;
        rem -= take0;
        slot_n[0] = take0;

        uint32_t cur = 0, out_t = 0;
        while (slot_n[cur] > 0u) {
            uint32_t cur_n = slot_n[cur];
            slot_n[cur] = 0;
            uint32_t nxt = cur ^ 1u;
            if (rem > 0u) {
                uint32_t take = rem > batch_tiles ? batch_tiles : rem;
                dma_get_large(g_ls.gemm.wbuf[nxt], ea_w, take * tile_bytes, TAG_W0 + nxt);
                ea_w += (uint64_t)take * (uint64_t)tile_bytes;
                rem -= take;
                slot_n[nxt] = take;
            }

            dma_wait(1u << (TAG_W0 + cur));
            const uint8_t *wp = g_ls.gemm.wbuf[cur];
            for (uint32_t t = 0; t < cur_n; t++) {
                vec_float4 acc[GEMM_MAX_B];
                gemm_4rows_batch((const vec_uint4 *)wp, n_groups, B, acc);
                wp += tile_bytes;

                uint32_t ti = out_t + t;
                if (has_bias) {
                    vec_float4 bv = g_ls.gemm.bias[ti];
                    for (uint32_t b = 0; b < B; b++) acc[b] = spu_add(acc[b], bv);
                }
                if (act_flag == CELL_ACT_GELU_TANH) {
                    for (uint32_t b = 0; b < B; b++) acc[b] = spu_gelu_tanh(acc[b]);
                }
                for (uint32_t b = 0; b < B; b++) g_ls.gemm.y_out[b][ti] = acc[b];
            }
            out_t += cur_n;
            cur = nxt;
        }

        /* Write back B output slices (each tiles_per_spe * 16B = multiple of 128B!) */
        for (uint32_t b = 0; b < B; b++) {
            uint64_t ea_yb = g_job.ea_y
                           + (uint64_t)(b0 + b) * (uint64_t)out_stride * 4ULL
                           + (uint64_t)tile_start * 16ULL;
            mfc_put(g_ls.gemm.y_out[b], ea_yb, tiles_per_spe * 16u, TAG_PUT0, 0, 0);
        }
        dma_wait(1u << TAG_PUT0);
    }

    g_stat.total_bytes += (uint64_t)tiles_per_spe * (uint64_t)tile_bytes * ((B_total + max_b - 1u) / max_b);
    g_stat.total_flops += 2ULL * (uint64_t)B_total * (uint64_t)rows_per_spe * (uint64_t)K;
    g_stat.jobs_done++;
}

/* ==================== CELL_CMD_SWIGLU ==================== */
static void run_swiglu(void) {
    uint32_t H = g_job.M;
    uint32_t per_spe = H / g_job.spe_count;
    uint32_t off_bytes = g_init.spe_id * per_spe * 4u;
    uint32_t bytes = per_spe * 4u;
    uint32_t nvec = per_spe >> 2;

    vec_float4 *gate = (vec_float4 *)g_ls.llm.wbuf[0];
    vec_float4 *up   = (vec_float4 *)g_ls.llm.wbuf[1];
    vec_float4 *out  = g_ls.llm.ybuf;

    mfc_get(gate, g_job.ea_w + off_bytes, bytes, TAG_W0, 0, 0);
    mfc_get(up,   g_job.ea_x + off_bytes, bytes, TAG_W0, 0, 0);
    dma_wait(1u << TAG_W0);

    const vec_float4 one = spu_splats(1.0f);
    const vec_float4 neg = spu_splats(-1.0f);
    for (uint32_t i = 0; i < nvec; i++) {
        vec_float4 g = gate[i];
        vec_float4 e = spu_fast_expf(spu_mul(g, neg));
        vec_float4 sig = spu_fast_recip(spu_add(one, e));
        out[i] = spu_mul(spu_mul(g, sig), up[i]);
    }

    mfc_put(out, g_job.ea_y + off_bytes, bytes, TAG_PUT0, 0, 0);
    dma_wait(1u << TAG_PUT0);
}

/* ==================== Q11 query quantization for Attention (head_dim=64) ==================== */
static void quantize_q64_spu(const vec_float4 *q, vec_short8 *qq_out, int32_t *qsum128_out, float *qscale_out) {
    const vec_uint4  absmask = spu_splats(0x7FFFFFFFu);
    const vec_float4 zero    = spu_splats(0.0f);
    const vec_float4 half    = spu_splats(0.5f);
    const vec_float4 nhalf   = spu_splats(-0.5f);
    const vec_uchar16 pack_s16 = {
         2, 3,  6, 7, 10,11, 14,15,
        18,19, 22,23, 26,27, 30,31
    };
    vec_float4 mx = zero;
    for (uint32_t j = 0; j < 16u; j++) {
        vec_float4 a = (vec_float4)spu_and((vec_uint4)q[j], absmask);
        mx = spu_sel(mx, a, spu_cmpgt(a, mx));
    }
    float max_abs = hmax_f4(mx);
    float inv = (max_abs > 1e-30f) ? (2047.0f * spu_extract(spu_fast_recip(spu_splats(max_abs)), 0)) : 0.0f;
    *qscale_out = max_abs * (1.0f / 2047.0f) * 0.125f; /* 1/sqrt(64) = 0.125 */
    vec_float4 vinv = spu_splats(inv);
    vec_int4 sumv = spu_splats(0);
    for (uint32_t j = 0; j < 8u; j++) {
        vec_float4 f0 = spu_mul(q[2*j],     vinv);
        vec_float4 f1 = spu_mul(q[2*j + 1], vinv);
        vec_int4   i0 = spu_convts(spu_add(f0, spu_sel(nhalf, half, spu_cmpgt(f0, zero))), 0);
        vec_int4   i1 = spu_convts(spu_add(f1, spu_sel(nhalf, half, spu_cmpgt(f1, zero))), 0);
        sumv = spu_add(sumv, spu_add(i0, i1));
        qq_out[j] = (vec_short8)spu_shuffle(i0, i1, pack_s16);
    }
    *qsum128_out = hsum_i4(sumv) << 7;
}

/* ==================== CELL_CMD_VIS_ATTN (100% LS-Resident SigLIP Bidirectional Attention!) ==================== */
static void run_vis_attn(void) {
    uint32_t n_heads = g_job.M;   /* 12 */
    uint32_t N       = g_job.K;   /* 1024 */
    uint32_t id      = g_init.spe_id;
    uint32_t stride_q = N * 256u; /* 1024 * 64 * 4B = 256 KiB per head */
    uint32_t stride_kv = N * 64u; /* 1024 * 64B = 64 KiB per head */
    uint32_t stride_sc = N * 4u;  /* 1024 * 4B = 4 KiB per head */

    const vec_uint4   vzero  = spu_splats(0u);
    const vec_uchar16 u8_lo8 = { 0,16, 0,17, 0,18, 0,19, 0,20, 0,21, 0,22, 0,23 };
    const vec_uchar16 u8_hi8 = { 0,24, 0,25, 0,26, 0,27, 0,28, 0,29, 0,30, 0,31 };
    const vec_uchar16 u8_w0  = { 0,0,0,16, 0,0,0,17, 0,0,0,18, 0,0,0,19 };
    const vec_uchar16 u8_w1  = { 0,0,0,20, 0,0,0,21, 0,0,0,22, 0,0,0,23 };
    const vec_uchar16 u8_w2  = { 0,0,0,24, 0,0,0,25, 0,0,0,26, 0,0,0,27 };
    const vec_uchar16 u8_w3  = { 0,0,0,28, 0,0,0,29, 0,0,0,30, 0,0,0,31 };

    for (uint32_t h = id; h < n_heads; h += g_job.spe_count) {
        /* Load ENTIRE K_head (64 KiB) + V_head (64 KiB) + scales (8 KiB) into Local Store ONCE! */
        dma_get_large(g_ls.vis.k_q8, g_job.ea_x     + (uint64_t)h * stride_kv, stride_kv, TAG_W0);
        dma_get_large(g_ls.vis.v_q8, g_job.ea_xsum8 + (uint64_t)h * stride_kv, stride_kv, TAG_W0);
        mfc_get(g_ls.vis.k_sc, g_job.ea_aux0 + (uint64_t)h * stride_sc, stride_sc, TAG_W0, 0, 0);
        mfc_get(g_ls.vis.v_sc, g_job.ea_aux1 + (uint64_t)h * stride_sc, stride_sc, TAG_W0, 0, 0);
        dma_wait(1u << TAG_W0);

        uint64_t ea_qh = g_job.ea_w + (uint64_t)h * stride_q;
        uint64_t ea_oh = g_job.ea_y + (uint64_t)h * stride_q;

        /* 4-query shared K_q8 unpack: quarters K unpack overhead across all 1024 keys! */
        for (uint32_t q0 = 0; q0 < N; q0 += 4u) {
            uint32_t qn = N - q0;
            if (qn > 4u) qn = 4u;
            mfc_get(g_ls.vis.q_blk, ea_qh + (uint64_t)q0 * 256ULL, qn * 256u, TAG_CTRL, 0, 0);
            dma_wait(1u << TAG_CTRL);

            vec_short8 qq[4][8] __attribute__((aligned(16)));
            int32_t qsum128[4] = {0, 0, 0, 0};
            float qscale[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t qi = 0; qi < qn; qi++) {
                quantize_q64_spu(g_ls.vis.q_blk + qi * 16u, qq[qi], &qsum128[qi], &qscale[qi]);
            }

            /* Store scores for 4 queries in vis.scores (reused per query? No, 4*1024 floats = 16 KiB -> stack or 2 queries!) */
            /* 2-query paired loop fits in 8 KiB stack/LS with zero spill and halves K unpacks! */
            for (uint32_t qb = 0; qb < qn; qb += 2u) {
                uint32_t qm = (qb + 2u <= qn) ? 2u : 1u;
                float max_s0 = -1e30f, max_s1 = -1e30f;
                const vec_uint4 *kp = (const vec_uint4 *)g_ls.vis.k_q8;

                for (uint32_t k = 0; k < N; k++) {
                    vec_short8 k0 = (vec_short8)spu_shuffle(vzero, kp[0], u8_lo8);
                    vec_short8 k1 = (vec_short8)spu_shuffle(vzero, kp[0], u8_hi8);
                    vec_short8 k2 = (vec_short8)spu_shuffle(vzero, kp[1], u8_lo8);
                    vec_short8 k3 = (vec_short8)spu_shuffle(vzero, kp[1], u8_hi8);
                    vec_short8 k4 = (vec_short8)spu_shuffle(vzero, kp[2], u8_lo8);
                    vec_short8 k5 = (vec_short8)spu_shuffle(vzero, kp[2], u8_hi8);
                    vec_short8 k6 = (vec_short8)spu_shuffle(vzero, kp[3], u8_lo8);
                    vec_short8 k7 = (vec_short8)spu_shuffle(vzero, kp[3], u8_hi8);
                    kp += 4;
                    float ks = g_ls.vis.k_sc[k];

                    vec_int4 a0 = spu_mule(qq[qb][0], k0), a1 = spu_mulo(qq[qb][0], k0);
                    a0 = spu_mhhadd(qq[qb][1], k1, a0); a1 = spu_madd(qq[qb][1], k1, a1);
                    a0 = spu_mhhadd(qq[qb][2], k2, a0); a1 = spu_madd(qq[qb][2], k2, a1);
                    a0 = spu_mhhadd(qq[qb][3], k3, a0); a1 = spu_madd(qq[qb][3], k3, a1);
                    a0 = spu_mhhadd(qq[qb][4], k4, a0); a1 = spu_madd(qq[qb][4], k4, a1);
                    a0 = spu_mhhadd(qq[qb][5], k5, a0); a1 = spu_madd(qq[qb][5], k5, a1);
                    a0 = spu_mhhadd(qq[qb][6], k6, a0); a1 = spu_madd(qq[qb][6], k6, a1);
                    a0 = spu_mhhadd(qq[qb][7], k7, a0); a1 = spu_madd(qq[qb][7], k7, a1);
                    float s0 = (float)(hsum_i4(spu_add(a0, a1)) - qsum128[qb]) * (qscale[qb] * ks);
                    g_ls.vis.scores2[0][k] = s0;
                    if (s0 > max_s0) max_s0 = s0;

                    if (qm == 2u) {
                        vec_int4 b0 = spu_mule(qq[qb + 1u][0], k0), b1 = spu_mulo(qq[qb + 1u][0], k0);
                        b0 = spu_mhhadd(qq[qb + 1u][1], k1, b0); b1 = spu_madd(qq[qb + 1u][1], k1, b1);
                        b0 = spu_mhhadd(qq[qb + 1u][2], k2, b0); b1 = spu_madd(qq[qb + 1u][2], k2, b1);
                        b0 = spu_mhhadd(qq[qb + 1u][3], k3, b0); b1 = spu_madd(qq[qb + 1u][3], k3, b1);
                        b0 = spu_mhhadd(qq[qb + 1u][4], k4, b0); b1 = spu_madd(qq[qb + 1u][4], k4, b1);
                        b0 = spu_mhhadd(qq[qb + 1u][5], k5, b0); b1 = spu_madd(qq[qb + 1u][5], k5, b1);
                        b0 = spu_mhhadd(qq[qb + 1u][6], k6, b0); b1 = spu_madd(qq[qb + 1u][6], k6, b1);
                        b0 = spu_mhhadd(qq[qb + 1u][7], k7, b0); b1 = spu_madd(qq[qb + 1u][7], k7, b1);
                        float s1 = (float)(hsum_i4(spu_add(b0, b1)) - qsum128[qb + 1u]) * (qscale[qb + 1u] * ks);
                        g_ls.vis.scores2[1][k] = s1;
                        if (s1 > max_s1) max_s1 = s1;
                    }
                }

                float max_arr[2] = { max_s0, max_s1 };
                for (uint32_t j = 0; j < qm; j++) {
                    vec_float4 vmax = spu_splats(max_arr[j]);
                    vec_float4 *sp = (vec_float4 *)g_ls.vis.scores2[j];
                    vec_float4 vsum = spu_splats(0.0f);
                    for (uint32_t k = 0; k < (N >> 2); k++) {
                        vec_float4 e = spu_fast_expf(spu_sub(sp[k], vmax));
                        sp[k] = e;
                        vsum = spu_add(vsum, e);
                    }
                    vec_float4 vs1 = spu_add(vsum, spu_rlqwbyte(vsum, 8));
                    float sum_exp = spu_extract(spu_add(vs1, spu_rlqwbyte(vs1, 4)), 0);

                    vec_float4 o0=spu_splats(0.0f), o1=o0, o2=o0, o3=o0;
                    vec_float4 o4=o0, o5=o0, o6=o0, o7=o0;
                    vec_float4 o8=o0, o9=o0, o10=o0, o11=o0;
                    vec_float4 o12=o0, o13=o0, o14=o0, o15=o0;
                    float vbias = 0.0f;
                    const float thresh = sum_exp * 5e-5f;
                    const vec_uint4 *vp = (const vec_uint4 *)g_ls.vis.v_q8;

                    for (uint32_t k = 0; k < N; k++) {
                        float w = g_ls.vis.scores2[j][k];
                        if (w > thresh) {
                            float we = w * g_ls.vis.v_sc[k];
                            vbias += we;
                            vec_float4 vw = spu_splats(we);
                            const vec_uint4 *vv = vp + (k << 2);
                            o0  = spu_madd(vw, spu_convtf(spu_shuffle(vzero, vv[0], u8_w0), 0), o0);
                            o1  = spu_madd(vw, spu_convtf(spu_shuffle(vzero, vv[0], u8_w1), 0), o1);
                            o2  = spu_madd(vw, spu_convtf(spu_shuffle(vzero, vv[0], u8_w2), 0), o2);
                            o3  = spu_madd(vw, spu_convtf(spu_shuffle(vzero, vv[0], u8_w3), 0), o3);
                            o4  = spu_madd(vw, spu_convtf(spu_shuffle(vzero, vv[1], u8_w0), 0), o4);
                            o5  = spu_madd(vw, spu_convtf(spu_shuffle(vzero, vv[1], u8_w1), 0), o5);
                            o6  = spu_madd(vw, spu_convtf(spu_shuffle(vzero, vv[1], u8_w2), 0), o6);
                            o7  = spu_madd(vw, spu_convtf(spu_shuffle(vzero, vv[1], u8_w3), 0), o7);
                            o8  = spu_madd(vw, spu_convtf(spu_shuffle(vzero, vv[2], u8_w0), 0), o8);
                            o9  = spu_madd(vw, spu_convtf(spu_shuffle(vzero, vv[2], u8_w1), 0), o9);
                            o10 = spu_madd(vw, spu_convtf(spu_shuffle(vzero, vv[2], u8_w2), 0), o10);
                            o11 = spu_madd(vw, spu_convtf(spu_shuffle(vzero, vv[2], u8_w3), 0), o11);
                            o12 = spu_madd(vw, spu_convtf(spu_shuffle(vzero, vv[3], u8_w0), 0), o12);
                            o13 = spu_madd(vw, spu_convtf(spu_shuffle(vzero, vv[3], u8_w1), 0), o13);
                            o14 = spu_madd(vw, spu_convtf(spu_shuffle(vzero, vv[3], u8_w2), 0), o14);
                            o15 = spu_madd(vw, spu_convtf(spu_shuffle(vzero, vv[3], u8_w3), 0), o15);
                        }
                    }

                    vec_float4 inv = spu_fast_recip(spu_splats(sum_exp));
                    vec_float4 b128 = spu_splats(128.0f * vbias);
                    vec_float4 *dst = g_ls.vis.o_blk + (qb + j) * 16u;
                    dst[0]  = spu_mul(spu_sub(o0,  b128), inv); dst[1]  = spu_mul(spu_sub(o1,  b128), inv);
                    dst[2]  = spu_mul(spu_sub(o2,  b128), inv); dst[3]  = spu_mul(spu_sub(o3,  b128), inv);
                    dst[4]  = spu_mul(spu_sub(o4,  b128), inv); dst[5]  = spu_mul(spu_sub(o5,  b128), inv);
                    dst[6]  = spu_mul(spu_sub(o6,  b128), inv); dst[7]  = spu_mul(spu_sub(o7,  b128), inv);
                    dst[8]  = spu_mul(spu_sub(o8,  b128), inv); dst[9]  = spu_mul(spu_sub(o9,  b128), inv);
                    dst[10] = spu_mul(spu_sub(o10, b128), inv); dst[11] = spu_mul(spu_sub(o11, b128), inv);
                    dst[12] = spu_mul(spu_sub(o12, b128), inv); dst[13] = spu_mul(spu_sub(o13, b128), inv);
                    dst[14] = spu_mul(spu_sub(o14, b128), inv); dst[15] = spu_mul(spu_sub(o15, b128), inv);
                }
            }

            mfc_put(g_ls.vis.o_blk, ea_oh + (uint64_t)q0 * 256ULL, qn * 256u, TAG_PUT0, 0, 0);
            dma_wait(1u << TAG_PUT0);
        }

        g_stat.total_flops += 4ULL * (uint64_t)N * (uint64_t)N * 64ULL;
        g_stat.jobs_done++;
    }
}

/* ==================== CELL_CMD_ATTN (Text Decoder GQA Q8 FlashAttention-2) ==================== */
static void run_attn_group(uint32_t h0, uint32_t n_h, uint32_t kvh, uint32_t seq_len, uint32_t max_seq) {
    uint64_t kv_head_bytes = (uint64_t)max_seq * (uint64_t)KV_STEP_B;
    uint64_t ea_k_base = g_job.ea_x     + (uint64_t)kvh * kv_head_bytes;
    uint64_t ea_v_base = g_job.ea_xsum8 + (uint64_t)kvh * kv_head_bytes;

    mfc_get(g_qvec, g_job.ea_w + (uint64_t)h0 * 256ULL, n_h * 256u, TAG_CTRL, 0, 0);

    uint32_t cur_n = seq_len > ATTN_BLK ? ATTN_BLK : seq_len;
    uint32_t t_done = 0, next_t = cur_n;
    uint32_t cur_dma = (cur_n * KV_STEP_B + 127u) & ~127u;
    mfc_get(g_ls.attn.kbuf[0], ea_k_base, cur_dma, TAG_W0, 0, 0);
    mfc_get(g_ls.attn.vbuf[0], ea_v_base, cur_dma, TAG_W0, 0, 0);
    dma_wait(1u << TAG_CTRL);

    vec_short8 qq[2][8] __attribute__((aligned(16)));
    int32_t qsum128[2] = {0, 0};
    float   qscale[2]  = {0.0f, 0.0f};
    for (uint32_t hi = 0; hi < n_h; hi++) {
        quantize_q64_spu(g_qvec + hi * 16u, qq[hi], &qsum128[hi], &qscale[hi]);
    }

    const vec_uint4   vzero  = spu_splats(0u);
    const vec_uchar16 u8_lo8 = { 0,16, 0,17, 0,18, 0,19, 0,20, 0,21, 0,22, 0,23 };
    const vec_uchar16 u8_hi8 = { 0,24, 0,25, 0,26, 0,27, 0,28, 0,29, 0,30, 0,31 };
    const vec_uchar16 u8_w0  = { 0,0,0,16, 0,0,0,17, 0,0,0,18, 0,0,0,19 };
    const vec_uchar16 u8_w1  = { 0,0,0,20, 0,0,0,21, 0,0,0,22, 0,0,0,23 };
    const vec_uchar16 u8_w2  = { 0,0,0,24, 0,0,0,25, 0,0,0,26, 0,0,0,27 };
    const vec_uchar16 u8_w3  = { 0,0,0,28, 0,0,0,29, 0,0,0,30, 0,0,0,31 };

    float run_max[2] = { -1e30f, -1e30f };
    float run_sum[2] = { 0.0f, 0.0f };
    float run_vbias[2] = { 0.0f, 0.0f };
    for (uint32_t j = 0; j < n_h * 16u; j++) g_ovec[j] = spu_splats(0.0f);

    float scores[2][ATTN_BLK + 4u] __attribute__((aligned(16)));
    uint32_t cur = 0;

    for (;;) {
        uint32_t next = cur ^ 1u;
        uint32_t rem = seq_len - next_t;
        uint32_t next_n = 0;
        if (rem > 0) {
            next_n = rem > ATTN_BLK ? ATTN_BLK : rem;
            uint64_t off = (uint64_t)next_t * (uint64_t)KV_STEP_B;
            uint32_t next_dma = (next_n * KV_STEP_B + 127u) & ~127u;
            mfc_get(g_ls.attn.kbuf[next], ea_k_base + off, next_dma, TAG_W0 + next, 0, 0);
            mfc_get(g_ls.attn.vbuf[next], ea_v_base + off, next_dma, TAG_W0 + next, 0, 0);
        }
        dma_wait(1u << (TAG_W0 + cur));

        float blk_max[2] = { -1e30f, -1e30f };
        const uint8_t *kp = g_ls.attn.kbuf[cur];
        for (uint32_t b = 0; b < cur_n; b++) {
            const vec_uint4 *kv = (const vec_uint4 *)kp;
            float ks = spu_extract((vec_float4)kv[4], 0);
            vec_short8 k0 = (vec_short8)spu_shuffle(vzero, kv[0], u8_lo8);
            vec_short8 k1 = (vec_short8)spu_shuffle(vzero, kv[0], u8_hi8);
            vec_short8 k2 = (vec_short8)spu_shuffle(vzero, kv[1], u8_lo8);
            vec_short8 k3 = (vec_short8)spu_shuffle(vzero, kv[1], u8_hi8);
            vec_short8 k4 = (vec_short8)spu_shuffle(vzero, kv[2], u8_lo8);
            vec_short8 k5 = (vec_short8)spu_shuffle(vzero, kv[2], u8_hi8);
            vec_short8 k6 = (vec_short8)spu_shuffle(vzero, kv[3], u8_lo8);
            vec_short8 k7 = (vec_short8)spu_shuffle(vzero, kv[3], u8_hi8);
            kp += KV_STEP_B;

            vec_int4 a0 = spu_mule(qq[0][0], k0), a1 = spu_mulo(qq[0][0], k0);
            a0 = spu_mhhadd(qq[0][1], k1, a0); a1 = spu_madd(qq[0][1], k1, a1);
            a0 = spu_mhhadd(qq[0][2], k2, a0); a1 = spu_madd(qq[0][2], k2, a1);
            a0 = spu_mhhadd(qq[0][3], k3, a0); a1 = spu_madd(qq[0][3], k3, a1);
            a0 = spu_mhhadd(qq[0][4], k4, a0); a1 = spu_madd(qq[0][4], k4, a1);
            a0 = spu_mhhadd(qq[0][5], k5, a0); a1 = spu_madd(qq[0][5], k5, a1);
            a0 = spu_mhhadd(qq[0][6], k6, a0); a1 = spu_madd(qq[0][6], k6, a1);
            a0 = spu_mhhadd(qq[0][7], k7, a0); a1 = spu_madd(qq[0][7], k7, a1);
            float sa = (float)(hsum_i4(spu_add(a0, a1)) - qsum128[0]) * (qscale[0] * ks);
            scores[0][b] = sa;
            if (sa > blk_max[0]) blk_max[0] = sa;

            if (n_h == 2u) {
                vec_int4 b0 = spu_mule(qq[1][0], k0), b1 = spu_mulo(qq[1][0], k0);
                b0 = spu_mhhadd(qq[1][1], k1, b0); b1 = spu_madd(qq[1][1], k1, b1);
                b0 = spu_mhhadd(qq[1][2], k2, b0); b1 = spu_madd(qq[1][2], k2, b1);
                b0 = spu_mhhadd(qq[1][3], k3, b0); b1 = spu_madd(qq[1][3], k3, b1);
                b0 = spu_mhhadd(qq[1][4], k4, b0); b1 = spu_madd(qq[1][4], k4, b1);
                b0 = spu_mhhadd(qq[1][5], k5, b0); b1 = spu_madd(qq[1][5], k5, b1);
                b0 = spu_mhhadd(qq[1][6], k6, b0); b1 = spu_madd(qq[1][6], k6, b1);
                b0 = spu_mhhadd(qq[1][7], k7, b0); b1 = spu_madd(qq[1][7], k7, b1);
                float sb = (float)(hsum_i4(spu_add(b0, b1)) - qsum128[1]) * (qscale[1] * ks);
                scores[1][b] = sb;
                if (sb > blk_max[1]) blk_max[1] = sb;
            }
        }

        for (uint32_t hi = 0; hi < n_h; hi++) {
            float new_max = blk_max[hi] > run_max[hi] ? blk_max[hi] : run_max[hi];
            vec_float4 *ov = g_ovec + hi * 16u;
            if (t_done > 0 && new_max > run_max[hi]) {
                float alpha = scalar_fast_expf(run_max[hi] - new_max);
                vec_float4 va = spu_splats(alpha);
                run_sum[hi] *= alpha;
                run_vbias[hi] *= alpha;
                for (uint32_t j = 0; j < 16u; j++) ov[j] = spu_mul(ov[j], va);
            }
            run_max[hi] = new_max;
            uint32_t n4 = (cur_n + 3u) & ~3u;
            for (uint32_t b = cur_n; b < n4; b++) scores[hi][b] = -100.0f;
            vec_float4 vmax = spu_splats(new_max);
            vec_float4 *sp = (vec_float4 *)scores[hi];
            for (uint32_t b = 0; b < (n4 >> 2); b++) sp[b] = spu_fast_expf(spu_sub(sp[b], vmax));
        }
        {
            const uint8_t *vp = g_ls.attn.vbuf[cur];
            vec_float4 *ova = g_ovec, *ovb = g_ovec + 16u;
            float ssum0 = 0.0f, vbias0 = 0.0f, ssum1 = 0.0f, vbias1 = 0.0f;
            for (uint32_t b = 0; b < cur_n; b++) {
                const vec_uint4 *vv = (const vec_uint4 *)vp;
                float vs = spu_extract((vec_float4)vv[4], 0);
                vp += KV_STEP_B;
                vec_float4 v0  = spu_convtf(spu_shuffle(vzero, vv[0], u8_w0), 0);
                vec_float4 v1  = spu_convtf(spu_shuffle(vzero, vv[0], u8_w1), 0);
                vec_float4 v2  = spu_convtf(spu_shuffle(vzero, vv[0], u8_w2), 0);
                vec_float4 v3  = spu_convtf(spu_shuffle(vzero, vv[0], u8_w3), 0);
                vec_float4 v4  = spu_convtf(spu_shuffle(vzero, vv[1], u8_w0), 0);
                vec_float4 v5  = spu_convtf(spu_shuffle(vzero, vv[1], u8_w1), 0);
                vec_float4 v6  = spu_convtf(spu_shuffle(vzero, vv[1], u8_w2), 0);
                vec_float4 v7  = spu_convtf(spu_shuffle(vzero, vv[1], u8_w3), 0);
                vec_float4 v8  = spu_convtf(spu_shuffle(vzero, vv[2], u8_w0), 0);
                vec_float4 v9  = spu_convtf(spu_shuffle(vzero, vv[2], u8_w1), 0);
                vec_float4 v10 = spu_convtf(spu_shuffle(vzero, vv[2], u8_w2), 0);
                vec_float4 v11 = spu_convtf(spu_shuffle(vzero, vv[2], u8_w3), 0);
                vec_float4 v12 = spu_convtf(spu_shuffle(vzero, vv[3], u8_w0), 0);
                vec_float4 v13 = spu_convtf(spu_shuffle(vzero, vv[3], u8_w1), 0);
                vec_float4 v14 = spu_convtf(spu_shuffle(vzero, vv[3], u8_w2), 0);
                vec_float4 v15 = spu_convtf(spu_shuffle(vzero, vv[3], u8_w3), 0);

                float w0 = scores[0][b]; ssum0 += w0;
                float we0 = w0 * vs; vbias0 += we0;
                vec_float4 vw0 = spu_splats(we0);
                ova[0]  = spu_madd(vw0, v0,  ova[0]);  ova[1]  = spu_madd(vw0, v1,  ova[1]);
                ova[2]  = spu_madd(vw0, v2,  ova[2]);  ova[3]  = spu_madd(vw0, v3,  ova[3]);
                ova[4]  = spu_madd(vw0, v4,  ova[4]);  ova[5]  = spu_madd(vw0, v5,  ova[5]);
                ova[6]  = spu_madd(vw0, v6,  ova[6]);  ova[7]  = spu_madd(vw0, v7,  ova[7]);
                ova[8]  = spu_madd(vw0, v8,  ova[8]);  ova[9]  = spu_madd(vw0, v9,  ova[9]);
                ova[10] = spu_madd(vw0, v10, ova[10]); ova[11] = spu_madd(vw0, v11, ova[11]);
                ova[12] = spu_madd(vw0, v12, ova[12]); ova[13] = spu_madd(vw0, v13, ova[13]);
                ova[14] = spu_madd(vw0, v14, ova[14]); ova[15] = spu_madd(vw0, v15, ova[15]);

                if (n_h == 2u) {
                    float w1 = scores[1][b]; ssum1 += w1;
                    float we1 = w1 * vs; vbias1 += we1;
                    vec_float4 vw1 = spu_splats(we1);
                    ovb[0]  = spu_madd(vw1, v0,  ovb[0]);  ovb[1]  = spu_madd(vw1, v1,  ovb[1]);
                    ovb[2]  = spu_madd(vw1, v2,  ovb[2]);  ovb[3]  = spu_madd(vw1, v3,  ovb[3]);
                    ovb[4]  = spu_madd(vw1, v4,  ovb[4]);  ovb[5]  = spu_madd(vw1, v5,  ovb[5]);
                    ovb[6]  = spu_madd(vw1, v6,  ovb[6]);  ovb[7]  = spu_madd(vw1, v7,  ovb[7]);
                    ovb[8]  = spu_madd(vw1, v8,  ovb[8]);  ovb[9]  = spu_madd(vw1, v9,  ovb[9]);
                    ovb[10] = spu_madd(vw1, v10, ovb[10]); ovb[11] = spu_madd(vw1, v11, ovb[11]);
                    ovb[12] = spu_madd(vw1, v12, ovb[12]); ovb[13] = spu_madd(vw1, v13, ovb[13]);
                    ovb[14] = spu_madd(vw1, v14, ovb[14]); ovb[15] = spu_madd(vw1, v15, ovb[15]);
                }
            }
            run_sum[0] += ssum0; run_vbias[0] += vbias0;
            if (n_h == 2u) { run_sum[1] += ssum1; run_vbias[1] += vbias1; }
        }

        t_done += cur_n;
        if (next_n == 0) break;
        cur = next; cur_n = next_n; next_t += next_n;
    }

    for (uint32_t hi = 0; hi < n_h; hi++) {
        vec_float4 inv = spu_fast_recip(spu_splats(run_sum[hi]));
        vec_float4 bias = spu_splats(128.0f * run_vbias[hi]);
        vec_float4 *ov = g_ovec + hi * 16u;
        for (uint32_t j = 0; j < 16u; j++) ov[j] = spu_mul(spu_sub(ov[j], bias), inv);
    }

    mfc_put(g_ovec, g_job.ea_y + (uint64_t)h0 * 256ULL, n_h * 256u, TAG_PUT0, 0, 0);
    dma_wait(1u << TAG_PUT0);
}

static void run_attn(void) {
    uint32_t n_heads = g_job.M, seq_len = g_job.K + 1u;
    uint32_t n_kv_heads = g_job.p0, max_seq = g_job.p1;
    uint32_t id = g_init.spe_id;

    if (n_heads == 9u && n_kv_heads == 3u && g_job.spe_count == 6u) {
        uint32_t kvh = id >> 1;
        if ((id & 1u) == 0u) run_attn_group(kvh * 3u, 2u, kvh, seq_len, max_seq);
        else                 run_attn_group(kvh * 3u + 2u, 1u, kvh, seq_len, max_seq);
        return;
    }
    uint32_t kv_mul = n_heads / n_kv_heads;
    for (uint32_t h = id; h < n_heads; h += g_job.spe_count) {
        run_attn_group(h, 1u, h / kv_mul, seq_len, max_seq);
    }
}

int main(unsigned long long speid, unsigned long long argp, unsigned long long envp) {
    (void)speid;
    (void)envp;

    mfc_get(&g_init, argp, sizeof(g_init), TAG_CTRL, 0, 0);
    dma_wait(1u << TAG_CTRL);

    g_stat.spe_id = g_init.spe_id;
    g_stat.last_ticks = 0;
    g_stat.total_ticks = 0;
    g_stat.total_bytes = 0;
    g_stat.total_flops = 0;
    g_stat.jobs_done = 0;

    uint64_t ea_my_stat = g_init.ea_stats + (uint64_t)g_init.spe_id * (uint64_t)sizeof(cell_spe_stat_t);

    /* Ready handshake with PPE */
    spu_write_out_mbox(0xCAFE0000u | g_init.spe_id);

    for (;;) {
        uint32_t seq = spu_read_in_mbox();
        mfc_get(&g_job, g_init.ea_job, sizeof(g_job), TAG_CTRL, 0, 0);
        dma_wait(1u << TAG_CTRL);

        if (g_job.cmd == CELL_CMD_SHUTDOWN) {
            mfc_put(&g_stat, ea_my_stat, sizeof(g_stat), TAG_CTRL, 0, 0);
            dma_wait(1u << TAG_CTRL);
            spu_write_out_mbox(seq);
            break;
        }

        int want_stat = (g_job.cmd == CELL_CMD_LM_ARGMAX ||
                         g_job.cmd == CELL_CMD_GEMM_Q4 ||
                         g_job.cmd == CELL_CMD_VIS_ATTN);
        uint32_t t0 = 0;
        if (want_stat) {
            spu_write_decrementer(0xFFFFFFFFu);
            t0 = spu_read_decrementer();
        }

        if (g_job.cmd == CELL_CMD_MATVEC) {
            run_matvec_out();
        } else if (g_job.cmd == CELL_CMD_LM_ARGMAX) {
            run_lm_argmax();
        } else if (g_job.cmd == CELL_CMD_GATE_UP_SWIGLU) {
            run_gate_up_swiglu();
        } else if (g_job.cmd == CELL_CMD_SWIGLU) {
            run_swiglu();
        } else if (g_job.cmd == CELL_CMD_ATTN) {
            run_attn();
        } else if (g_job.cmd == CELL_CMD_GEMM_Q4) {
            run_gemm_q4();
        } else if (g_job.cmd == CELL_CMD_VIS_ATTN) {
            run_vis_attn();
        }

        if (want_stat) {
            uint32_t t1 = spu_read_decrementer();
            uint32_t dt = t0 - t1;
            g_stat.last_ticks = dt;
            g_stat.total_ticks += dt;
            mfc_put(&g_stat, ea_my_stat, sizeof(g_stat), TAG_PUT0, 0, 0);
            dma_wait(1u << TAG_PUT0);
        }

        spu_write_out_mbox(seq);
    }

    return 0;
}
