/*
 * cell_vlm.c - Bare-Metal Multimodal Vision-Language Engine (SmolVLM-256M-Instruct)
 * for 2006 Sony PlayStation 3 (Cell Broadband Engine: PPE + 6x SPE, 215 MiB XDR DRAM).
 *
 * Zero llama.cpp, zero Python, zero CUDA, zero ML frameworks.
 * Stage 1: 6-SPE SigLIP-base-patch16-512 (Q4xQ11 batched GEMM + LS-resident Q8 Attention)
 *          + 4x4 Pixel Shuffle + Linear Connector -> 64 visual tokens [64 x 576] (144 KiB).
 * Stage 2: 6-SPE SmolLM2-135M Text Decoder (v6 integer Q4xQ11 mpya + 128B DMA + fused SwiGLU
 *          + Q8 KV FlashAttention-2) streaming descriptions at ~140-150 tok/s!
 */
#define _POSIX_C_SOURCE 200809L
#include "../include/cell_vlm_ipc.h"

#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_PNM
#include "../include/stb_image.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#ifdef USE_CELL_SPE
#include <libspe2.h>
#include <cbea_map.h>
#include <pthread.h>
#endif
#ifdef __ALTIVEC__
#include <altivec.h>
#endif

#define MAX_SEQ   512
#define KV_STEP_B 80u

/* Special token IDs for SmolVLM-256M-Instruct (Idefics3) */
#define TOK_IM_START   1u
#define TOK_IM_END     2u
#define TOK_EOS        0u
#define TOK_GLOBAL_IMG 49152u
#define TOK_FAKE_IMG   49189u
#define TOK_IMAGE      49190u
#define TOK_EOU        49279u

/* Endian helpers: .cbin and .ctok are native BIG-ENDIAN (zero swap on PS3 ppc64) */
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
static inline uint16_t be16(uint16_t x) { return x; }
static inline uint32_t be32(uint32_t x) { return x; }
static inline float bef32(const void *p) { float f; memcpy(&f, p, 4); return f; }
#else
static inline uint16_t be16(uint16_t x) { return __builtin_bswap16(x); }
static inline uint32_t be32(uint32_t x) { return __builtin_bswap32(x); }
static inline float bef32(const void *p) {
    uint32_t u;
    memcpy(&u, p, 4);
    u = __builtin_bswap32(u);
    float f;
    memcpy(&f, &u, 4);
    return f;
}
#endif

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *alloc_aligned128(size_t n) {
    void *p = NULL;
    size_t sz = (n + 127u) & ~127u;
    if (sz == 0) sz = 128u;
    if (posix_memalign(&p, 128, sz) != 0 || !p) {
        fprintf(stderr, "FATAL: alloc_aligned128(%zu) failed\n", n);
        exit(1);
    }
    memset(p, 0, sz);
    return p;
}

static size_t align128(size_t x) { return (x + 127u) & ~127u; }
static size_t q4_matrix_bytes(int M, int K) { return (size_t)(M / 4) * (size_t)(K / 32) * 80u; }

static uint64_t read_u64_be_pair(const uint32_t *h, int idx) {
    return ((uint64_t)be32(h[idx]) << 32) | (uint64_t)be32(h[idx + 1]);
}

/* ==================== Tokenizer ==================== */
typedef struct {
    uint32_t vocab_size, n_merges, im_start, im_end, eos_id;
    char **pieces;
    uint16_t *lens;
    uint32_t ht_mask;
    uint64_t *ht_keys;
    uint32_t *ht_ranks;
    uint32_t *ht_merged;
    int byte_to_id[256];
} tok_t;

static uint64_t pair_key(uint32_t a, uint32_t b) {
    return (((uint64_t)a + 1ULL) << 32) | ((uint64_t)b + 1ULL);
}

static uint32_t hash64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    return (uint32_t)k;
}

static void tok_load(tok_t *t, const char *path) {
    memset(t, 0, sizeof(*t));
    for (int i = 0; i < 256; i++) t->byte_to_id[i] = -1;

    FILE *fp = fopen(path, "rb");
    if (!fp) { perror(path); exit(1); }
    fseek(fp, 0, SEEK_END);
    size_t sz = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (!buf || fread(buf, 1, sz, fp) != sz) { perror("fread tok"); exit(1); }
    fclose(fp);

    if (memcmp(buf, "CTOK", 4) != 0) { fprintf(stderr, "FATAL: bad tokenizer magic\n"); exit(1); }
    const uint8_t *p = buf + 4;
    uint32_t hdr[5];
    memcpy(hdr, p, 20); p += 20;
    t->vocab_size = be32(hdr[0]);
    t->n_merges   = be32(hdr[1]);
    t->im_start   = be32(hdr[2]);
    t->im_end     = be32(hdr[3]);
    t->eos_id     = be32(hdr[4]);

    t->pieces = (char **)calloc(t->vocab_size, sizeof(char *));
    t->lens   = (uint16_t *)calloc(t->vocab_size, sizeof(uint16_t));

    for (uint32_t i = 0; i < t->vocab_size; i++) {
        uint16_t len;
        memcpy(&len, p, 2); p += 2;
        len = be16(len);
        t->lens[i] = len;
        t->pieces[i] = (char *)malloc((size_t)len + 1);
        memcpy(t->pieces[i], p, len);
        t->pieces[i][len] = '\0';
        p += len;
        if (len == 1 && i >= 3) {
            uint8_t b = (uint8_t)t->pieces[i][0];
            if (t->byte_to_id[b] < 0) t->byte_to_id[b] = (int)i;
        }
    }

    uint32_t cap = 1;
    while (cap < t->n_merges * 2u) cap <<= 1;
    t->ht_mask = cap - 1;
    t->ht_keys   = (uint64_t *)calloc(cap, sizeof(uint64_t));
    t->ht_ranks  = (uint32_t *)calloc(cap, sizeof(uint32_t));
    t->ht_merged = (uint32_t *)calloc(cap, sizeof(uint32_t));

    for (uint32_t r = 0; r < t->n_merges; r++) {
        uint32_t tr[3];
        memcpy(tr, p, 12); p += 12;
        uint32_t a = be32(tr[0]), b = be32(tr[1]), ab = be32(tr[2]);
        uint64_t k = pair_key(a, b);
        uint32_t idx = hash64(k) & t->ht_mask;
        while (t->ht_keys[idx] != 0 && t->ht_keys[idx] != k) idx = (idx + 1) & t->ht_mask;
        if (t->ht_keys[idx] == 0) {
            t->ht_keys[idx] = k;
            t->ht_ranks[idx] = r;
            t->ht_merged[idx] = ab;
        }
    }
    free(buf);
}

static int tok_lookup_merge(const tok_t *t, uint32_t a, uint32_t b, uint32_t *out_merged) {
    uint64_t k = pair_key(a, b);
    uint32_t idx = hash64(k) & t->ht_mask;
    while (t->ht_keys[idx] != 0) {
        if (t->ht_keys[idx] == k) { *out_merged = t->ht_merged[idx]; return (int)t->ht_ranks[idx]; }
        idx = (idx + 1) & t->ht_mask;
    }
    return -1;
}

static int tok_encode_text(const tok_t *t, const char *text, uint32_t *out, int max_out) {
    int n = 0;
    for (const unsigned char *s = (const unsigned char *)text; *s && n < max_out; s++) {
        int id = t->byte_to_id[*s];
        if (id >= 0) out[n++] = (uint32_t)id;
    }
    for (;;) {
        int best_rank = 0x7FFFFFFF, best_pos = -1;
        uint32_t best_merged = 0;
        for (int i = 0; i + 1 < n; i++) {
            uint32_t m = 0;
            int r = tok_lookup_merge(t, out[i], out[i + 1], &m);
            if (r >= 0 && r < best_rank) { best_rank = r; best_pos = i; best_merged = m; }
        }
        if (best_pos < 0) break;
        out[best_pos] = best_merged;
        memmove(&out[best_pos + 1], &out[best_pos + 2], (size_t)(n - best_pos - 2) * sizeof(uint32_t));
        n--;
    }
    return n;
}

/* ==================== Persistent 6-SPE Pool ==================== */
#ifdef USE_CELL_SPE
typedef struct {
    spe_context_ptr_t ctx[CELL_VLM_NUM_SPES];
    volatile spe_spu_control_area_t *ctrl[CELL_VLM_NUM_SPES];
    pthread_t         thr[CELL_VLM_NUM_SPES];
    cell_spe_init_t  *inits;
    cell_job_t       *job;
    cell_spe_stat_t  *stats;
    spe_program_handle_t *prog;
    uint32_t seq;
    int active;
    int mmio_ok;
} spe_pool_t;

typedef struct {
    spe_context_ptr_t ctx;
    uint64_t argp;
} spe_thr_arg_t;

static spe_thr_arg_t g_thr_args[CELL_VLM_NUM_SPES];

static void *spe_worker_thread(void *p) {
    spe_thr_arg_t *a = (spe_thr_arg_t *)p;
    unsigned int entry = SPE_DEFAULT_ENTRY;
    spe_context_run(a->ctx, &entry, 0, (void *)(uintptr_t)a->argp, NULL, NULL);
    return NULL;
}

static inline void ppc_eieio(void) {
#if defined(__powerpc__) || defined(__powerpc64__)
    __asm__ volatile("eieio" ::: "memory");
#else
    __sync_synchronize();
#endif
}

static inline void ppc_lwsync(void) {
#if defined(__powerpc__) || defined(__powerpc64__)
    __asm__ volatile("lwsync" ::: "memory");
#else
    __sync_synchronize();
#endif
}

static void spe_pool_init(spe_pool_t *pool, const char *spu_elf_path) {
    memset(pool, 0, sizeof(*pool));
    pool->prog = spe_image_open(spu_elf_path);
    if (!pool->prog) { fprintf(stderr, "FATAL: spe_image_open(%s) failed\n", spu_elf_path); exit(1); }
    pool->inits = (cell_spe_init_t *)alloc_aligned128(CELL_VLM_NUM_SPES * sizeof(cell_spe_init_t));
    pool->job   = (cell_job_t *)alloc_aligned128(sizeof(cell_job_t));
    pool->stats = (cell_spe_stat_t *)alloc_aligned128(CELL_VLM_NUM_SPES * sizeof(cell_spe_stat_t));
    pool->mmio_ok = 1;

    for (int i = 0; i < CELL_VLM_NUM_SPES; i++) {
        pool->ctx[i] = spe_context_create(SPE_MAP_PS, NULL);
        if (!pool->ctx[i]) { pool->ctx[i] = spe_context_create(0, NULL); pool->mmio_ok = 0; }
        if (!pool->ctx[i]) { perror("spe_context_create"); exit(1); }
        if (pool->mmio_ok) {
            pool->ctrl[i] = (volatile spe_spu_control_area_t *)spe_ps_area_get(pool->ctx[i], SPE_CONTROL_AREA);
            if (!pool->ctrl[i]) pool->mmio_ok = 0;
        }
        if (spe_program_load(pool->ctx[i], pool->prog) != 0) { perror("spe_program_load"); exit(1); }
        pool->inits[i].ea_job    = (uint64_t)(uintptr_t)pool->job;
        pool->inits[i].ea_stats  = (uint64_t)(uintptr_t)pool->stats;
        pool->inits[i].spe_id    = (uint32_t)i;
        pool->inits[i].spe_count = CELL_VLM_NUM_SPES;

        g_thr_args[i].ctx  = pool->ctx[i];
        g_thr_args[i].argp = (uint64_t)(uintptr_t)&pool->inits[i];
        if (pthread_create(&pool->thr[i], NULL, spe_worker_thread, &g_thr_args[i]) != 0) {
            perror("pthread_create"); exit(1);
        }
    }
    for (int i = 0; i < CELL_VLM_NUM_SPES; i++) {
        unsigned int msg = 0;
        if (pool->mmio_ok) {
            while ((pool->ctrl[i]->SPU_Mbox_Stat & 0xFFu) == 0u) {}
            msg = pool->ctrl[i]->SPU_Out_Mbox;
        } else {
            while (spe_out_mbox_status(pool->ctx[i]) == 0) {}
            spe_out_mbox_read(pool->ctx[i], &msg, 1);
        }
        (void)msg;
    }
    pool->active = 1;
}

static void spe_pool_dispatch(spe_pool_t *pool) {
    ppc_lwsync();
    unsigned int msg = pool->seq;
    if (pool->mmio_ok) {
        for (int i = 0; i < CELL_VLM_NUM_SPES; i++) pool->ctrl[i]->SPU_In_Mbox = msg;
        ppc_eieio();
        for (int i = 0; i < CELL_VLM_NUM_SPES; i++) {
            while ((pool->ctrl[i]->SPU_Mbox_Stat & 0xFFu) == 0u) {}
            unsigned int ack = pool->ctrl[i]->SPU_Out_Mbox;
            (void)ack;
        }
    } else {
        for (int i = 0; i < CELL_VLM_NUM_SPES; i++)
            spe_in_mbox_write(pool->ctx[i], &msg, 1, SPE_MBOX_ALL_BLOCKING);
        for (int i = 0; i < CELL_VLM_NUM_SPES; i++) {
            unsigned int ack = 0;
            while (spe_out_mbox_status(pool->ctx[i]) == 0) {}
            spe_out_mbox_read(pool->ctx[i], &ack, 1);
        }
    }
}

static void spe_pool_matvec(spe_pool_t *pool, const uint8_t *w, const float *x,
                            float *y, int M, int K) {
    uint32_t tile_bytes = (uint32_t)(K / 32) * 80u;
    uint32_t tiles_per_spe = (uint32_t)(M / 4) / CELL_VLM_NUM_SPES;
    uint32_t batch_tiles = 16384u / tile_bytes;
    if ((tile_bytes & 127u) != 0u && batch_tiles >= 4u) batch_tiles &= ~3u;
    if (batch_tiles > 256u) batch_tiles = 256u;
    if (batch_tiles > tiles_per_spe) batch_tiles = tiles_per_spe;

    pool->seq++;
    pool->job->ea_w      = (uint64_t)(uintptr_t)w;
    pool->job->ea_x      = (uint64_t)(uintptr_t)x;
    pool->job->ea_xsum8  = 0ULL;
    pool->job->ea_y      = (uint64_t)(uintptr_t)y;
    pool->job->ea_stats  = (uint64_t)(uintptr_t)pool->stats;
    pool->job->cmd       = CELL_CMD_MATVEC;
    pool->job->seq       = pool->seq;
    pool->job->M         = (uint32_t)M;
    pool->job->K         = (uint32_t)K;
    pool->job->p0        = tiles_per_spe;
    pool->job->p1        = batch_tiles;
    pool->job->spe_count = CELL_VLM_NUM_SPES;
    spe_pool_dispatch(pool);
}

static void spe_pool_gate_up_swiglu(spe_pool_t *pool, const uint8_t *w_gate_up, const float *x,
                                    float *hb, int H, int K) {
    uint32_t tile_bytes = (uint32_t)(K / 32) * 80u;
    uint32_t tiles_per_spe = (uint32_t)(H / 4) / CELL_VLM_NUM_SPES;
    uint32_t batch_tiles = 16384u / tile_bytes;
    if ((tile_bytes & 127u) != 0u && batch_tiles >= 4u) batch_tiles &= ~3u;
    if (batch_tiles > 256u) batch_tiles = 256u;
    if (batch_tiles > tiles_per_spe) batch_tiles = tiles_per_spe;
    uint64_t up_byte_off = (uint64_t)(H / 4) * (uint64_t)tile_bytes;

    pool->seq++;
    pool->job->ea_w      = (uint64_t)(uintptr_t)w_gate_up;
    pool->job->ea_x      = (uint64_t)(uintptr_t)x;
    pool->job->ea_xsum8  = up_byte_off;
    pool->job->ea_y      = (uint64_t)(uintptr_t)hb;
    pool->job->ea_stats  = (uint64_t)(uintptr_t)pool->stats;
    pool->job->cmd       = CELL_CMD_GATE_UP_SWIGLU;
    pool->job->seq       = pool->seq;
    pool->job->M         = (uint32_t)H;
    pool->job->K         = (uint32_t)K;
    pool->job->p0        = tiles_per_spe;
    pool->job->p1        = batch_tiles;
    pool->job->spe_count = CELL_VLM_NUM_SPES;
    spe_pool_dispatch(pool);
}

static void spe_pool_attn(spe_pool_t *pool, const float *q, const uint8_t *k_layer,
                          const uint8_t *v_layer, float *att_out,
                          int n_heads, int n_kv_heads, int head_dim, int pos, int max_seq) {
    pool->seq++;
    pool->job->ea_w      = (uint64_t)(uintptr_t)q;
    pool->job->ea_x      = (uint64_t)(uintptr_t)k_layer;
    pool->job->ea_xsum8  = (uint64_t)(uintptr_t)v_layer;
    pool->job->ea_y      = (uint64_t)(uintptr_t)att_out;
    pool->job->cmd       = CELL_CMD_ATTN;
    pool->job->seq       = pool->seq;
    pool->job->M         = (uint32_t)n_heads;
    pool->job->K         = (uint32_t)pos;
    pool->job->p0        = (uint32_t)n_kv_heads;
    pool->job->p1        = (uint32_t)max_seq;
    pool->job->p2        = (uint32_t)head_dim;
    pool->job->spe_count = CELL_VLM_NUM_SPES;
    spe_pool_dispatch(pool);
}

static uint32_t spe_pool_lm_argmax(spe_pool_t *pool, const uint8_t *w, const float *x,
                                   const uint8_t *seen_bits, int use_rep, int M, int K) {
    uint32_t tile_bytes = (uint32_t)(K / 32) * 80u;
    uint32_t tiles_per_spe = (uint32_t)(M / 4) / CELL_VLM_NUM_SPES;
    uint32_t batch_tiles = 16384u / tile_bytes;
    if ((tile_bytes & 127u) != 0u && batch_tiles >= 4u) batch_tiles &= ~3u;
    if (batch_tiles > 256u) batch_tiles = 256u;
    if (batch_tiles > tiles_per_spe) batch_tiles = tiles_per_spe;

    pool->seq++;
    pool->job->ea_w      = (uint64_t)(uintptr_t)w;
    pool->job->ea_x      = (uint64_t)(uintptr_t)x;
    pool->job->ea_xsum8  = (uint64_t)(uintptr_t)seen_bits;
    pool->job->ea_stats  = (uint64_t)(uintptr_t)pool->stats;
    pool->job->cmd       = CELL_CMD_LM_ARGMAX;
    pool->job->seq       = pool->seq;
    pool->job->M         = (uint32_t)M;
    pool->job->K         = (uint32_t)K;
    pool->job->p0        = tiles_per_spe;
    pool->job->p1        = batch_tiles;
    pool->job->p2        = use_rep ? 1u : 0u;
    pool->job->spe_count = CELL_VLM_NUM_SPES;
    spe_pool_dispatch(pool);

    uint32_t best_i = pool->stats[0].best_idx;
    float best_v = pool->stats[0].best_val;
    for (int i = 1; i < CELL_VLM_NUM_SPES; i++) {
        if (pool->stats[i].best_val > best_v) {
            best_v = pool->stats[i].best_val;
            best_i = pool->stats[i].best_idx;
        }
    }
    return best_i;
}

static void spe_pool_gemm_q4(spe_pool_t *pool, const uint8_t *w, const float *x,
                             const float *bias, float *y, int B, int M, int K,
                             int out_stride, uint32_t act_flag) {
    pool->seq++;
    pool->job->ea_w      = (uint64_t)(uintptr_t)w;
    pool->job->ea_x      = (uint64_t)(uintptr_t)x;
    pool->job->ea_xsum8  = (uint64_t)(uintptr_t)bias;
    pool->job->ea_y      = (uint64_t)(uintptr_t)y;
    pool->job->ea_stats  = (uint64_t)(uintptr_t)pool->stats;
    pool->job->cmd       = CELL_CMD_GEMM_Q4;
    pool->job->seq       = pool->seq;
    pool->job->M         = (uint32_t)M;
    pool->job->K         = (uint32_t)K;
    pool->job->p0        = (uint32_t)B;
    pool->job->p1        = act_flag;
    pool->job->p2        = (uint32_t)out_stride;
    pool->job->spe_count = CELL_VLM_NUM_SPES;
    spe_pool_dispatch(pool);
}

static void spe_pool_vis_attn(spe_pool_t *pool, const float *q_h, const uint8_t *k_q8,
                              const uint8_t *v_q8, const float *k_sc, const float *v_sc,
                              float *o_h, int n_heads, int N) {
    pool->seq++;
    pool->job->ea_w      = (uint64_t)(uintptr_t)q_h;
    pool->job->ea_x      = (uint64_t)(uintptr_t)k_q8;
    pool->job->ea_xsum8  = (uint64_t)(uintptr_t)v_q8;
    pool->job->ea_y      = (uint64_t)(uintptr_t)o_h;
    pool->job->ea_aux0   = (uint64_t)(uintptr_t)k_sc;
    pool->job->ea_aux1   = (uint64_t)(uintptr_t)v_sc;
    pool->job->ea_stats  = (uint64_t)(uintptr_t)pool->stats;
    pool->job->cmd       = CELL_CMD_VIS_ATTN;
    pool->job->seq       = pool->seq;
    pool->job->M         = (uint32_t)n_heads;
    pool->job->K         = (uint32_t)N;
    pool->job->p0        = 64u;
    pool->job->spe_count = CELL_VLM_NUM_SPES;
    spe_pool_dispatch(pool);
}

static void spe_pool_shutdown(spe_pool_t *pool) {
    if (!pool->active) return;
    pool->seq++;
    pool->job->cmd = CELL_CMD_SHUTDOWN;
    pool->job->seq = pool->seq;
    spe_pool_dispatch(pool);
    for (int i = 0; i < CELL_VLM_NUM_SPES; i++) {
        pthread_join(pool->thr[i], NULL);
        spe_context_destroy(pool->ctx[i]);
    }
    spe_image_close(pool->prog);
    pool->active = 0;
}
#endif

/* ==================== Shared CPU / AltiVec Math Helpers ==================== */
static void dequant_row_q4(const uint8_t *w, int row, int K, float *out) {
    int n_groups = K / 32;
    size_t tile_bytes = (size_t)n_groups * 80u;
    const uint8_t *tile = w + (size_t)(row / 4) * tile_bytes;
    int r = row & 3;
    for (int g = 0; g < n_groups; g++) {
        const uint8_t *gp = tile + (size_t)g * 80u;
        float sc = bef32(gp + r * 4);
        const uint8_t *pk = gp + 16 + r * 16;
        for (int lane = 0; lane < 4; lane++) {
            uint32_t word;
            memcpy(&word, pk + lane * 4, 4);
            word = be32(word);
            for (int v = 0; v < 8; v++) {
                int q = (int)((word >> (v * 4)) & 15u) - 8;
                out[g * 32 + v * 4 + lane] = (float)q * sc;
            }
        }
    }
}

static void cpu_matvec_q4(const uint8_t *w, const float *x, const float *bias,
                          float *y, int M, int K, uint32_t act_flag) {
    int n_groups = K / 32;
    size_t tile_bytes = (size_t)n_groups * 80u;
    for (int r0 = 0; r0 < M; r0 += 4) {
        const uint8_t *tile = w + (size_t)(r0 / 4) * tile_bytes;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int g = 0; g < n_groups; g++) {
            const uint8_t *gp = tile + (size_t)g * 80u;
            const float *xg = x + g * 32;
            float sc[4];
            for (int r = 0; r < 4; r++) sc[r] = bef32(gp + r * 4);
            for (int r = 0; r < 4; r++) {
                const uint8_t *pk = gp + 16 + r * 16;
                float s = 0.0f;
                for (int lane = 0; lane < 4; lane++) {
                    uint32_t word;
                    memcpy(&word, pk + lane * 4, 4);
                    word = be32(word);
                    for (int v = 0; v < 8; v++) {
                        int q = (int)((word >> (v * 4)) & 15u) - 8;
                        s += (float)q * xg[v * 4 + lane];
                    }
                }
                acc[r] += s * sc[r];
            }
        }
        for (int r = 0; r < 4; r++) {
            float v = acc[r] + (bias ? bias[r0 + r] : 0.0f);
            if (act_flag == CELL_ACT_GELU_TANH) {
                float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
                v = 0.5f * v * (1.0f + tanhf(inner));
            }
            y[r0 + r] = v;
        }
    }
}

static void cpu_gemm_q4(const uint8_t *w, const float *x, const float *bias,
                        float *y, int B, int M, int K, int out_stride, uint32_t act_flag) {
    for (int b = 0; b < B; b++) {
        cpu_matvec_q4(w, x + (size_t)b * K, bias, y + (size_t)b * out_stride, M, K, act_flag);
    }
}

static void layernorm_row(float *out, const float *x, const float *w, const float *b, int D, float eps) {
    float mean = 0.0f;
#ifdef __ALTIVEC__
    vector float vzero = {0.0f, 0.0f, 0.0f, 0.0f};
    vector float vsum = vzero;
    for (int i = 0; i < D; i += 4) vsum = vec_add(vsum, *(const vector float *)(x + i));
    float sbuf[4] __attribute__((aligned(16)));
    *(vector float *)sbuf = vsum;
    mean = (sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3]) / (float)D;
    vector float vmean = {mean, mean, mean, mean};
    vector float vvar  = vzero;
    for (int i = 0; i < D; i += 4) {
        vector float d = vec_sub(*(const vector float *)(x + i), vmean);
        vvar = vec_madd(d, d, vvar);
    }
    *(vector float *)sbuf = vvar;
    float var = (sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3]) / (float)D;
    float inv = 1.0f / sqrtf(var + eps);
    vector float vinv = {inv, inv, inv, inv};
    for (int i = 0; i < D; i += 4) {
        vector float xn = vec_madd(vec_sub(*(const vector float *)(x + i), vmean), vinv, vzero);
        *(vector float *)(out + i) = vec_madd(xn, *(const vector float *)(w + i), *(const vector float *)(b + i));
    }
#else
    for (int i = 0; i < D; i++) mean += x[i];
    mean /= (float)D;
    float var = 0.0f;
    for (int i = 0; i < D; i++) { float d = x[i] - mean; var += d * d; }
    float inv = 1.0f / sqrtf(var / (float)D + eps);
    for (int i = 0; i < D; i++) out[i] = (x[i] - mean) * inv * w[i] + b[i];
#endif
}

static void rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    float ss = 0.0f;
#ifdef __ALTIVEC__
    vector float vzero = {0.0f, 0.0f, 0.0f, 0.0f};
    vector float vsum = vzero;
    for (int i = 0; i < n; i += 4) {
        vector float vx = *(const vector float *)(x + i);
        vsum = vec_madd(vx, vx, vsum);
    }
    float tmp[4] __attribute__((aligned(16)));
    *(vector float *)tmp = vsum;
    ss = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    vector float vinv = {inv, inv, inv, inv};
    for (int i = 0; i < n; i += 4) {
        vector float vx = *(const vector float *)(x + i);
        vector float vw = *(const vector float *)(w + i);
        *(vector float *)(out + i) = vec_madd(vec_madd(vx, vinv, vzero), vw, vzero);
    }
#else
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
#endif
}

static void add_rmsnorm(float *x, const float *res, float *out, const float *w, int n, float eps) {
    float ss = 0.0f;
#ifdef __ALTIVEC__
    vector float vzero = {0.0f, 0.0f, 0.0f, 0.0f};
    vector float vsum = vzero;
    for (int i = 0; i < n; i += 4) {
        vector float vx = vec_add(*(const vector float *)(x + i), *(const vector float *)(res + i));
        *(vector float *)(x + i) = vx;
        vsum = vec_madd(vx, vx, vsum);
    }
    float tmp[4] __attribute__((aligned(16)));
    *(vector float *)tmp = vsum;
    ss = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    vector float vinv = {inv, inv, inv, inv};
    for (int i = 0; i < n; i += 4) {
        vector float vx = *(const vector float *)(x + i);
        vector float vw = *(const vector float *)(w + i);
        *(vector float *)(out + i) = vec_madd(vec_madd(vx, vinv, vzero), vw, vzero);
    }
#else
    for (int i = 0; i < n; i++) { float v = x[i] + res[i]; x[i] = v; ss += v * v; }
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
#endif
}

static inline void quantize_q8_vec64(const float *src, uint8_t *dst_q8, float *dst_sc) {
    float amax = 0.0f;
    for (int i = 0; i < 64; i++) { float a = fabsf(src[i]); if (a > amax) amax = a; }
    float sc = amax * (1.0f / 127.0f);
    float inv = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
    *dst_sc = sc;
    for (int i = 0; i < 64; i++) {
        float scaled = src[i] * inv;
        int q = (int)(scaled + (scaled >= 0.0f ? 0.5f : -0.5f));
        if (q < -127) q = -127;
        if (q > 127)  q = 127;
        dst_q8[i] = (uint8_t)(q + 128);
    }
}

static inline void quantize_kv_step(uint8_t *dst, const float *src) {
    float sc = 0.0f;
    quantize_q8_vec64(src, dst, &sc);
    memcpy(dst + 64, &sc, 4);
}

static void cpu_vis_attn(const float *q_h, const uint8_t *k_q8, const uint8_t *v_q8,
                         const float *k_sc, const float *v_sc, float *o_h, int n_heads, int N) {
    float *scores = (float *)malloc((size_t)N * sizeof(float));
    for (int h = 0; h < n_heads; h++) {
        const float   *qh = q_h  + (size_t)h * N * 64;
        const uint8_t *kh = k_q8 + (size_t)h * N * 64;
        const uint8_t *vh = v_q8 + (size_t)h * N * 64;
        const float   *ks = k_sc + (size_t)h * N;
        const float   *vs = v_sc + (size_t)h * N;
        float         *oh = o_h  + (size_t)h * N * 64;
        for (int qi = 0; qi < N; qi++) {
            const float *qv = qh + (size_t)qi * 64;
            float max_s = -1e30f;
            for (int ki = 0; ki < N; ki++) {
                const uint8_t *kv = kh + (size_t)ki * 64;
                float dot = 0.0f;
                for (int d = 0; d < 64; d++) dot += qv[d] * (float)((int)kv[d] - 128);
                float s = dot * ks[ki] * 0.125f;
                scores[ki] = s;
                if (s > max_s) max_s = s;
            }
            float sum = 0.0f;
            for (int ki = 0; ki < N; ki++) { scores[ki] = expf(scores[ki] - max_s); sum += scores[ki]; }
            float inv = 1.0f / sum;
            float *ov = oh + (size_t)qi * 64;
            memset(ov, 0, 64 * sizeof(float));
            for (int ki = 0; ki < N; ki++) {
                float w = scores[ki] * inv;
                if (w > 1e-5f) {
                    float we = w * vs[ki];
                    const uint8_t *vv = vh + (size_t)ki * 64;
                    for (int d = 0; d < 64; d++) ov[d] += we * (float)((int)vv[d] - 128);
                }
            }
        }
    }
    free(scores);
}

/* ==================== Stage 1: Vision Encoder (SigLIP-base + Connector) ==================== */
static void print_ansi_preview(const uint8_t *rgb, int W, int H) {
    const int cols = 48, rows = 24;
    printf("\n");
    for (int y = 0; y < rows; y++) {
        printf("  ");
        for (int x = 0; x < cols; x++) {
            int sx = (x * W) / cols;
            int sy0 = ((2 * y) * H) / (2 * rows);
            int sy1 = ((2 * y + 1) * H) / (2 * rows);
            if (sy1 >= H) sy1 = H - 1;
            const uint8_t *p0 = rgb + ((size_t)sy0 * W + sx) * 3;
            const uint8_t *p1 = rgb + ((size_t)sy1 * W + sx) * 3;
            printf("\033[38;2;%d;%d;%dm\033[48;2;%d;%d;%dm\xE2\x96\x80",
                   p0[0], p0[1], p0[2], p1[0], p1[1], p1[2]);
        }
        printf("\033[0m\n");
    }
    printf("\n");
}

static void load_and_resize_image(const char *img_path, float *patch_in, int show_preview) {
    int iw = 0, ih = 0, ic = 0;
    uint8_t *rgb = stbi_load(img_path, &iw, &ih, &ic, 3);
    if (!rgb) {
        fprintf(stderr, "FATAL: failed to load image '%s': %s\n", img_path, stbi_failure_reason());
        exit(1);
    }
    fprintf(stderr, "[cell-vlm] Loaded image '%s' (%dx%d -> 512x512 RGB)\n", img_path, iw, ih);
    if (show_preview) print_ansi_preview(rgb, iw, ih);

    /* Bilinear resize directly into 512x512 RGB normalized [-1, +1] packed as [1024 patches, 3, 16, 16] */
    const int OW = 512, OH = 512;
    for (int oy = 0; oy < OH; oy++) {
        float fy = ((float)oy + 0.5f) * (float)ih / (float)OH - 0.5f;
        int y0 = (int)floorf(fy);
        float wy = fy - (float)y0;
        int y1 = y0 + 1;
        if (y0 < 0) y0 = 0;
        if (y1 >= ih) y1 = ih - 1;
        int gy = oy >> 4, ky = oy & 15;

        for (int ox = 0; ox < OW; ox++) {
            float fx = ((float)ox + 0.5f) * (float)iw / (float)OW - 0.5f;
            int x0 = (int)floorf(fx);
            float wx = fx - (float)x0;
            int x1 = x0 + 1;
            if (x0 < 0) x0 = 0;
            if (x1 >= iw) x1 = iw - 1;
            int gx = ox >> 4, kx = ox & 15;

            const uint8_t *p00 = rgb + ((size_t)y0 * iw + x0) * 3;
            const uint8_t *p01 = rgb + ((size_t)y0 * iw + x1) * 3;
            const uint8_t *p10 = rgb + ((size_t)y1 * iw + x0) * 3;
            const uint8_t *p11 = rgb + ((size_t)y1 * iw + x1) * 3;

            float w00 = (1.0f - wx) * (1.0f - wy);
            float w01 = wx * (1.0f - wy);
            float w10 = (1.0f - wx) * wy;
            float w11 = wx * wy;

            float *dst = patch_in + (size_t)(gy * 32 + gx) * 768u + (size_t)(ky * 16 + kx);
            for (int c = 0; c < 3; c++) {
                float pix = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
                dst[c * 256] = pix * (1.0f / 127.5f) - 1.0f;
            }
        }
    }
    stbi_image_free(rgb);
}

static void load_be_f32_array(const uint8_t *src, float *dst, size_t n) {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    memcpy(dst, src, n * 4);
#else
    for (size_t i = 0; i < n; i++) dst[i] = bef32(src + i * 4);
#endif
}

/* Returns [64 x 576] visual token embeddings and prints Stage 1 timing */
static void run_vision_stage(const char *vis_path, const char *img_path, int show_preview,
                             int use_spe, int show_profile, float *vis_embeds_out
#ifdef USE_CELL_SPE
                             , spe_pool_t *pool
#endif
) {
    double t_all0 = now_sec();
    (void)use_spe;

    /* Load vision binary via mmap + mlock (~60.56 MiB) */
    int fd = open(vis_path, O_RDONLY);
    if (fd < 0) { perror(vis_path); exit(1); }
    struct stat st;
    fstat(fd, &st);
    size_t map_sz = (size_t)st.st_size;
    uint8_t *base = (uint8_t *)mmap(NULL, map_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { perror("mmap vision"); exit(1); }
    close(fd);
    (void)mlock(base, map_sz);

    const uint32_t *h = (const uint32_t *)base;
    if (be32(h[0]) != CELL_VIS_MAGIC) { fprintf(stderr, "FATAL: bad vision magic in %s\n", vis_path); exit(1); }
    uint32_t ver = be32(h[1]);
    int NP   = (int)be32(h[4]);  /* 1024 */
    int VD   = (int)be32(h[5]);  /* 768 */
    int VMLP = (int)be32(h[6]);  /* 3072 */
    int VL   = (int)be32(h[7]);  /* 12 */
    int VH   = (int)be32(h[8]);  /* 12 */
    int SF   = (int)be32(h[10]); /* 4 */
    int TD   = (int)be32(h[11]); /* 576 */
    float ln_eps = bef32(&h[12]);
    uint64_t off_embed    = read_u64_be_pair(h, 14);
    uint64_t off_layers   = read_u64_be_pair(h, 16);
    uint64_t layer_stride = read_u64_be_pair(h, 18);
    uint64_t off_conn     = read_u64_be_pair(h, 20);

    double t_load = now_sec() - t_all0;

    /* Allocate compact vision scratch (~14.7 MiB total) */
    float   *x         = (float *)alloc_aligned128((size_t)NP * VD * 4);       /* 3.0 MiB */
    float   *x_norm    = (float *)alloc_aligned128((size_t)NP * VD * 4);       /* 3.0 MiB (also holds patch_in & pixel_shuffle!) */
    float   *q_h       = (float *)alloc_aligned128((size_t)VH * NP * 64 * 4);  /* 3.0 MiB */
    float   *o_h       = (float *)alloc_aligned128((size_t)VH * NP * 64 * 4);  /* 3.0 MiB */
    uint8_t *k_q8      = (uint8_t *)alloc_aligned128((size_t)VH * NP * 64);    /* 768 KiB */
    uint8_t *v_q8      = (uint8_t *)alloc_aligned128((size_t)VH * NP * 64);    /* 768 KiB */
    float   *k_sc      = (float *)alloc_aligned128((size_t)VH * NP * 4);       /* 48 KiB */
    float   *v_sc      = (float *)alloc_aligned128((size_t)VH * NP * 4);       /* 48 KiB */
    float   *chunk_buf = (float *)alloc_aligned128((size_t)128 * 3 * VD * 4);  /* 1.125 MiB (128*2304 OR 64*3072) */
    float   *fc2_chunk = (float *)alloc_aligned128((size_t)64 * VD * 4);       /* 192 KiB */
    float   *vec_tmp   = (float *)alloc_aligned128((size_t)(4 * VD + 3 * VD + VD + VMLP + VD) * 4); /* ~39 KiB */

    /* 1. Load & resize image into x_norm [1024, 768] */
    double t_img0 = now_sec();
    load_and_resize_image(img_path, x_norm, show_preview);
    double t_img = now_sec() - t_img0;

    /* 2. Patch Embedding (Conv2d 3x16x16 -> 768) + bias + pos_emb */
    double t_enc0 = now_sec();
    const uint8_t *ep = base + off_embed;
    float *pe_b = (float *)alloc_aligned128((size_t)VD * 4);
    float *pos_e = (float *)alloc_aligned128((size_t)NP * VD * 4);
    float *post_w = (float *)alloc_aligned128((size_t)VD * 4);
    float *post_b = (float *)alloc_aligned128((size_t)VD * 4);

    if (ver >= 2u) {
        /* v2: Q4 patch_embedding executed across all 6 Cell SPEs (~0.06s vs 2.92s on PPE!) */
        const uint8_t *pe_q4 = ep;
        ep += align128(q4_matrix_bytes(VD, 768));
        load_be_f32_array(ep, pe_b, (size_t)VD);       ep += (size_t)VD * 4;
        load_be_f32_array(ep, pos_e, (size_t)NP * VD); ep += (size_t)NP * VD * 4;
        load_be_f32_array(ep, post_w, (size_t)VD);     ep += (size_t)VD * 4;
        load_be_f32_array(ep, post_b, (size_t)VD);

        for (int p0 = 0; p0 < NP; p0 += 128) {
            int bn = NP - p0; if (bn > 128) bn = 128;
#ifdef USE_CELL_SPE
            if (use_spe) {
                spe_pool_gemm_q4(pool, pe_q4, x_norm + (size_t)p0 * 768, pe_b,
                                 x + (size_t)p0 * VD, bn, VD, 768, VD, CELL_ACT_NONE);
            } else
#endif
            {
                cpu_gemm_q4(pe_q4, x_norm + (size_t)p0 * 768, pe_b,
                            x + (size_t)p0 * VD, bn, VD, 768, VD, CELL_ACT_NONE);
            }
        }
        for (int i = 0; i < NP * VD; i++) x[i] += pos_e[i];
    } else {
        float *pe_w = (float *)alloc_aligned128((size_t)VD * 768 * 4);
        load_be_f32_array(ep, pe_w, (size_t)VD * 768); ep += (size_t)VD * 768 * 4;
        load_be_f32_array(ep, pe_b, (size_t)VD);       ep += (size_t)VD * 4;
        load_be_f32_array(ep, pos_e, (size_t)NP * VD); ep += (size_t)NP * VD * 4;
        load_be_f32_array(ep, post_w, (size_t)VD);     ep += (size_t)VD * 4;
        load_be_f32_array(ep, post_b, (size_t)VD);
        for (int p = 0; p < NP; p++) {
            const float *pin = x_norm + (size_t)p * 768;
            const float *posp = pos_e + (size_t)p * VD;
            float *dst = x + (size_t)p * VD;
            for (int o = 0; o < VD; o++) {
                const float *wo = pe_w + (size_t)o * 768;
                float sum = 0.0f;
                for (int k = 0; k < 768; k++) sum += pin[k] * wo[k];
                dst[o] = sum + pe_b[o] + posp[o];
            }
        }
        free(pe_w);
    }
    free(pe_b); free(pos_e);
    double t_patch = now_sec() - t_enc0;

    /* Layer weight offsets inside each vision layer */
    size_t bias_hdr_bytes = align128((size_t)(4 * VD + 3 * VD + VD + VMLP + VD) * 4u);
    size_t l_off_qkv = bias_hdr_bytes;
    size_t l_off_o   = l_off_qkv + align128(q4_matrix_bytes(3 * VD, VD));
    size_t l_off_fc1 = l_off_o   + align128(q4_matrix_bytes(VD, VD));
    size_t l_off_fc2 = l_off_fc1 + align128(q4_matrix_bytes(VMLP, VD));

    double t_gemm = 0.0, t_vattn = 0.0, t_ln = 0.0;

    /* 3. 12 SigLIP Encoder Layers */
    for (int l = 0; l < VL; l++) {
        const uint8_t *lb = base + off_layers + (uint64_t)l * layer_stride;
        float *ln1_w = vec_tmp;
        float *ln1_b = ln1_w + VD;
        float *ln2_w = ln1_b + VD;
        float *ln2_b = ln2_w + VD;
        float *b_qkv = ln2_b + VD;
        float *b_o   = b_qkv + 3 * VD;
        float *b_fc1 = b_o   + VD;
        float *b_fc2 = b_fc1 + VMLP;
        load_be_f32_array(lb, vec_tmp, (size_t)(4 * VD + 3 * VD + VD + VMLP + VD));

        double tl0 = now_sec();
        for (int p = 0; p < NP; p++) layernorm_row(x_norm + (size_t)p * VD, x + (size_t)p * VD, ln1_w, ln1_b, VD, ln_eps);
        t_ln += now_sec() - tl0;

        /* Chunked QKV GEMM (128 patches at a time -> scatter Q_h, K_q8, V_q8) */
        for (int p0 = 0; p0 < NP; p0 += 128) {
            int bn = NP - p0; if (bn > 128) bn = 128;
            double tg0 = now_sec();
#ifdef USE_CELL_SPE
            if (use_spe) {
                spe_pool_gemm_q4(pool, lb + l_off_qkv, x_norm + (size_t)p0 * VD, b_qkv,
                                 chunk_buf, bn, 3 * VD, VD, 3 * VD, CELL_ACT_NONE);
            } else
#endif
            {
                cpu_gemm_q4(lb + l_off_qkv, x_norm + (size_t)p0 * VD, b_qkv,
                            chunk_buf, bn, 3 * VD, VD, 3 * VD, CELL_ACT_NONE);
            }
            t_gemm += now_sec() - tg0;

            for (int i = 0; i < bn; i++) {
                int p = p0 + i;
                const float *row = chunk_buf + (size_t)i * (3 * VD);
                const float *qr = row;
                const float *kr = row + VD;
                const float *vr = row + 2 * VD;
                for (int hd = 0; hd < VH; hd++) {
                    memcpy(q_h + ((size_t)hd * NP + p) * 64, qr + hd * 64, 64 * 4);
                    quantize_q8_vec64(kr + hd * 64, k_q8 + ((size_t)hd * NP + p) * 64, &k_sc[(size_t)hd * NP + p]);
                    quantize_q8_vec64(vr + hd * 64, v_q8 + ((size_t)hd * NP + p) * 64, &v_sc[(size_t)hd * NP + p]);
                }
            }
        }

        /* Bidirectional Multi-Head Attention (12 heads, N=1024, HD=64) */
        double ta0 = now_sec();
#ifdef USE_CELL_SPE
        if (use_spe) {
            spe_pool_vis_attn(pool, q_h, k_q8, v_q8, k_sc, v_sc, o_h, VH, NP);
        } else
#endif
        {
            cpu_vis_attn(q_h, k_q8, v_q8, k_sc, v_sc, o_h, VH, NP);
        }
        t_vattn += now_sec() - ta0;

        /* Gather O_h[12, 1024, 64] -> x_norm[1024, 768] */
        for (int p = 0; p < NP; p++) {
            float *dst = x_norm + (size_t)p * VD;
            for (int hd = 0; hd < VH; hd++) {
                memcpy(dst + hd * 64, o_h + ((size_t)hd * NP + p) * 64, 64 * 4);
            }
        }

        /* W_o projection + residual add into x */
        for (int p0 = 0; p0 < NP; p0 += 128) {
            int bn = NP - p0; if (bn > 128) bn = 128;
            double tg0 = now_sec();
#ifdef USE_CELL_SPE
            if (use_spe) {
                spe_pool_gemm_q4(pool, lb + l_off_o, x_norm + (size_t)p0 * VD, b_o,
                                 chunk_buf, bn, VD, VD, VD, CELL_ACT_NONE);
            } else
#endif
            {
                cpu_gemm_q4(lb + l_off_o, x_norm + (size_t)p0 * VD, b_o,
                            chunk_buf, bn, VD, VD, VD, CELL_ACT_NONE);
            }
            t_gemm += now_sec() - tg0;
            float *xp = x + (size_t)p0 * VD;
            for (int i = 0; i < bn * VD; i++) xp[i] += chunk_buf[i];
        }

        /* LayerNorm 2 + Chunked MLP (64 patches at a time: FC1+GELU -> FC2 -> residual add) */
        tl0 = now_sec();
        for (int p = 0; p < NP; p++) layernorm_row(x_norm + (size_t)p * VD, x + (size_t)p * VD, ln2_w, ln2_b, VD, ln_eps);
        t_ln += now_sec() - tl0;

        for (int p0 = 0; p0 < NP; p0 += 64) {
            int bn = NP - p0; if (bn > 64) bn = 64;
            double tg0 = now_sec();
#ifdef USE_CELL_SPE
            if (use_spe) {
                spe_pool_gemm_q4(pool, lb + l_off_fc1, x_norm + (size_t)p0 * VD, b_fc1,
                                 chunk_buf, bn, VMLP, VD, VMLP, CELL_ACT_GELU_TANH);
                spe_pool_gemm_q4(pool, lb + l_off_fc2, chunk_buf, b_fc2,
                                 fc2_chunk, bn, VD, VMLP, VD, CELL_ACT_NONE);
            } else
#endif
            {
                cpu_gemm_q4(lb + l_off_fc1, x_norm + (size_t)p0 * VD, b_fc1,
                            chunk_buf, bn, VMLP, VD, VMLP, CELL_ACT_GELU_TANH);
                cpu_gemm_q4(lb + l_off_fc2, chunk_buf, b_fc2,
                            fc2_chunk, bn, VD, VMLP, VD, CELL_ACT_NONE);
            }
            t_gemm += now_sec() - tg0;
            float *xp = x + (size_t)p0 * VD;
            for (int i = 0; i < bn * VD; i++) xp[i] += fc2_chunk[i];
        }
    }

    /* 4. Post-LayerNorm */
    for (int p = 0; p < NP; p++) layernorm_row(x + (size_t)p * VD, x + (size_t)p * VD, post_w, post_b, VD, ln_eps);

    /* 5. Exact Idefics3 4x4 Pixel Shuffle: [32, 32, 768] -> [64, 12288] (reuse x_norm 3.0 MiB!) */
    int OH = 32 / SF, OW = 32 / SF; /* 8, 8 */
    int conn_K = VD * SF * SF;      /* 12288 */
    for (int oh = 0; oh < OH; oh++) {
        for (int ow = 0; ow < OW; ow++) {
            float *dst = x_norm + (size_t)(oh * OW + ow) * conn_K;
            for (int dh = 0; dh < SF; dh++) {
                for (int dw = 0; dw < SF; dw++) {
                    int src_p = (oh * SF + dh) * 32 + (ow * SF + dw);
                    memcpy(dst + (size_t)(dh * SF + dw) * VD, x + (size_t)src_p * VD, (size_t)VD * 4);
                }
            }
        }
    }

    /* 6. Connector Linear Projection [64, 12288] @ [576, 12288]^T -> vis_embeds_out[64, 576] */
    double t_c0 = now_sec();
#ifdef USE_CELL_SPE
    if (use_spe) {
        spe_pool_gemm_q4(pool, base + off_conn, x_norm, NULL, vis_embeds_out, 64, TD, conn_K, TD, CELL_ACT_NONE);
    } else
#endif
    {
        cpu_gemm_q4(base + off_conn, x_norm, NULL, vis_embeds_out, 64, TD, conn_K, TD, CELL_ACT_NONE);
    }
    double t_conn = now_sec() - t_c0;
    double t_enc_total = now_sec() - t_enc0;

    fprintf(stderr,
            "[cell-vlm] Vision SigLIP-base (512x512 -> 64 tokens): %.2fs (%.1f GOPS effective) "
            "[load=%.2fs img=%.2fs patch=%.2fs gemm=%.2fs attn=%.2fs ln=%.2fs conn=%.2fs]\n",
            t_enc_total, 194.0 / t_enc_total, t_load, t_img, t_patch, t_gemm, t_vattn, t_ln, t_conn);
    (void)show_profile;

    /* Release ALL Stage 1 vision RAM immediately before pinning Stage 2 text decoder! */
    free(x); free(x_norm); free(q_h); free(o_h);
    free(k_q8); free(v_q8); free(k_sc); free(v_sc);
    free(chunk_buf); free(fc2_chunk); free(vec_tmp);
    free(post_w); free(post_b);
    (void)munlock(base, map_sz);
    munmap(base, map_sz);
}

/* ==================== Stage 2: Text Decoder (SmolLM2-135M v6 Engine) ==================== */
typedef struct {
    int dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim, vocab_size, group_size;
    float rms_eps, rope_theta;
    uint64_t off_embed, off_lm_head, off_norms, off_layers, layer_stride, total_size;
    uint8_t *base;
    size_t map_size;
    size_t lock_size;
    float *attn_norm;
    float *ffn_norm;
    float *final_norm;
    size_t l_off_qkv, l_off_o, l_off_gate_up, l_off_down;
} text_model_t;

static void text_model_load(text_model_t *m, const char *path) {
    memset(m, 0, sizeof(*m));
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); exit(1); }
    struct stat st;
    fstat(fd, &st);
    m->map_size = (size_t)st.st_size;
    m->base = (uint8_t *)mmap(NULL, m->map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m->base == MAP_FAILED) { perror("mmap text"); exit(1); }
    close(fd);

    const uint32_t *h = (const uint32_t *)m->base;
    if (be32(h[0]) != CELL_LLM_MAGIC) { fprintf(stderr, "FATAL: bad text magic in %s\n", path); exit(1); }
    uint32_t ver = be32(h[1]);
    m->dim        = (int)be32(h[2]);
    m->hidden_dim = (int)be32(h[3]);
    m->n_layers   = (int)be32(h[4]);
    m->n_heads    = (int)be32(h[5]);
    m->n_kv_heads = (int)be32(h[6]);
    m->head_dim   = (int)be32(h[7]);
    m->vocab_size = (int)be32(h[8]);
    m->group_size = (int)be32(h[9]);
    m->rms_eps    = bef32(&h[10]);
    m->rope_theta = bef32(&h[11]);
    m->off_embed    = read_u64_be_pair(h, 12);
    m->off_norms    = read_u64_be_pair(h, 14);
    m->off_layers   = read_u64_be_pair(h, 16);
    m->layer_stride = read_u64_be_pair(h, 18);
    m->total_size   = read_u64_be_pair(h, 20);
    m->off_lm_head  = (ver >= 2u) ? read_u64_be_pair(h, 22) : m->off_embed;

    /* Pin the ENTIRE text decoder (~97.25 MiB, including embed_tokens) in XDR DRAM
       so generated tokens NEVER page-fault on the PS3's 5400-RPM HDD! */
    m->lock_size = m->map_size;
    (void)mlock(m->base, m->lock_size);

    int D = m->dim, H = m->hidden_dim, KV = m->n_kv_heads * m->head_dim;
    m->l_off_qkv     = 0;
    m->l_off_o       = align128(q4_matrix_bytes(D + 2 * KV, D));
    m->l_off_gate_up = m->l_off_o + align128(q4_matrix_bytes(D, D));
    m->l_off_down    = m->l_off_gate_up + align128(q4_matrix_bytes(2 * H, D));

    m->attn_norm  = (float *)alloc_aligned128((size_t)m->n_layers * D * 4);
    m->ffn_norm   = (float *)alloc_aligned128((size_t)m->n_layers * D * 4);
    m->final_norm = (float *)alloc_aligned128((size_t)D * 4);

    const uint8_t *np = m->base + m->off_norms;
    for (int l = 0; l < m->n_layers; l++) {
        load_be_f32_array(np, m->attn_norm + (size_t)l * D, D); np += (size_t)D * 4;
        load_be_f32_array(np, m->ffn_norm  + (size_t)l * D, D); np += (size_t)D * 4;
    }
    load_be_f32_array(np, m->final_norm, D);
}

typedef struct {
    float *x, *xb, *xb2, *qkv, *hb, *hb2, *logits;
    uint8_t *k_cache, *v_cache;
    float *rope_cos, *rope_sin;
    uint8_t *seen_bits;
} run_state_t;

static void state_init(run_state_t *s, const text_model_t *m) {
    int D = m->dim, H = m->hidden_dim, KV = m->n_kv_heads * m->head_dim, HD = m->head_dim;
    s->x      = (float *)alloc_aligned128((size_t)D * 4);
    s->xb     = (float *)alloc_aligned128((size_t)D * 4);
    s->xb2    = (float *)alloc_aligned128((size_t)D * 4);
    s->qkv    = (float *)alloc_aligned128((size_t)(D + 2 * KV) * 4);
    s->hb     = (float *)alloc_aligned128((size_t)(2 * H) * 4);
    s->hb2    = (float *)alloc_aligned128((size_t)H * 4);
    s->logits = (float *)alloc_aligned128((size_t)m->vocab_size * 4);

    size_t kv_bytes = (size_t)m->n_layers * (size_t)m->n_kv_heads * (size_t)MAX_SEQ * KV_STEP_B;
    s->k_cache = (uint8_t *)alloc_aligned128(kv_bytes);
    s->v_cache = (uint8_t *)alloc_aligned128(kv_bytes);

    int half = HD / 2;
    s->rope_cos = (float *)alloc_aligned128((size_t)MAX_SEQ * half * 4);
    s->rope_sin = (float *)alloc_aligned128((size_t)MAX_SEQ * half * 4);
    for (int p = 0; p < MAX_SEQ; p++) {
        for (int i = 0; i < half; i++) {
            double freq = 1.0 / pow((double)m->rope_theta, (double)(2 * i) / (double)HD);
            double ang = (double)p * freq;
            s->rope_cos[p * half + i] = (float)cos(ang);
            s->rope_sin[p * half + i] = (float)sin(ang);
        }
    }
    s->seen_bits = (uint8_t *)alloc_aligned128((size_t)((m->vocab_size + 7) / 8) + 128u);
}

static void apply_rope(float *q, float *k, int n_heads, int n_kv_heads, int head_dim,
                       const float *cos_row, const float *sin_row) {
    int half = head_dim / 2;
#ifdef __ALTIVEC__
    vector float vzero = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int h = 0; h < n_heads; h++) {
        float *v = q + h * head_dim;
        for (int i = 0; i < half; i += 4) {
            vector float c  = *(const vector float *)(cos_row + i);
            vector float sn = *(const vector float *)(sin_row + i);
            vector float a  = *(const vector float *)(v + i);
            vector float b  = *(const vector float *)(v + i + half);
            *(vector float *)(v + i)        = vec_sub(vec_madd(a, c, vzero), vec_madd(b, sn, vzero));
            *(vector float *)(v + i + half) = vec_madd(b, c, vec_madd(a, sn, vzero));
        }
    }
    for (int h = 0; h < n_kv_heads; h++) {
        float *v = k + h * head_dim;
        for (int i = 0; i < half; i += 4) {
            vector float c  = *(const vector float *)(cos_row + i);
            vector float sn = *(const vector float *)(sin_row + i);
            vector float a  = *(const vector float *)(v + i);
            vector float b  = *(const vector float *)(v + i + half);
            *(vector float *)(v + i)        = vec_sub(vec_madd(a, c, vzero), vec_madd(b, sn, vzero));
            *(vector float *)(v + i + half) = vec_madd(b, c, vec_madd(a, sn, vzero));
        }
    }
#else
    for (int h = 0; h < n_heads; h++) {
        float *v = q + h * head_dim;
        for (int i = 0; i < half; i++) {
            float c = cos_row[i], sn = sin_row[i];
            float a = v[i], b = v[i + half];
            v[i]        = a * c - b * sn;
            v[i + half] = b * c + a * sn;
        }
    }
    for (int h = 0; h < n_kv_heads; h++) {
        float *v = k + h * head_dim;
        for (int i = 0; i < half; i++) {
            float c = cos_row[i], sn = sin_row[i];
            float a = v[i], b = v[i + half];
            v[i]        = a * c - b * sn;
            v[i + half] = b * c + a * sn;
        }
    }
#endif
}

static void cpu_text_attn(const text_model_t *m, const float *q, const uint8_t *k_layer,
                          const uint8_t *v_layer, float *att_out, int pos) {
    int NH = m->n_heads, NKV = m->n_kv_heads, HD = m->head_dim, kv_mul = NH / NKV;
    float scores[MAX_SEQ];
    for (int h = 0; h < NH; h++) {
        const float *qh = q + h * HD;
        int kvh = h / kv_mul;
        const uint8_t *kh = k_layer + (size_t)kvh * MAX_SEQ * KV_STEP_B;
        const uint8_t *vh = v_layer + (size_t)kvh * MAX_SEQ * KV_STEP_B;
        float max_s = -1e30f;
        for (int t = 0; t <= pos; t++) {
            const uint8_t *kt = kh + (size_t)t * KV_STEP_B;
            float ks; memcpy(&ks, kt + 64, 4);
            float dot = 0.0f;
            for (int d = 0; d < HD; d++) dot += qh[d] * (float)((int)kt[d] - 128);
            float s = dot * ks * 0.125f;
            scores[t] = s;
            if (s > max_s) max_s = s;
        }
        float sum = 0.0f;
        for (int t = 0; t <= pos; t++) { scores[t] = expf(scores[t] - max_s); sum += scores[t]; }
        float inv = 1.0f / sum;
        float *oh = att_out + h * HD;
        memset(oh, 0, (size_t)HD * 4);
        for (int t = 0; t <= pos; t++) {
            float w = scores[t] * inv;
            const uint8_t *vt = vh + (size_t)t * KV_STEP_B;
            float vs; memcpy(&vs, vt + 64, 4);
            float we = w * vs;
            for (int d = 0; d < HD; d++) oh[d] += we * (float)((int)vt[d] - 128);
        }
    }
}

static uint32_t forward_step(const text_model_t *m, run_state_t *s, uint32_t token,
                             const float *override_embed, int pos, int compute_logits,
                             int use_spe, int use_rep
#ifdef USE_CELL_SPE
                             , spe_pool_t *pool
#endif
) {
    int D = m->dim, H = m->hidden_dim, HD = m->head_dim;
    int KV = m->n_kv_heads * HD, QKV = D + 2 * KV;
    (void)use_spe;

    if (override_embed) {
        memcpy(s->x, override_embed, (size_t)D * 4);
    } else {
        dequant_row_q4(m->base + m->off_embed, (int)token, D, s->x);
    }

    const float *cos_row = s->rope_cos + pos * (HD / 2);
    const float *sin_row = s->rope_sin + pos * (HD / 2);
    size_t kv_layer_bytes = (size_t)m->n_kv_heads * (size_t)MAX_SEQ * KV_STEP_B;

    rmsnorm(s->xb, s->x, m->attn_norm, D, m->rms_eps);

    for (int l = 0; l < m->n_layers; l++) {
        const uint8_t *lb = m->base + m->off_layers + (uint64_t)l * m->layer_stride;
        uint8_t *k_layer = s->k_cache + (size_t)l * kv_layer_bytes;
        uint8_t *v_layer = s->v_cache + (size_t)l * kv_layer_bytes;

#ifdef USE_CELL_SPE
        if (use_spe) spe_pool_matvec(pool, lb + m->l_off_qkv, s->xb, s->qkv, QKV, D);
        else
#endif
            cpu_matvec_q4(lb + m->l_off_qkv, s->xb, NULL, s->qkv, QKV, D, CELL_ACT_NONE);

        float *q = s->qkv, *k = s->qkv + D, *v = s->qkv + D + KV;
        apply_rope(q, k, m->n_heads, m->n_kv_heads, HD, cos_row, sin_row);

        for (int kvh = 0; kvh < m->n_kv_heads; kvh++) {
            size_t step_off = ((size_t)kvh * MAX_SEQ + (size_t)pos) * KV_STEP_B;
            quantize_kv_step(k_layer + step_off, k + kvh * HD);
            quantize_kv_step(v_layer + step_off, v + kvh * HD);
        }

#ifdef USE_CELL_SPE
        if (use_spe) spe_pool_attn(pool, q, k_layer, v_layer, s->xb2, m->n_heads, m->n_kv_heads, HD, pos, MAX_SEQ);
        else
#endif
            cpu_text_attn(m, q, k_layer, v_layer, s->xb2, pos);

#ifdef USE_CELL_SPE
        if (use_spe) spe_pool_matvec(pool, lb + m->l_off_o, s->xb2, s->xb, D, D);
        else
#endif
            cpu_matvec_q4(lb + m->l_off_o, s->xb2, NULL, s->xb, D, D, CELL_ACT_NONE);

        add_rmsnorm(s->x, s->xb, s->xb, m->ffn_norm + (size_t)l * D, D, m->rms_eps);

#ifdef USE_CELL_SPE
        if (use_spe) {
            spe_pool_gate_up_swiglu(pool, lb + m->l_off_gate_up, s->xb, s->hb2, H, D);
            spe_pool_matvec(pool, lb + m->l_off_down, s->hb2, s->xb2, D, H);
        } else
#endif
        {
            cpu_matvec_q4(lb + m->l_off_gate_up, s->xb, NULL, s->hb, 2 * H, D, CELL_ACT_NONE);
            for (int i = 0; i < H; i++) {
                float g = s->hb[i];
                s->hb2[i] = (g / (1.0f + expf(-g))) * s->hb[H + i];
            }
            cpu_matvec_q4(lb + m->l_off_down, s->hb2, NULL, s->xb2, D, H, CELL_ACT_NONE);
        }

        const float *next_norm = (l + 1 < m->n_layers) ? (m->attn_norm + (size_t)(l + 1) * D) : m->final_norm;
        add_rmsnorm(s->x, s->xb2, s->xb, next_norm, D, m->rms_eps);
    }

    if (!compute_logits) return 0u;

#ifdef USE_CELL_SPE
    if (use_spe) {
        return spe_pool_lm_argmax(pool, m->base + m->off_lm_head, s->xb, s->seen_bits, use_rep, m->vocab_size, D);
    }
#endif
    cpu_matvec_q4(m->base + m->off_lm_head, s->xb, NULL, s->logits, m->vocab_size, D, CELL_ACT_NONE);
    if (use_rep) {
        for (int i = 0; i < m->vocab_size; i++) {
            if ((s->seen_bits[i >> 3] >> (i & 7)) & 1u) {
                s->logits[i] = (s->logits[i] > 0.0f) ? (s->logits[i] / 1.18f) : (s->logits[i] * 1.18f);
            }
        }
    }
    uint32_t best_i = 0;
    float best_v = s->logits[0];
    for (int i = 1; i < m->vocab_size; i++) {
        if (s->logits[i] > best_v) { best_v = s->logits[i]; best_i = (uint32_t)i; }
    }
    return best_i;
}

int main(int argc, char **argv) {
    const char *vis_path  = "weights/smolvlm256-vision.cbin";
    const char *txt_path  = "weights/smolvlm256-text.cbin";
    const char *tok_path  = "weights/smolvlm256.ctok";
    const char *spu_path  = "spu/cell_vlm_spu.elf";
    const char *img_path  = NULL;
    const char *prompt    = "Describe this image in two concise sentences.";
    int max_tokens = 80;
    int ppe_only = 0;
    int show_preview = 0;
    int show_profile = 0;
    int bench_runs = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--vision") == 0 && i + 1 < argc) vis_path = argv[++i];
        else if (strcmp(argv[i], "--text") == 0 && i + 1 < argc) txt_path = argv[++i];
        else if (strcmp(argv[i], "--tok") == 0 && i + 1 < argc) tok_path = argv[++i];
        else if (strcmp(argv[i], "--spu") == 0 && i + 1 < argc) spu_path = argv[++i];
        else if (strcmp(argv[i], "--image") == 0 && i + 1 < argc) img_path = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) bench_runs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ppe-only") == 0) ppe_only = 1;
        else if (strcmp(argv[i], "--preview") == 0) show_preview = 1;
        else if (strcmp(argv[i], "--profile") == 0) show_profile = 1;
    }

    int use_spe = !ppe_only;
#ifndef USE_CELL_SPE
    use_spe = 0;
    (void)spu_path;
#endif

#ifdef USE_CELL_SPE
    spe_pool_t pool;
    memset(&pool, 0, sizeof(pool));
    if (use_spe) {
        spe_pool_init(&pool, spu_path);
        fprintf(stderr, "[cell-vlm] 6x Cell SPE pool active (MMIO=%d, %s)\n", pool.mmio_ok, spu_path);
    }
#endif

    tok_t tok;
    tok_load(&tok, tok_path);

    float *vis_embeds = NULL;
    if (img_path) {
        vis_embeds = (float *)alloc_aligned128(64u * 576u * 4u);
        run_vision_stage(vis_path, img_path, show_preview, use_spe, show_profile, vis_embeds
#ifdef USE_CELL_SPE
                         , &pool
#endif
        );
    }

    /* Stage 2: Load & pin SmolLM2-135M Text Decoder */
    double t_tload0 = now_sec();
    text_model_t tm;
    text_model_load(&tm, txt_path);
    run_state_t state;
    state_init(&state, &tm);
    fprintf(stderr, "[cell-vlm] Text decoder loaded (%.2f MiB, mlock=%.2f MiB) in %.2fs\n",
            (double)tm.map_size / (1024.0 * 1024.0),
            (double)tm.lock_size / (1024.0 * 1024.0),
            now_sec() - t_tload0);

    /* Build exact SmolVLM-256M-Instruct (Idefics3) prompt sequence */
    uint32_t prompt_toks[MAX_SEQ];
    int n_prompt = 0;
    prompt_toks[n_prompt++] = TOK_IM_START;
    if (img_path) {
        n_prompt += tok_encode_text(&tok, "User:", prompt_toks + n_prompt, MAX_SEQ - n_prompt);
        prompt_toks[n_prompt++] = TOK_FAKE_IMG;
        prompt_toks[n_prompt++] = TOK_GLOBAL_IMG;
        for (int i = 0; i < 64; i++) prompt_toks[n_prompt++] = TOK_IMAGE;
        prompt_toks[n_prompt++] = TOK_FAKE_IMG;
        n_prompt += tok_encode_text(&tok, prompt, prompt_toks + n_prompt, MAX_SEQ - n_prompt);
    } else {
        n_prompt += tok_encode_text(&tok, "User: ", prompt_toks + n_prompt, MAX_SEQ - n_prompt);
        n_prompt += tok_encode_text(&tok, prompt, prompt_toks + n_prompt, MAX_SEQ - n_prompt);
    }
    prompt_toks[n_prompt++] = TOK_EOU;
    n_prompt += tok_encode_text(&tok, "\nAssistant:", prompt_toks + n_prompt, MAX_SEQ - n_prompt);

    double peak_tps = 0.0, sum_tps = 0.0, peak_pf_tps = 0.0;
    for (int run = 0; run < bench_runs; run++) {
        /* Prefill */
        double t_pf0 = now_sec();
        uint32_t next_tok = 0;
        int img_idx = 0;
        for (int p = 0; p < n_prompt; p++) {
            const float *ov = NULL;
            if (prompt_toks[p] == TOK_IMAGE && vis_embeds && img_idx < 64) {
                ov = vis_embeds + (size_t)img_idx * 576u;
                img_idx++;
            }
            int is_last = (p == n_prompt - 1);
            next_tok = forward_step(&tm, &state, prompt_toks[p], ov, p, is_last, use_spe, 0
#ifdef USE_CELL_SPE
                                    , &pool
#endif
            );
        }
        double t_pf = now_sec() - t_pf0;
        double pf_tps = (double)n_prompt / t_pf;
        if (pf_tps > peak_pf_tps) peak_pf_tps = pf_tps;

        if (run == 0) {
            printf("\n[PS3-VLM]> ");
            fflush(stdout);
        }

        double t_dec0 = now_sec();
        int gen = 0;
        int pos = n_prompt;
        memset(state.seen_bits, 0, (size_t)((tm.vocab_size + 7) / 8) + 64u);

        while (gen < max_tokens && pos < MAX_SEQ) {
            if (next_tok == TOK_EOU || next_tok == TOK_IM_END || next_tok == TOK_EOS) break;
            if (run == 0 && next_tok < tok.vocab_size) {
                fwrite(tok.pieces[next_tok], 1, tok.lens[next_tok], stdout);
                fflush(stdout);
            }
            state.seen_bits[next_tok >> 3] |= (uint8_t)(1u << (next_tok & 7));
            gen++;
            if (gen >= max_tokens || pos + 1 >= MAX_SEQ) break;

            next_tok = forward_step(&tm, &state, next_tok, NULL, pos, 1, use_spe, 1
#ifdef USE_CELL_SPE
                                    , &pool
#endif
            );
            pos++;
        }
        double t_dec = now_sec() - t_dec0;
        if (run == 0) printf("\n\n");

        double tps = (gen > 1 && t_dec > 0.0) ? ((double)(gen - 1) / t_dec) : 0.0;
        double ms_tok = (tps > 0.0) ? (1000.0 / tps) : 0.0;
        double hot_bytes = (double)(tm.off_embed > tm.off_lm_head ? tm.off_embed : tm.map_size);
        double gbs = (hot_bytes / (1024.0 * 1024.0 * 1024.0)) * tps;
        if (tps > peak_tps) peak_tps = tps;
        sum_tps += tps;
        fprintf(stderr, "[cell-vlm] Run %d/%d: prefill %d tok in %.2fs (%.1f tok/s) | decode %d tok in %.2fs -> %.2f tok/s (%.2f ms/tok, %.2f GB/s XDR)\n",
                run + 1, bench_runs, n_prompt, t_pf, pf_tps, gen, t_dec, tps, ms_tok, gbs);
    }
    if (bench_runs > 1) {
        fprintf(stderr, "[cell-vlm] SUMMARY (%d runs): peak_decode=%.2f tok/s  mean_decode=%.2f tok/s  peak_prefill=%.1f tok/s\n",
                bench_runs, peak_tps, sum_tps / (double)bench_runs, peak_pf_tps);
    }

#ifdef USE_CELL_SPE
    if (use_spe) {
        fprintf(stderr, "[cell-vlm] Last 6-SPE LM ticks (79.8 MHz):");
        for (int i = 0; i < CELL_VLM_NUM_SPES; i++)
            fprintf(stderr, " SPE%d=%u", i, pool.stats[i].last_ticks);
        fprintf(stderr, "\n");
        spe_pool_shutdown(&pool);
    }
#endif

    free(vis_embeds);
    (void)munlock(tm.base, tm.lock_size);
    munmap(tm.base, tm.map_size);
    return 0;
}
