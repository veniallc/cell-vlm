#ifndef CELL_VLM_IPC_H
#define CELL_VLM_IPC_H

#include <stdint.h>

#define CELL_VLM_NUM_SPES 6
#define CELL_LLM_MAGIC    0x434C4C4Du /* "CLLM" */
#define CELL_VIS_MAGIC    0x43564953u /* "CVIS" */

#define CELL_CMD_SHUTDOWN       0u
#define CELL_CMD_MATVEC         1u
#define CELL_CMD_SWIGLU         2u
#define CELL_CMD_ATTN           3u
#define CELL_CMD_LM_ARGMAX      4u
#define CELL_CMD_GATE_UP_SWIGLU 5u
#define CELL_CMD_GEMM_Q4        6u /* Batched Q4xQ11 GEMM: Y[B,M] = act(X[B,K] @ W_q4^T + bias) */
#define CELL_CMD_VIS_ATTN       7u /* Bidirectional Multi-Head Q8 Attention (12 heads, N=1024, HD=64) */

/* Activation flags for CELL_CMD_GEMM_Q4 (stored in p1) */
#define CELL_ACT_NONE           0u
#define CELL_ACT_GELU_TANH      1u

/*
 * 128-byte aligned job descriptor read by all 6 SPEs on each MMIO mailbox doorbell.
 */
typedef struct {
    uint64_t ea_w;      /* MATVEC/GEMM: W_q4 | ATTN: Q | VIS_ATTN: Q_h[12,N,64] */
    uint64_t ea_x;      /* MATVEC/GEMM: X    | ATTN: K_layer | VIS_ATTN: K_q8[12,N,64] */
    uint64_t ea_xsum8;  /* GEMM: bias (or 0) | ATTN: V_layer | VIS_ATTN: V_q8[12,N,64] */
    uint64_t ea_y;      /* MATVEC/GEMM: Y    | ATTN: O       | VIS_ATTN: O_h[12,N,64] */
    uint64_t ea_stats;  /* base EA of cell_spe_stat_t[6] (128B aligned) */
    uint64_t ea_aux0;   /* VIS_ATTN: K_sc[12,N] | GEMM: optional residual / unused */
    uint64_t ea_aux1;   /* VIS_ATTN: V_sc[12,N] */
    uint32_t cmd;       /* CELL_CMD_* */
    uint32_t seq;       /* monotonic job sequence number */
    uint32_t M;         /* MATVEC/GEMM: M | ATTN/VIS_ATTN: n_heads */
    uint32_t K;         /* MATVEC/GEMM: K | ATTN: pos | VIS_ATTN: seq_len (1024) */
    uint32_t spe_count; /* active SPE count (6) */
    uint32_t p0;        /* GEMM: B (batch rows) | ATTN: n_kv_heads | VIS_ATTN: head_dim (64) */
    uint32_t p1;        /* GEMM: act_flag       | ATTN: max_seq */
    uint32_t p2;        /* GEMM: out_stride (M) | ATTN: head_dim (64) */
    uint32_t pad[10];
} __attribute__((aligned(128))) cell_job_t;

typedef struct {
    uint32_t spe_id;
    uint32_t last_ticks;
    uint64_t total_ticks;
    uint64_t total_bytes;
    uint64_t total_flops;
    uint32_t jobs_done;
    uint32_t best_idx;
    float    best_val;
    uint32_t pad[21];
} __attribute__((aligned(128))) cell_spe_stat_t;

typedef struct {
    uint64_t ea_job;
    uint64_t ea_stats;
    uint32_t spe_id;
    uint32_t spe_count;
    uint32_t pad[26];
} __attribute__((aligned(128))) cell_spe_init_t;

#endif /* CELL_VLM_IPC_H */
