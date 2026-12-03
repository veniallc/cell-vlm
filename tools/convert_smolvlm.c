/*
 * convert_smolvlm.c - Convert HuggingFace SmolVLM-256M-Instruct (Idefics3) safetensors
 * directly into two big-endian 128B-DMA-aligned Cell BE binaries:
 *   1) smolvlm256-vision.cbin ("CVIS" v1, ~60 MiB): SigLIP-base-patch16-512 + Pixel-Shuffle Connector
 *   2) smolvlm256-text.cbin   ("CLLM" v2, ~97 MiB): SmolLM2-135M text decoder (untied lm_head + embed)
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

static uint32_t bswap32(uint32_t x) { return __builtin_bswap32(x); }

static uint32_t f32_to_be(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return bswap32(u);
}

static inline float bf16_to_f32(uint16_t bf) {
    uint32_t u = (uint32_t)bf << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

typedef struct {
    char name[160];
    uint64_t start;
    uint64_t end;
    int is_f32;
} tensor_t;

static tensor_t g_tensors[1024];
static int g_ntensors = 0;

static void parse_header(const char *json, size_t len) {
    const char *p = json;
    const char *end = json + len;
    while (p < end) {
        const char *q = strchr(p, '"');
        if (!q || q >= end) break;
        const char *q2 = strchr(q + 1, '"');
        if (!q2 || q2 >= end) break;
        size_t klen = (size_t)(q2 - q - 1);
        const char *colon = q2 + 1;
        while (colon < end && (*colon == ' ' || *colon == '\n' || *colon == '\t' || *colon == '\r')) colon++;
        if (colon < end && *colon == ':') {
            const char *val = colon + 1;
            while (val < end && (*val == ' ' || *val == '\n' || *val == '\t' || *val == '\r')) val++;
            if (val < end && *val == '{' && klen > 0 && klen < 159 && strncmp(q + 1, "__metadata__", klen) != 0) {
                const char *doff = strstr(val, "\"data_offsets\"");
                const char *rbrace = strchr(val, '}');
                if (doff && rbrace && doff < rbrace) {
                    const char *lbr = strchr(doff, '[');
                    if (lbr && lbr < rbrace) {
                        uint64_t s = 0, e = 0;
                        if (sscanf(lbr + 1, "%llu , %llu", (unsigned long long *)&s, (unsigned long long *)&e) == 2) {
                            tensor_t *t = &g_tensors[g_ntensors++];
                            memcpy(t->name, q + 1, klen);
                            t->name[klen] = '\0';
                            t->start = s;
                            t->end = e;
                            const char *dt = strstr(val, "\"F32\"");
                            t->is_f32 = (dt && dt < rbrace) ? 1 : 0;
                            p = rbrace + 1;
                            continue;
                        }
                    }
                }
            }
        }
        p = q2 + 1;
    }
}

static const tensor_t *find_tensor(const char *name) {
    for (int i = 0; i < g_ntensors; i++) {
        if (strcmp(g_tensors[i].name, name) == 0) return &g_tensors[i];
    }
    fprintf(stderr, "FATAL: tensor not found: %s\n", name);
    exit(1);
}

static void load_f32(const uint8_t *base, const tensor_t *t, float *dst, size_t count) {
    size_t expect = t->is_f32 ? count * 4 : count * 2;
    if ((t->end - t->start) != expect) {
        fprintf(stderr, "FATAL: size mismatch for %s: got %llu, expected %zu\n",
                t->name, (unsigned long long)(t->end - t->start), expect);
        exit(1);
    }
    if (t->is_f32) {
        memcpy(dst, base + t->start, count * 4);
    } else {
        const uint16_t *src = (const uint16_t *)(base + t->start);
        for (size_t i = 0; i < count; i++) dst[i] = bf16_to_f32(src[i]);
    }
}

static void write_pad128(FILE *fp) {
    long pos = ftell(fp);
    long rem = pos & 127L;
    if (rem) {
        uint8_t z[128] = {0};
        fwrite(z, 1, (size_t)(128L - rem), fp);
    }
}

static void write_f32_vec_be(FILE *fp, const float *v, size_t n) {
    uint32_t *be = (uint32_t *)malloc(n * 4);
    if (!be) { perror("malloc"); exit(1); }
    for (size_t i = 0; i < n; i++) be[i] = f32_to_be(v[i]);
    fwrite(be, 4, n, fp);
    free(be);
}

/* Quantize M x K matrix (row-major fp32) into big-endian CELL-Q4_32 */
static void write_q4_matrix(FILE *fp, const float *w, int M, int K, double *max_rel_err) {
    if ((M & 3) != 0 || (K & 31) != 0) {
        fprintf(stderr, "FATAL: bad dims M=%d K=%d\n", M, K);
        exit(1);
    }
    int n_groups = K / 32;
    uint32_t *buf = (uint32_t *)malloc((size_t)n_groups * 20 * sizeof(uint32_t));
    if (!buf) { perror("malloc"); exit(1); }

    double sq_err = 0.0, sq_ref = 0.0;

    for (int r0 = 0; r0 < M; r0 += 4) {
        uint32_t *out = buf;
        for (int g = 0; g < n_groups; g++) {
            float sc[4];
            uint32_t pk[4][4];
            memset(pk, 0, sizeof(pk));
            for (int r = 0; r < 4; r++) {
                const float *row = w + (size_t)(r0 + r) * (size_t)K + (size_t)g * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) {
                    float a = fabsf(row[i]);
                    if (a > amax) amax = a;
                }
                float s = amax / 7.0f;
                float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
                sc[r] = s;
                for (int v = 0; v < 8; v++) {
                    for (int lane = 0; lane < 4; lane++) {
                        float val = row[v * 4 + lane];
                        int q = (int)lrintf(val * inv);
                        if (q < -8) q = -8;
                        if (q > 7) q = 7;
                        uint32_t u = (uint32_t)(q + 8);
                        pk[r][lane] |= (u << (v * 4));
                        float recon = (float)q * s;
                        double d = (double)recon - (double)val;
                        sq_err += d * d;
                        sq_ref += (double)val * (double)val;
                    }
                }
            }
            for (int r = 0; r < 4; r++) *out++ = f32_to_be(sc[r]);
            for (int r = 0; r < 4; r++)
                for (int lane = 0; lane < 4; lane++)
                    *out++ = bswap32(pk[r][lane]);
        }
        fwrite(buf, sizeof(uint32_t), (size_t)n_groups * 20, fp);
    }
    free(buf);
    double rel = (sq_ref > 0.0) ? sqrt(sq_err / sq_ref) : 0.0;
    if (rel > *max_rel_err) *max_rel_err = rel;
}

static void write_u64_be_pair(uint32_t *hdr, int idx, uint64_t val) {
    hdr[idx]     = bswap32((uint32_t)(val >> 32));
    hdr[idx + 1] = bswap32((uint32_t)(val & 0xFFFFFFFFu));
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <model.safetensors> <out_vision.cbin> <out_text.cbin>\n", argv[0]);
        return 1;
    }
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    struct stat st;
    fstat(fd, &st);
    const uint8_t *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); return 1; }

    uint64_t hdr_len = 0;
    memcpy(&hdr_len, map, 8);
    parse_header((const char *)(map + 8), (size_t)hdr_len);
    const uint8_t *data = map + 8 + hdr_len;
    printf("parsed %d tensors (header %llu bytes)\n", g_ntensors, (unsigned long long)hdr_len);

    /* Scratch buffer big enough for largest tensor (49280 * 576 = 28.39M floats) */
    float *tmp = (float *)malloc((size_t)49280 * 576 * sizeof(float));
    if (!tmp) { perror("malloc"); return 1; }
    char tname[160];

    /* ==================== 1. VISION + CONNECTOR (.cbin) ==================== */
    {
        const int IMG = 512, PS = 16, NP = 1024, VD = 768, VMLP = 3072, VL = 12, VH = 12, VHD = 64;
        const int SF = 4, TD = 576, CONN_K = VD * SF * SF; /* 12288 */
        double max_err = 0.0;

        FILE *fp = fopen(argv[2], "wb");
        if (!fp) { perror("fopen vision"); return 1; }
        uint32_t hdr[64];
        memset(hdr, 0, sizeof(hdr));
        fwrite(hdr, 4, 64, fp);

        /* Section 1: Patch emb Q4 (128B aligned) + biases + pos_emb + post_layernorm (fp32 BE) */
        write_pad128(fp);
        uint64_t off_embed = (uint64_t)ftell(fp);
        load_f32(data, find_tensor("model.vision_model.embeddings.patch_embedding.weight"), tmp, (size_t)VD * 3 * PS * PS);
        write_q4_matrix(fp, tmp, VD, 3 * PS * PS, &max_err);
        write_pad128(fp);
        load_f32(data, find_tensor("model.vision_model.embeddings.patch_embedding.bias"), tmp, VD);
        write_f32_vec_be(fp, tmp, VD);
        load_f32(data, find_tensor("model.vision_model.embeddings.position_embedding.weight"), tmp, (size_t)NP * VD);
        write_f32_vec_be(fp, tmp, (size_t)NP * VD);
        load_f32(data, find_tensor("model.vision_model.post_layernorm.weight"), tmp, VD);
        write_f32_vec_be(fp, tmp, VD);
        load_f32(data, find_tensor("model.vision_model.post_layernorm.bias"), tmp, VD);
        write_f32_vec_be(fp, tmp, VD);

        /* Section 2: 12 SigLIP encoder layers */
        write_pad128(fp);
        uint64_t off_layers = (uint64_t)ftell(fp);
        uint64_t layer_stride = 0;

        for (int l = 0; l < VL; l++) {
            uint64_t lstart = (uint64_t)ftell(fp);

            /* Norms + biases (fp32 BE): ln1_w, ln1_b, ln2_w, ln2_b, b_q, b_k, b_v, b_o, b_fc1, b_fc2 */
            snprintf(tname, sizeof(tname), "model.vision_model.encoder.layers.%d.layer_norm1.weight", l);
            load_f32(data, find_tensor(tname), tmp, VD); write_f32_vec_be(fp, tmp, VD);
            snprintf(tname, sizeof(tname), "model.vision_model.encoder.layers.%d.layer_norm1.bias", l);
            load_f32(data, find_tensor(tname), tmp, VD); write_f32_vec_be(fp, tmp, VD);
            snprintf(tname, sizeof(tname), "model.vision_model.encoder.layers.%d.layer_norm2.weight", l);
            load_f32(data, find_tensor(tname), tmp, VD); write_f32_vec_be(fp, tmp, VD);
            snprintf(tname, sizeof(tname), "model.vision_model.encoder.layers.%d.layer_norm2.bias", l);
            load_f32(data, find_tensor(tname), tmp, VD); write_f32_vec_be(fp, tmp, VD);

            snprintf(tname, sizeof(tname), "model.vision_model.encoder.layers.%d.self_attn.q_proj.bias", l);
            load_f32(data, find_tensor(tname), tmp, VD); write_f32_vec_be(fp, tmp, VD);
            snprintf(tname, sizeof(tname), "model.vision_model.encoder.layers.%d.self_attn.k_proj.bias", l);
            load_f32(data, find_tensor(tname), tmp, VD); write_f32_vec_be(fp, tmp, VD);
            snprintf(tname, sizeof(tname), "model.vision_model.encoder.layers.%d.self_attn.v_proj.bias", l);
            load_f32(data, find_tensor(tname), tmp, VD); write_f32_vec_be(fp, tmp, VD);
            snprintf(tname, sizeof(tname), "model.vision_model.encoder.layers.%d.self_attn.out_proj.bias", l);
            load_f32(data, find_tensor(tname), tmp, VD); write_f32_vec_be(fp, tmp, VD);
            snprintf(tname, sizeof(tname), "model.vision_model.encoder.layers.%d.mlp.fc1.bias", l);
            load_f32(data, find_tensor(tname), tmp, VMLP); write_f32_vec_be(fp, tmp, VMLP);
            snprintf(tname, sizeof(tname), "model.vision_model.encoder.layers.%d.mlp.fc2.bias", l);
            load_f32(data, find_tensor(tname), tmp, VD); write_f32_vec_be(fp, tmp, VD);
            write_pad128(fp);

            /* Fused QKV [2304 x 768] Q4 */
            snprintf(tname, sizeof(tname), "model.vision_model.encoder.layers.%d.self_attn.q_proj.weight", l);
            load_f32(data, find_tensor(tname), tmp, (size_t)VD * VD);
            snprintf(tname, sizeof(tname), "model.vision_model.encoder.layers.%d.self_attn.k_proj.weight", l);
            load_f32(data, find_tensor(tname), tmp + (size_t)VD * VD, (size_t)VD * VD);
            snprintf(tname, sizeof(tname), "model.vision_model.encoder.layers.%d.self_attn.v_proj.weight", l);
            load_f32(data, find_tensor(tname), tmp + (size_t)2 * VD * VD, (size_t)VD * VD);
            write_q4_matrix(fp, tmp, 3 * VD, VD, &max_err);
            write_pad128(fp);

            /* out_proj [768 x 768] Q4 */
            snprintf(tname, sizeof(tname), "model.vision_model.encoder.layers.%d.self_attn.out_proj.weight", l);
            load_f32(data, find_tensor(tname), tmp, (size_t)VD * VD);
            write_q4_matrix(fp, tmp, VD, VD, &max_err);
            write_pad128(fp);

            /* fc1 [3072 x 768] Q4 */
            snprintf(tname, sizeof(tname), "model.vision_model.encoder.layers.%d.mlp.fc1.weight", l);
            load_f32(data, find_tensor(tname), tmp, (size_t)VMLP * VD);
            write_q4_matrix(fp, tmp, VMLP, VD, &max_err);
            write_pad128(fp);

            /* fc2 [768 x 3072] Q4 */
            snprintf(tname, sizeof(tname), "model.vision_model.encoder.layers.%d.mlp.fc2.weight", l);
            load_f32(data, find_tensor(tname), tmp, (size_t)VD * VMLP);
            write_q4_matrix(fp, tmp, VD, VMLP, &max_err);
            write_pad128(fp);

            uint64_t lsize = (uint64_t)ftell(fp) - lstart;
            if (l == 0) layer_stride = lsize;
            else if (lsize != layer_stride) {
                fprintf(stderr, "FATAL: vision layer stride mismatch\n");
                return 1;
            }
        }

        /* Section 3: Connector [576 x 12288] Q4 */
        write_pad128(fp);
        uint64_t off_conn = (uint64_t)ftell(fp);
        load_f32(data, find_tensor("model.connector.modality_projection.proj.weight"), tmp, (size_t)TD * CONN_K);
        write_q4_matrix(fp, tmp, TD, CONN_K, &max_err);
        write_pad128(fp);

        uint64_t total_size = (uint64_t)ftell(fp);

        hdr[0]  = bswap32(0x43564953u); /* "CVIS" */
        hdr[1]  = bswap32(2u);          /* v2: Q4 patch_embedding on 6x SPE */
        hdr[2]  = bswap32((uint32_t)IMG);
        hdr[3]  = bswap32((uint32_t)PS);
        hdr[4]  = bswap32((uint32_t)NP);
        hdr[5]  = bswap32((uint32_t)VD);
        hdr[6]  = bswap32((uint32_t)VMLP);
        hdr[7]  = bswap32((uint32_t)VL);
        hdr[8]  = bswap32((uint32_t)VH);
        hdr[9]  = bswap32((uint32_t)VHD);
        hdr[10] = bswap32((uint32_t)SF);
        hdr[11] = bswap32((uint32_t)TD);
        hdr[12] = f32_to_be(1e-6f);
        write_u64_be_pair(hdr, 14, off_embed);
        write_u64_be_pair(hdr, 16, off_layers);
        write_u64_be_pair(hdr, 18, layer_stride);
        write_u64_be_pair(hdr, 20, off_conn);
        write_u64_be_pair(hdr, 22, total_size);

        fseek(fp, 0, SEEK_SET);
        fwrite(hdr, 4, 64, fp);
        fclose(fp);
        printf("VISION: wrote %s (%.2f MiB, layer_stride=%llu B, max_q4_rel_err=%.4f)\n",
               argv[2], (double)total_size / (1024.0 * 1024.0),
               (unsigned long long)layer_stride, max_err);
    }

    /* ==================== 2. TEXT DECODER (.cbin v2) ==================== */
    {
        const int D = 576, M_FFN = 1536, L = 30, NH = 9, NKV = 3, HD = 64, V = 49280;
        const int KV = NKV * HD;
        const int QKV = D + 2 * KV;
        double max_err = 0.0;

        FILE *fp = fopen(argv[3], "wb");
        if (!fp) { perror("fopen text"); return 1; }
        uint32_t hdr[64];
        memset(hdr, 0, sizeof(hdr));
        fwrite(hdr, 4, 64, fp);

        /* Put hot SPE sections FIRST (norms + 30 layers + lm_head = ~80.3 MiB contiguous for single mlock!) */
        write_pad128(fp);
        uint64_t off_norms = (uint64_t)ftell(fp);
        for (int l = 0; l < L; l++) {
            snprintf(tname, sizeof(tname), "model.text_model.layers.%d.input_layernorm.weight", l);
            load_f32(data, find_tensor(tname), tmp, D); write_f32_vec_be(fp, tmp, D);
            snprintf(tname, sizeof(tname), "model.text_model.layers.%d.post_attention_layernorm.weight", l);
            load_f32(data, find_tensor(tname), tmp, D); write_f32_vec_be(fp, tmp, D);
        }
        load_f32(data, find_tensor("model.text_model.norm.weight"), tmp, D);
        write_f32_vec_be(fp, tmp, D);

        write_pad128(fp);
        uint64_t off_layers = (uint64_t)ftell(fp);
        uint64_t layer_stride = 0;

        for (int l = 0; l < L; l++) {
            uint64_t lstart = (uint64_t)ftell(fp);

            snprintf(tname, sizeof(tname), "model.text_model.layers.%d.self_attn.q_proj.weight", l);
            load_f32(data, find_tensor(tname), tmp, (size_t)D * D);
            snprintf(tname, sizeof(tname), "model.text_model.layers.%d.self_attn.k_proj.weight", l);
            load_f32(data, find_tensor(tname), tmp + (size_t)D * D, (size_t)KV * D);
            snprintf(tname, sizeof(tname), "model.text_model.layers.%d.self_attn.v_proj.weight", l);
            load_f32(data, find_tensor(tname), tmp + (size_t)(D + KV) * D, (size_t)KV * D);
            write_q4_matrix(fp, tmp, QKV, D, &max_err);
            write_pad128(fp);

            snprintf(tname, sizeof(tname), "model.text_model.layers.%d.self_attn.o_proj.weight", l);
            load_f32(data, find_tensor(tname), tmp, (size_t)D * D);
            write_q4_matrix(fp, tmp, D, D, &max_err);
            write_pad128(fp);

            snprintf(tname, sizeof(tname), "model.text_model.layers.%d.mlp.gate_proj.weight", l);
            load_f32(data, find_tensor(tname), tmp, (size_t)M_FFN * D);
            snprintf(tname, sizeof(tname), "model.text_model.layers.%d.mlp.up_proj.weight", l);
            load_f32(data, find_tensor(tname), tmp + (size_t)M_FFN * D, (size_t)M_FFN * D);
            write_q4_matrix(fp, tmp, 2 * M_FFN, D, &max_err);
            write_pad128(fp);

            snprintf(tname, sizeof(tname), "model.text_model.layers.%d.mlp.down_proj.weight", l);
            load_f32(data, find_tensor(tname), tmp, (size_t)D * M_FFN);
            write_q4_matrix(fp, tmp, D, M_FFN, &max_err);
            write_pad128(fp);

            uint64_t lsize = (uint64_t)ftell(fp) - lstart;
            if (l == 0) layer_stride = lsize;
            else if (lsize != layer_stride) {
                fprintf(stderr, "FATAL: text layer stride mismatch\n");
                return 1;
            }
        }

        /* lm_head [49280 x 576] Q4 (hot on SPE every token!) */
        write_pad128(fp);
        uint64_t off_lm_head = (uint64_t)ftell(fp);
        load_f32(data, find_tensor("lm_head.weight"), tmp, (size_t)V * D);
        write_q4_matrix(fp, tmp, V, D, &max_err);
        write_pad128(fp);

        /* embed_tokens [49280 x 576] Q4 (cold PPE single-row lookup — placed last!) */
        uint64_t off_embed = (uint64_t)ftell(fp);
        load_f32(data, find_tensor("model.text_model.embed_tokens.weight"), tmp, (size_t)V * D);
        write_q4_matrix(fp, tmp, V, D, &max_err);
        write_pad128(fp);

        uint64_t total_size = (uint64_t)ftell(fp);

        hdr[0]  = bswap32(0x434C4C4Du); /* "CLLM" */
        hdr[1]  = bswap32(2u);          /* version 2: separate lm_head + embed_tokens */
        hdr[2]  = bswap32((uint32_t)D);
        hdr[3]  = bswap32((uint32_t)M_FFN);
        hdr[4]  = bswap32((uint32_t)L);
        hdr[5]  = bswap32((uint32_t)NH);
        hdr[6]  = bswap32((uint32_t)NKV);
        hdr[7]  = bswap32((uint32_t)HD);
        hdr[8]  = bswap32((uint32_t)V);
        hdr[9]  = bswap32(32u);
        hdr[10] = f32_to_be(1e-5f);
        hdr[11] = f32_to_be(100000.0f);
        write_u64_be_pair(hdr, 12, off_embed);
        write_u64_be_pair(hdr, 14, off_norms);
        write_u64_be_pair(hdr, 16, off_layers);
        write_u64_be_pair(hdr, 18, layer_stride);
        write_u64_be_pair(hdr, 20, total_size);
        write_u64_be_pair(hdr, 22, off_lm_head);

        fseek(fp, 0, SEEK_SET);
        fwrite(hdr, 4, 64, fp);
        fclose(fp);
        printf("TEXT:   wrote %s (%.2f MiB, hot_mlock=%.2f MiB, layer_stride=%llu B, max_q4_rel_err=%.4f)\n",
               argv[3], (double)total_size / (1024.0 * 1024.0),
               (double)off_embed / (1024.0 * 1024.0),
               (unsigned long long)layer_stride, max_err);
    }

    free(tmp);
    munmap((void *)map, (size_t)st.st_size);
    close(fd);
    return 0;
}
