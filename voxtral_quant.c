/*
 * voxtral_quant.c - Q4 weight quantization, dequantization, and TL GEMV kernels
 *
 * Key components:
 *  - vox_q4_quantize_bf16: convert BF16 weights to Q4 blocks (quantize tool)
 *  - vox_q4_dequantize: Q4 blocks → float32 (prefill path)
 *  - q4_matvec_tl: TL GEMV kernel (seq_len==1 hot path)
 *  - vox_linear_nobias_q4 / vox_linear_q4: public API
 *  - vox_q4_open / vox_q4_find / vox_q4_close: .q4 file I/O
 */

#include "voxtral_quant.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#ifdef USE_BLAS
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif

/* ========================================================================
 * BF16 helper
 * ======================================================================== */

static float bf16_to_f32(uint16_t v) {
    uint32_t bits = (uint32_t)v << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* ========================================================================
 * Quantization: BF16 → Q4
 * ======================================================================== */

void vox_q4_quantize_bf16(vox_q4_block_t *out, const uint16_t *in, size_t n_elems) {
    size_t n_blocks = VOX_Q4_NBLOCKS(n_elems);

    for (size_t b = 0; b < n_blocks; b++) {
        size_t base  = b * VOX_Q4_BLOCK_SIZE;
        size_t count = (base + VOX_Q4_BLOCK_SIZE <= n_elems)
                     ? (size_t)VOX_Q4_BLOCK_SIZE : (n_elems - base);

        /* Find absmax for this block's scale */
        float absmax = 0.0f;
        for (size_t i = 0; i < count; i++) {
            float v = bf16_to_f32(in[base + i]);
            float av = (v < 0.0f) ? -v : v;
            if (av > absmax) absmax = av;
        }

        float scale     = (absmax > 0.0f) ? (absmax / 7.0f) : 1.0f;
        float inv_scale = (absmax > 0.0f) ? (7.0f / absmax) : 0.0f;
        out[b].scale    = scale;

        /* Quantize 32 values into 16 nibble-pair bytes */
        for (int i = 0; i < 16; i++) {
            size_t i0 = base + (size_t)(i * 2);
            size_t i1 = i0 + 1;
            float v0 = (i0 < n_elems) ? bf16_to_f32(in[i0]) : 0.0f;
            float v1 = (i1 < n_elems) ? bf16_to_f32(in[i1]) : 0.0f;

            /* Nearest-integer quantize, clamp to [0,15] */
            int q0 = (int)roundf(v0 * inv_scale) + 8;
            int q1 = (int)roundf(v1 * inv_scale) + 8;
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            out[b].qs[i] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

/* ========================================================================
 * Dequantization: Q4 → float32  (prefill / BLAS path)
 * ======================================================================== */

void vox_q4_dequantize(float *out, const vox_q4_block_t *blocks, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; b++) {
        float scale        = blocks[b].scale;
        const uint8_t *qs  = blocks[b].qs;
        float *dst         = out + b * VOX_Q4_BLOCK_SIZE;

        for (int i = 0; i < 16; i++) {
            dst[i * 2]     = (float)((int)(qs[i] & 0x0Fu) - 8) * scale;
            dst[i * 2 + 1] = (float)((int)(qs[i] >>    4) - 8) * scale;
        }
    }
}

/* ========================================================================
 * Scratch buffer for dequantized weights (multi-token path)
 * ======================================================================== */

static float *q4_scratch     = NULL;
static size_t q4_scratch_cap = 0;

static float *q4_get_scratch(size_t n) {
    if (n > q4_scratch_cap) {
        free(q4_scratch);
        q4_scratch = (float *)malloc(n * sizeof(float));
        q4_scratch_cap = q4_scratch ? n : 0;
    }
    return q4_scratch;
}

/* ========================================================================
 * TL GEMV kernel: Q4 weights × float32 activations (seq_len == 1)
 *
 * "TL" = Table Lookup.  For each block of 32 weights:
 *   1. Load 16 packed bytes (32 nibbles, 2 per byte).
 *   2. ARM NEON: extract lo/hi nibbles with bit ops, then use vqtbl1q_s8
 *      (vectorized table lookup) to map each nibble 0..15 → int8 weight
 *      value -8..+7 in a single instruction.
 *   3. Widen int8→int16→int32→float32, FMLA with activation slice.
 *   4. Horizontal sum, scale by block.scale, accumulate to output.
 * ======================================================================== */

static void q4_matvec_tl(float *y, const float *x,
                          const vox_q4_block_t *W, int in_dim, int out_dim) {
    int n_blocks = in_dim / VOX_Q4_BLOCK_SIZE;

#ifdef __ARM_NEON
    /*
     * TL lookup table: nibble index 0..15 → signed int8 weight value -8..+7.
     * vqtbl1q_s8 does this for all 16 elements of a NEON register at once.
     */
    static const int8_t nibble_to_weight[16] = {
        -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7
    };
    int8x16_t lut = vld1q_s8(nibble_to_weight);

    for (int o = 0; o < out_dim; o++) {
        const vox_q4_block_t *w_row = W + (size_t)o * n_blocks;
        float sum = 0.0f;

        for (int b = 0; b < n_blocks; b++) {
            float scale          = w_row[b].scale;
            const uint8_t *qs   = w_row[b].qs;
            const float   *xb   = x + b * VOX_Q4_BLOCK_SIZE;

            /* Load 16 packed bytes = 32 nibbles */
            uint8x16_t packed = vld1q_u8(qs);

            /* Extract lo nibbles (x[0..15]) and hi nibbles (x[16..31]) */
            uint8x16_t lo_idx = vandq_u8(packed, vdupq_n_u8(0x0Fu));
            uint8x16_t hi_idx = vshrq_n_u8(packed, 4);

            /* TL: map nibble index → signed int8 weight (the key NEON lookup) */
            int8x16_t lo_w = vqtbl1q_s8(lut, lo_idx);
            int8x16_t hi_w = vqtbl1q_s8(lut, hi_idx);

            float32x4_t block_acc = vdupq_n_f32(0.0f);

            /* lo_w[0..15] × x[0..15]: widen int8→int16→int32→float, FMLA */
            int16x8_t lo16_lo = vmovl_s8(vget_low_s8(lo_w));
            int16x8_t lo16_hi = vmovl_s8(vget_high_s8(lo_w));
            float32x4_t w0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16_lo)));
            float32x4_t w1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16_lo)));
            float32x4_t w2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16_hi)));
            float32x4_t w3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16_hi)));
            block_acc = vfmaq_f32(block_acc, w0, vld1q_f32(xb));
            block_acc = vfmaq_f32(block_acc, w1, vld1q_f32(xb + 4));
            block_acc = vfmaq_f32(block_acc, w2, vld1q_f32(xb + 8));
            block_acc = vfmaq_f32(block_acc, w3, vld1q_f32(xb + 12));

            /* hi_w[0..15] × x[16..31] */
            int16x8_t hi16_lo = vmovl_s8(vget_low_s8(hi_w));
            int16x8_t hi16_hi = vmovl_s8(vget_high_s8(hi_w));
            float32x4_t w4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16_lo)));
            float32x4_t w5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16_lo)));
            float32x4_t w6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16_hi)));
            float32x4_t w7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16_hi)));
            block_acc = vfmaq_f32(block_acc, w4, vld1q_f32(xb + 16));
            block_acc = vfmaq_f32(block_acc, w5, vld1q_f32(xb + 20));
            block_acc = vfmaq_f32(block_acc, w6, vld1q_f32(xb + 24));
            block_acc = vfmaq_f32(block_acc, w7, vld1q_f32(xb + 28));

            sum += vaddvq_f32(block_acc) * scale;
        }

        y[o] = sum;
    }

#else /* Scalar fallback */

    for (int o = 0; o < out_dim; o++) {
        const vox_q4_block_t *w_row = W + (size_t)o * n_blocks;
        float sum = 0.0f;

        for (int b = 0; b < n_blocks; b++) {
            float scale         = w_row[b].scale;
            const uint8_t *qs  = w_row[b].qs;
            const float   *xb  = x + b * VOX_Q4_BLOCK_SIZE;
            float bsum = 0.0f;
            for (int i = 0; i < 16; i++) {
                bsum += (float)((int)(qs[i] & 0x0Fu) - 8) * xb[i * 2];
                bsum += (float)((int)(qs[i] >>    4) - 8) * xb[i * 2 + 1];
            }
            sum += bsum * scale;
        }

        y[o] = sum;
    }

#endif
}

/* ========================================================================
 * Public linear API
 * ======================================================================== */

void vox_linear_nobias_q4(float *y, const float *x, const vox_q4_block_t *W,
                           int seq_len, int in_dim, int out_dim) {
    if (seq_len == 1) {
        q4_matvec_tl(y, x, W, in_dim, out_dim);
        return;
    }

    /* Multi-token path: dequantize full weight matrix, then BLAS. */
    size_t n_elems  = (size_t)out_dim * in_dim;
    size_t n_blocks = VOX_Q4_NBLOCKS(n_elems);
    float *W_f32 = q4_get_scratch(n_elems);
    if (!W_f32) return;
    vox_q4_dequantize(W_f32, W, n_blocks);

#ifdef USE_BLAS
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                seq_len, out_dim, in_dim,
                1.0f, x, in_dim, W_f32, in_dim,
                0.0f, y, out_dim);
#else
    for (int s = 0; s < seq_len; s++) {
        const float *xr = x + s * in_dim;
        float *yr       = y + s * out_dim;
        for (int o = 0; o < out_dim; o++) {
            const float *wr = W_f32 + o * in_dim;
            float sum = 0.0f;
            for (int k = 0; k < in_dim; k++) sum += xr[k] * wr[k];
            yr[o] = sum;
        }
    }
#endif
}

void vox_linear_q4(float *y, const float *x, const vox_q4_block_t *W,
                   const float *bias, int seq_len, int in_dim, int out_dim) {
    vox_linear_nobias_q4(y, x, W, seq_len, in_dim, out_dim);
    if (!bias) return;
    for (int s = 0; s < seq_len; s++)
        for (int o = 0; o < out_dim; o++)
            y[s * out_dim + o] += bias[o];
}

/* ========================================================================
 * File I/O
 * ======================================================================== */

vox_q4_file_t *vox_q4_open(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return NULL; }

    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return NULL; }
    size_t sz = (size_t)st.st_size;

    void *p = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) { perror("mmap"); close(fd); return NULL; }

    const uint8_t *ptr = (const uint8_t *)p;
    size_t off = 0;

    /* Magic */
    if (sz < 12 || memcmp(ptr, VOX_Q4_FILE_MAGIC, 4) != 0) {
        fprintf(stderr, "vox_q4_open: bad magic in %s\n", path);
        munmap(p, sz); close(fd); return NULL;
    }
    off += 4;

    /* Version */
    uint32_t version;
    memcpy(&version, ptr + off, 4); off += 4;
    if (version != VOX_Q4_FILE_VERSION) {
        fprintf(stderr, "vox_q4_open: unsupported version %u\n", version);
        munmap(p, sz); close(fd); return NULL;
    }

    /* n_tensors */
    uint32_t n_tensors;
    memcpy(&n_tensors, ptr + off, 4); off += 4;

    vox_q4_file_t *f = (vox_q4_file_t *)calloc(1, sizeof(*f));
    if (!f) { munmap(p, sz); close(fd); return NULL; }
    f->mmap_ptr  = p;
    f->mmap_size = sz;
    f->fd        = fd;
    f->n_tensors = (int)n_tensors;
    f->tensors   = (vox_q4_tensor_t *)calloc(n_tensors, sizeof(vox_q4_tensor_t));
    if (!f->tensors) { free(f); munmap(p, sz); close(fd); return NULL; }

    for (uint32_t i = 0; i < n_tensors; i++) {
        if (off + 4 > sz) goto truncated;
        uint32_t name_len;
        memcpy(&name_len, ptr + off, 4); off += 4;

        /* name_len is rounded up to 4-byte boundary in the file */
        uint32_t name_len_padded = (name_len + 3u) & ~3u;
        if (off + name_len_padded + 8 > sz) goto truncated;
        if (name_len >= 256) { fprintf(stderr, "vox_q4_open: name too long\n"); goto err; }

        memcpy(f->tensors[i].name, ptr + off, name_len);
        f->tensors[i].name[name_len] = '\0';
        off += name_len_padded;

        uint64_t n_elems;
        memcpy(&n_elems, ptr + off, 8); off += 8;
        f->tensors[i].n_elems = (size_t)n_elems;

        size_t n_blocks  = VOX_Q4_NBLOCKS(n_elems);
        size_t data_size = n_blocks * sizeof(vox_q4_block_t);
        if (off + data_size > sz) goto truncated;

        f->tensors[i].blocks = (vox_q4_block_t *)(ptr + off);
        off += data_size;
    }

    return f;

truncated:
    fprintf(stderr, "vox_q4_open: file truncated: %s\n", path);
err:
    free(f->tensors);
    free(f);
    munmap(p, sz);
    close(fd);
    return NULL;
}

vox_q4_block_t *vox_q4_find(const vox_q4_file_t *f, const char *name) {
    for (int i = 0; i < f->n_tensors; i++)
        if (strcmp(f->tensors[i].name, name) == 0)
            return f->tensors[i].blocks;
    return NULL;
}

void vox_q4_close(vox_q4_file_t *f) {
    if (!f) return;
    if (f->mmap_ptr)  munmap(f->mmap_ptr, f->mmap_size);
    if (f->fd >= 0)   close(f->fd);
    free(f->tensors);
    free(f);
}
