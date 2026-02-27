/*
 * voxtral_quant.h - Q4 (4-bit) weight quantization for Voxtral
 *
 * Format: 4-bit per weight, block size 32, absmax quantization.
 * Each block: { float scale; uint8_t qs[16]; } — 20 bytes, 32 values.
 *
 * Nibble encoding: qs[i] = lo_nibble | (hi_nibble << 4)
 *   lo_nibble encodes weight x[2*i],  hi_nibble encodes weight x[2*i+1]
 *   weight value = nibble - 8, so range is -8..+7
 *   scale = absmax(block) / 7.0f
 *
 * TL GEMV kernel: ARM NEON hot path uses vqtbl1q_s8 (vectorized table
 * lookup) to map nibble indices 0..15 to signed int8 weight values -8..+7,
 * then widens to float and FMA-accumulates with the activation vector.
 *
 * File format (.q4): see vox_q4_open() below.
 */

#ifndef VOXTRAL_QUANT_H
#define VOXTRAL_QUANT_H

#include <stdint.h>
#include <stddef.h>

/* ========================================================================
 * Q4 Block
 * ======================================================================== */

#define VOX_Q4_BLOCK_SIZE 32

typedef struct {
    float   scale;    /* absmax(block) / 7.0f */
    uint8_t qs[16];   /* nibble pairs: qs[i] = lo | (hi << 4), both 0..15 */
} vox_q4_block_t;     /* 20 bytes — sizeof == 20 on all supported targets */

/* Number of Q4 blocks needed to cover n elements */
#define VOX_Q4_NBLOCKS(n) (((n) + VOX_Q4_BLOCK_SIZE - 1) / VOX_Q4_BLOCK_SIZE)

/* ========================================================================
 * Quantization / Dequantization
 * ======================================================================== */

/* Quantize n BF16 elements to Q4 blocks (used by the quantize tool). */
void vox_q4_quantize_bf16(vox_q4_block_t *out, const uint16_t *in, size_t n_elems);

/* Dequantize n_blocks Q4 blocks to float32 (prefill BLAS path). */
void vox_q4_dequantize(float *out, const vox_q4_block_t *blocks, size_t n_blocks);

/* ========================================================================
 * Linear Layers (Q4 weights × f32 activations)
 *
 * W_q4 is stored row-major: W_q4[out_dim][in_dim/32 blocks].
 * in_dim must be a multiple of VOX_Q4_BLOCK_SIZE (32).
 *
 * seq_len == 1: TL NEON GEMV (hot path for single-token decode).
 * seq_len  > 1: dequantize W to scratch buffer + BLAS (prefill / encoder).
 * ======================================================================== */

void vox_linear_nobias_q4(float *y, const float *x, const vox_q4_block_t *W,
                           int seq_len, int in_dim, int out_dim);

void vox_linear_q4(float *y, const float *x, const vox_q4_block_t *W,
                   const float *bias, int seq_len, int in_dim, int out_dim);

/* ========================================================================
 * Quantized Weight File (.q4)
 *
 * Binary layout (all integers little-endian):
 *   [0..3]  magic:     char[4]   "VOXQ"
 *   [4..7]  version:   uint32_t  1
 *   [8..11] n_tensors: uint32_t
 *
 *   For each tensor (sequential):
 *     name_len:   uint32_t
 *     name:       char[name_len_rounded_to_4]  (padded with 0s, 4-byte aligned)
 *     n_elems:    uint64_t
 *     data:       vox_q4_block_t[ceil(n_elems/32)]
 *
 * The data section for each tensor is always at a 4-byte aligned offset
 * (guaranteed by rounding name_len up to the next multiple of 4).
 * Since sizeof(vox_q4_block_t)==20 (a multiple of 4), all blocks and their
 * float scale fields are naturally 4-byte aligned.
 * ======================================================================== */

#define VOX_Q4_FILE_MAGIC   "VOXQ"
#define VOX_Q4_FILE_VERSION 1u

typedef struct {
    char             name[256];
    size_t           n_elems;   /* total float elements */
    vox_q4_block_t  *blocks;    /* direct pointer into mmap'd region */
} vox_q4_tensor_t;

typedef struct {
    void            *mmap_ptr;
    size_t           mmap_size;
    int              fd;
    vox_q4_tensor_t *tensors;
    int              n_tensors;
} vox_q4_file_t;

/* Open a .q4 file (memory-mapped). Returns NULL on error. */
vox_q4_file_t  *vox_q4_open(const char *path);

/* Find a tensor by name and return its block array, or NULL if not found. */
vox_q4_block_t *vox_q4_find(const vox_q4_file_t *f, const char *name);

/* Close and free all resources. */
void            vox_q4_close(vox_q4_file_t *f);

#endif /* VOXTRAL_QUANT_H */
