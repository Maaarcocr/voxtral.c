/*
 * quantize.c - Convert Voxtral BF16 safetensors weights to Q4 format
 *
 * Usage:
 *   ./quantize <model-dir> <output-dir>
 *
 * Reads:  <model-dir>/consolidated.safetensors
 * Writes: <output-dir>/consolidated.q4
 *
 * All large matrix weights (attention, FFN, adapter, token embeddings) are
 * quantized to Q4.  Small tensors (norms, biases, ada_norm) stay as float32
 * in the safetensors file and are loaded directly during inference.
 *
 * Output file format: see voxtral_quant.h
 */

#include "voxtral_quant.h"
#include "voxtral_safetensors.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <errno.h>
#include <inttypes.h>

/* ========================================================================
 * Tensor name lists to quantize
 * ======================================================================== */

/*
 * Patterns: if a tensor name contains any of these substrings AND is BF16,
 * it gets quantized.  Norms, biases, and the small ada_norm MLP stay as f32.
 */
static const char *Q4_PATTERNS[] = {
    "attention.wq.weight",
    "attention.wk.weight",
    "attention.wv.weight",
    "attention.wo.weight",
    "feed_forward.w1.weight",
    "feed_forward.w2.weight",
    "feed_forward.w3.weight",
    "tok_embeddings.weight",
    "audio_language_projection.0.weight",
    "audio_language_projection.2.weight",
    NULL
};

static int should_quantize(const safetensor_t *t) {
    if (t->dtype != DTYPE_BF16) return 0;
    for (int i = 0; Q4_PATTERNS[i]; i++)
        if (strstr(t->name, Q4_PATTERNS[i])) return 1;
    return 0;
}

/* ========================================================================
 * Write helpers (little-endian)
 * ======================================================================== */

static int write_u32(FILE *f, uint32_t v) {
    return (int)fwrite(&v, 4, 1, f) == 1 ? 0 : -1;
}

static int write_u64(FILE *f, uint64_t v) {
    return (int)fwrite(&v, 8, 1, f) == 1 ? 0 : -1;
}

static int write_bytes(FILE *f, const void *data, size_t n) {
    return fwrite(data, 1, n, f) == n ? 0 : -1;
}

/* ========================================================================
 * Main
 * ======================================================================== */

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <model-dir> <output-dir>\n", argv[0]);
        fprintf(stderr, "  Reads:  <model-dir>/consolidated.safetensors\n");
        fprintf(stderr, "  Writes: <output-dir>/consolidated.q4\n");
        return 1;
    }

    const char *model_dir  = argv[1];
    const char *output_dir = argv[2];

    /* Build paths */
    char sf_path[1024], q4_path[1024];
    snprintf(sf_path, sizeof(sf_path), "%s/consolidated.safetensors", model_dir);
    snprintf(q4_path, sizeof(q4_path), "%s/consolidated.q4", output_dir);

    /* Open safetensors */
    fprintf(stderr, "Opening %s ...\n", sf_path);
    safetensors_file_t *sf = safetensors_open(sf_path);
    if (!sf) {
        fprintf(stderr, "Failed to open safetensors file\n");
        return 1;
    }
    fprintf(stderr, "Found %d tensors\n", sf->num_tensors);

    /* Create output directory if needed */
    if (mkdir(output_dir, 0755) != 0 && errno != EEXIST) {
        fprintf(stderr, "Failed to create output dir %s: %s\n",
                output_dir, strerror(errno));
        safetensors_close(sf);
        return 1;
    }

    /* Count tensors to quantize */
    int n_q4 = 0;
    for (int i = 0; i < sf->num_tensors; i++)
        if (should_quantize(&sf->tensors[i])) n_q4++;
    fprintf(stderr, "Quantizing %d tensors to Q4\n", n_q4);

    /* Open output file */
    FILE *out = fopen(q4_path, "wb");
    if (!out) {
        fprintf(stderr, "Failed to open %s: %s\n", q4_path, strerror(errno));
        safetensors_close(sf);
        return 1;
    }

    /* Write header */
    if (write_bytes(out, VOX_Q4_FILE_MAGIC, 4) != 0 ||
        write_u32(out, VOX_Q4_FILE_VERSION)    != 0 ||
        write_u32(out, (uint32_t)n_q4)         != 0) {
        fprintf(stderr, "Write error (header)\n");
        fclose(out); safetensors_close(sf); return 1;
    }

    /* Quantize and write each tensor */
    int done = 0;
    for (int i = 0; i < sf->num_tensors; i++) {
        const safetensor_t *t = &sf->tensors[i];
        if (!should_quantize(t)) continue;

        int64_t n_elems = safetensor_numel(t);
        fprintf(stderr, "  [%d/%d] %-70s  %" PRId64 " elems ... ",
                done + 1, n_q4, t->name, n_elems);
        fflush(stderr);

        /* Get direct BF16 pointer (no copy) */
        uint16_t *bf16 = safetensors_get_bf16_direct(sf, t);
        if (!bf16) {
            fprintf(stderr, "SKIP (not BF16)\n");
            continue;
        }

        /* Allocate Q4 block buffer */
        size_t n_blocks = VOX_Q4_NBLOCKS((size_t)n_elems);
        vox_q4_block_t *blocks = (vox_q4_block_t *)malloc(n_blocks * sizeof(vox_q4_block_t));
        if (!blocks) {
            fprintf(stderr, "OOM\n");
            fclose(out); safetensors_close(sf); return 1;
        }

        /* Quantize */
        vox_q4_quantize_bf16(blocks, bf16, (size_t)n_elems);

        /* Write tensor header: name_len (padded to 4), name, n_elems, data */
        uint32_t name_len        = (uint32_t)strlen(t->name);
        uint32_t name_len_padded = (name_len + 3u) & ~3u;
        uint8_t  pad[4]          = {0, 0, 0, 0};
        uint32_t pad_bytes       = name_len_padded - name_len;

        if (write_u32(out, name_len)                         != 0 ||
            write_bytes(out, t->name, name_len)              != 0 ||
            write_bytes(out, pad, pad_bytes)                 != 0 ||
            write_u64(out, (uint64_t)n_elems)               != 0 ||
            write_bytes(out, blocks, n_blocks * sizeof(*blocks)) != 0) {
            fprintf(stderr, "Write error\n");
            free(blocks); fclose(out); safetensors_close(sf); return 1;
        }

        free(blocks);
        done++;

        /* Compression ratio */
        double orig_mb = (double)n_elems * 2.0 / (1024.0 * 1024.0);
        double q4_mb   = (double)n_blocks * sizeof(vox_q4_block_t) / (1024.0 * 1024.0);
        fprintf(stderr, "%.1f MB → %.1f MB (%.2fx)\n",
                orig_mb, q4_mb, orig_mb / q4_mb);
    }

    fclose(out);
    safetensors_close(sf);

    /* Print summary */
    struct stat st;
    if (stat(q4_path, &st) == 0) {
        fprintf(stderr, "\nWrote %s (%.1f MB)\n",
                q4_path, (double)st.st_size / (1024.0 * 1024.0));
    }
    fprintf(stderr, "Done. Run: ./voxtral -d %s --q4 -i audio.wav\n", output_dir);
    return 0;
}
