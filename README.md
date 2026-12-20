# cell-vlm

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

C inference engine for `HuggingFaceTB/SmolVLM-256M-Instruct` (`SigLIP-base-patch16-512` vision encoder, `4x4` pixel-shuffle connector, and `SmolLM2-135M` text decoder) targeting the Sony PlayStation 3 Cell Broadband Engine (1 PowerPC PPE, 6 user-accessible SPEs, `215 MiB` visible XDR DRAM, Linux `ppc64`, `libspe2`).

Reads `.jpg`, `.png`, `.bmp`, or `.ppm` images via `stb_image.h`, runs the `512x512` vision encoder and text decoder across the 6 SPEs (`spu/cell_vlm_spu.c`, `34.3 KiB` SPU `.text`), and outputs text captions. Total stripped size is `295 KB` (`259 KB` PPE binary + `36 KB` SPE ELF).

## Benchmarks

Measured on a 2006 Sony PlayStation 3 (`Linux 6.12.62 ppc64`, Cell BE `3.192 GHz`, 6 active SPUs, `79.8 MHz` decrementer, `215 MiB` visible XDR DRAM) using `CELL-Q4_32` weights (`58.66 MiB` vision + `97.25 MiB` text).

| Image | Vision Encode (`512x512` -> 64 tok) | Prefill (83 tok) | Peak Decode | Sample Output |
| --- | ---: | ---: | ---: | --- |
| `car.jpg` | 6.55 s (29.6 GOPS) | 182.7 tok/s (0.45 s) | 145.83 tok/s (6.86 ms/tok) | "In the foreground of this image, there is a blue and turquoise colored car. The car has an emblem on its front that looks like it's a vintage car... There are two wooden doors at the back side which have brown color panels" |
| `cats.jpg` (COCO) | 6.46 s (30.0 GOPS) | 167.9 tok/s (0.49 s) | 143.53 tok/s (6.97 ms/tok) | "In the foreground of this image there is a pink colored blanket on which two cats are lying. There are other remotes in the right side corner..." |
| `bee_640.jpg` | 6.42 s (30.2 GOPS) | 183.9 tok/s (0.45 s) | 142.64 tok/s (7.01 ms/tok) | "In the foreground of this image there are a few flowers and green leaves. On these plants there is an insect which seems to be in black color." |

For reference, the same C vision code compiled single-threaded on an x86-64 host takes `46.58 s` for the `512x512` SigLIP pass (`6.42 s` on 6 PS3 SPEs). Sustained LM-head XDR bandwidth during decode is `17.34 GB/s` (`81,520–81,677` decrementer ticks across `SPE0`–`SPE5`, `0.19%` spread).

### Stage 1 Vision Encode Breakdown (`6.42 s`, ~194 GFLOPs)

- Patch embedding (`Conv2d 3x16x16 -> 768` via 6-SPE Q4 GEMM): `0.07 s` (vs `3.08 s` on PPE)
- 12-layer SigLIP batched `Q4xQ11` GEMM (`QKV`, `O`, `FC1+GELU`, `FC2`): `4.03 s` (`43.2 GOPS` across 6 SPEs)
- 12-layer bidirectional attention (`12` heads, `1024x1024`, LS-resident Q8 K/V): `1.56 s`
- `4x4` pixel shuffle + `[576 x 12,288]` connector projection (6 SPEs): `0.05 s`
- PPE AltiVec LayerNorms and image resize: `0.45 s`

## Implementation Notes

- **Two-stage XDR memory management (`ppe/cell_vlm.c`):** Combined vision (`58.66 MiB`) and text (`97.25 MiB`) weights exceed free RAM on a running PS3 desktop (`~149 MiB` free). Stage 1 `mmap`s and `mlock`s `smolvlm256-vision.cbin`, encodes the image into `64 x 576` visual token embeddings (`144 KiB`), and unmaps the vision weights. Stage 2 then `mmap`s and `mlock`s `smolvlm256-text.cbin` (including `embed_tokens` to prevent page faults during decode) and substitutes the 64 visual embeddings at `<image>` (`49190`) token positions.
- **Batched `Q4 x Q11` SPU GEMM (`CELL_CMD_GEMM_Q4`, `spu/cell_vlm_spu.c`):** Unpacks each `4x32` `CELL-Q4_32` weight tile once from XDR and multiplies up to `B=8` image patches in SPU registers with fused bias addition and 4-wide SIMD `gelu_pytorch_tanh`.
- **Local-Store-resident vision attention (`CELL_CMD_VIS_ATTN`):** Quantizes `K` and `V` to 8-bit (`64 KiB` K + `64 KiB` V per `1024x64` head) so an entire attention head fits inside each SPE's `256 KiB` Local Store, with paired 2-query `K` unpacking and softmax sparsity skipping (`w > 5e-5`).
- **Text decoder:** Reuses the 128-byte-aligned `Q4xQ11` matvec, fused `GATE_UP_SWIGLU`, Q8 KV cache (`MAX_SEQ=512`), and AltiVec PPE norms/RoPE from `cell-llm`. All 7 SPU kernels share a `152 KiB` union Local Store buffer (`189.7 KiB / 256 KiB` total SPE footprint).

## Build and Usage

### 1. Convert weights and tokenizer (x86-64 or PS3)

Download `model.safetensors` and `tokenizer.json` from `HuggingFaceTB/SmolVLM-256M-Instruct`:

```bash
make convert_smolvlm
./convert_smolvlm weights/model.safetensors weights/smolvlm256-vision.cbin weights/smolvlm256-text.cbin
python3 tools/export_tokenizer.py weights/tokenizer.json weights/smolvlm256.ctok
```

### 2. Build on PlayStation 3 (`ppc64` Linux + `spu-gcc` + `libspe2`)

```bash
make SPU_CC=/path/to/spu-gcc SPU_SIZE=/path/to/spu-size \
     LIBSPE2_INC=/path/to/libspe2/include LIBSPE2_LIB=/path/to/libspe2/lib
```

### 3. Run

```bash
./cell-vlm --vision weights/smolvlm256-vision.cbin \
           --text weights/smolvlm256-text.cbin \
           --tok weights/smolvlm256.ctok \
           --spu spu/cell_vlm_spu.elf \
           --image photo.jpg --preview \
           --prompt "Describe this image in two short sentences."
```

## Limitations

- Single-image `512x512` input (no multi-tile image splitting) and hardcoded to `SmolVLM-256M-Instruct` dimensions.
- Because Stage 1 and Stage 2 weights are swapped sequentially under the `215 MiB` RAM ceiling, encoding a new image requires reloading the `58.66 MiB` vision file from disk (`~2.4 s`).
- Caption quality is bounded by the `256M` base model and 4-bit quantization.

## License

[MITNC-1.0](LICENSE) (MIT + No Claude, see [the-shop/mitnc](https://github.com/the-shop/mitnc)) — Venia LLC. Includes public-domain `stb_image.h` (`nothings/stb`).
