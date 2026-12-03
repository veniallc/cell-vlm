# cell-vlm

Bare-metal-style **Multimodal Vision-Language AI (`SmolVLM-256M-Instruct`)** written from scratch in pure C + Cell SPU intrinsics for a **2006 Sony PlayStation 3** (Cell Broadband Engine: 1 PowerPC PPE + 6 Synergistic Processing Elements, `215 MiB` usable XDR DRAM).

Drop any `.jpg`, `.png`, `.bmp`, or `.ppm` photo directly onto a 2006 PlayStation 3 — all 6 Cell SPEs run the full **`512×512` `SigLIP-base` Vision Transformer** and stream a natural-language description at **`145.8 tok/s`** with **zero Python, zero `llama.cpp`, zero OpenCV, and zero ML frameworks**.

- **`6.42s` full `512×512` SigLIP-base Vision Encode** (`194 GFLOPs` at **`30.2 GOPS`** sustained across 6× Cell SPEs — **`7.3×` faster than a modern x86-64 single-core CPU** running the same C code at `46.58s`)
- **`145.83 tok/s` multimodal decode** (`6.86 ms/tok`, **`183.9 tok/s`** multimodal prefill across 83 tokens including 64 visual tokens)
- **`17.34 GB/s` sustained LM-head XDR DRAM bandwidth** (`0.19%` spread across all 6 SPEs: `81,520–81,677` hardware decrementer ticks at `79.8 MHz`)
- **`295 KB` total stripped engine** (`259 KB` PPE host + built-in JPEG/PNG decoder + **`36 KB` Cell SPE ELF** containing just **`34.3 KiB`** of SPU `.text` machine code)
- Fits cleanly inside the PS3's `215 MiB` XDR DRAM with **zero swapping** via two-stage `mlock()` XDR pinning (`58.66 MiB` Vision → release → `97.25 MiB` Text)

---

## Verified Real PlayStation 3 Benchmarks

Hardware: **2006 Sony PlayStation 3** (`Linux 6.12.62 ppc64`, Cell BE `3.192 GHz`, 6 active SPUs, `79.8 MHz` decrementer, `215 MiB` visible XDR DRAM).
Model: `HuggingFaceTB/SmolVLM-256M-Instruct` (`Idefics3`: 12-layer `SigLIP-base-patch16-512` + `4×4` Pixel Shuffle Connector → 64 visual tokens + 30-layer `SmolLM2-135M` text decoder, `CELL-Q4_32`).

| Photo | Vision Encode (`512×512` → 64 tok) | Prefill (`83 tok`) | Peak Decode | Real PS3 Output |
|---|---:|---:|---:|---|
| **`car.jpg`** (VW Beetle + wooden doors) | **`6.55 s`** (`29.6 GOPS`) | **`182.7 tok/s`** (`0.45s`) | **`145.83 tok/s`** (`6.86 ms/tok`) | *"In the foreground of this image, there is a blue and turquoise colored car. The car has an emblem on its front that looks like it's a vintage car... There are two wooden doors at the back side which have brown color panels"* |
| **`cats.jpg`** (COCO 2 tabby cats + remotes) | **`6.46 s`** (`30.0 GOPS`) | **`167.9 tok/s`** (`0.49s`) | **`143.53 tok/s`** (`6.97 ms/tok`) | *"In the foreground of this image there is a pink colored blanket on which two cats are lying. There are other remotes in the right side corner..."* |
| **`bee_640.jpg`** (Bumblebee on pink flower) | **`6.42 s`** (`30.2 GOPS`) | **`183.9 tok/s`** (`0.45s`) | **`142.64 tok/s`** (`7.01 ms/tok`) | *"In the foreground of this image there are a few flowers and green leaves. On these plants there is an insect which seems to be in black color."* |

### Stage 1 Vision Encode Breakdown (`6.42s` Total, `194 GFLOPs` on 6× Cell SPE)
- **Patch Embedding (`Conv2d 3×16×16 → 768` on 6× SPE Q4 GEMM):** `0.07 s` (down from `3.08 s` on PPE CPU — `44×` speedup)
- **12-Layer SigLIP Batched `Q4×Q11` GEMM (`QKV`, `O`, `FC1+GELU`, `FC2`):** `4.03 s` (`43.2 GOPS` across 6 SPEs)
- **12-Layer Bidirectional Multi-Head Attention (`12 heads`, `1024×1024`, 100% LS-resident Q8 K/V):** `1.56 s`
- **4×4 Pixel Shuffle + `[576 × 12,288]` Connector Projection (6× SPE):** `0.05 s`
- **AltiVec LayerNorms + Image Resize:** `0.45 s`

---

## Architecture Highlights

1. **Two-Stage Zero-Swap XDR Pinning (`215 MiB` Console Budget):**
   - Stage 1 `mmap`s + `mlock`s `smolvlm256-vision.cbin` (`58.66 MiB`), encodes the `512×512` photo into `64 × 576` visual token embeddings (`144 KiB`), and immediately `munlock`s + `munmap`s the vision weights.
   - Stage 2 `mmap`s + `mlock`s `smolvlm256-text.cbin` (`97.25 MiB`, including `embed_tokens` so generated tokens never page-fault on the PS3's 5400-RPM hard drive), injects the 64 visual embeddings directly in place of `<image>` (`49190`) tokens, and decodes at `~145 tok/s`.
2. **Batched `Q4 × Q11` SPU `mpya` / `mpyhha` GEMM (`CELL_CMD_GEMM_Q4`):**
   - Unpacks each `4×32` `CELL-Q4_32` weight tile **once** from XDR DRAM and multiplies up to **`B = 8` image patches simultaneously** in SPU registers, with fused bias addition and 4-wide SIMD `gelu_pytorch_tanh`.
3. **100% Local-Store-Resident Bidirectional Vision Attention (`CELL_CMD_VIS_ATTN`):**
   - Compresses `K` and `V` to 8-bit (`64 KiB` K + `64 KiB` V per `1024×64` head), fitting an entire `512×512` image attention head inside each SPE's `256 KiB` Local Store at once with paired 2-query `K` unpacking and softmax sparsity skipping (`w > 5e-5`).
4. **128-Byte Cache-Line Aligned `v6` Text Decoder (`145.8 tok/s`):**
   - Quad-tile `lm_head` partitioning (`vocab=49,280` → `12,320` tiles = `3,080` 128B-aligned quad-tiles across 6 SPEs), fused `CELL_CMD_GATE_UP_SWIGLU`, Q8 KV cache (`MAX_SEQ=512`), and PowerPC AltiVec RoPE / LayerNorm / RMSNorm.
   - All 7 SPU kernels share a single `152 KiB` `union` Local Store arena (`189.7 KiB / 256 KiB` total SPU footprint).

---

## Quick Start

### 1. Convert `SmolVLM-256M-Instruct` Weights & Tokenizer (x86-64 or PS3)

Download `model.safetensors` and `tokenizer.json` from `HuggingFaceTB/SmolVLM-256M-Instruct`, then run:

```bash
make convert_smolvlm
./convert_smolvlm weights/model.safetensors weights/smolvlm256-vision.cbin weights/smolvlm256-text.cbin
python3 tools/export_tokenizer.py weights/tokenizer.json weights/smolvlm256.ctok
```

### 2. Build on PlayStation 3 (Linux `ppc64` + `spu-gcc` + `libspe2`)

```bash
make SPU_CC=/path/to/spu-gcc SPU_SIZE=/path/to/spu-size \
     LIBSPE2_INC=/path/to/libspe2/include LIBSPE2_LIB=/path/to/libspe2/lib
```

### 3. Let Your 2006 PlayStation 3 See

```bash
# Describe any JPEG / PNG / BMP / PPM photo (+ optional ANSI terminal preview!)
./cell-vlm --vision weights/smolvlm256-vision.cbin \
           --text weights/smolvlm256-text.cbin \
           --tok weights/smolvlm256.ctok \
           --spu spu/cell_vlm_spu.elf \
           --image photo.jpg --preview \
           --prompt "Describe this image in two short sentences."
```

---

## License

MIT — Venia LLC (`@veniallc`). Includes public-domain `stb_image.h` (`nothings/stb`).
