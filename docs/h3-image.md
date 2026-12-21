# MiniMax-H3-Image on SM70

`onecat image` renders text prompts to local PNG files. Use the executable and CUDA library built from the same checkout. The default uses the **six-step pruned Comfy-Org ConvRot INT8** checkpoint, plain text conditioning and the FP16 image VAE. Experimental NVFP4 files can be selected independently for the text encoder and denoiser. This CLI handles text-to-image generation only.

## Prepare the checkpoint

Use the [Comfy-Org checkpoint](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/bacff39403ac8e4a4cb6e34d5a130455b3da3bf2) and the [original tokenizer](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/tree/8ced60068623def5b74b4d10558117cb61d6482d/tokenizer). Keep the following layout under a model directory. The four files require about 46 GiB. Check the [model license](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) before use.

```bash
root="$PWD/h3-image"
(
  mkdir -p "$root" && cd "$root" || exit 1
  set -eu
  repo=https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/bacff39403ac8e4a4cb6e34d5a130455b3da3bf2
  for f in diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors \
           text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
           vae/minimax_h3_image_vae_fp16.safetensors
  do
    curl -fL --retry 4 --create-dirs -C - -o "$f" "$repo/$f"
  done
  curl -fL --retry 4 -o tokenizer.json https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/tokenizer/tokenizer.json
  sha256sum -c - <<'SUMS'
83eb140f1ff95c068f8a6886e6d3f3d0d4ab2e07bb2fe6d2ef992a51146ee622  diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors
bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af  vae/minimax_h3_image_vae_fp16.safetensors
a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7  tokenizer.json
SUMS
)
```

## Optional NVFP4 files

The model directory can contain either or both variants of each component. For a smaller download, replace the corresponding INT8 downloads and checksum entries above with the selected files below. Keep the same tokenizer and VAE.

```bash
(
  cd "$root" || exit 1
  set -eu
  repo=https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/bacff39403ac8e4a4cb6e34d5a130455b3da3bf2
  for f in diffusion_models/minimax_h3_image_pruned_nvfp4.safetensors \
           text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
  do
    curl -fL --retry 4 --create-dirs -C - -o "$f" "$repo/$f"
  done
  sha256sum -c - <<'SUMS'
62006e3974873e34e6f80f8fffad67e28843afe9d62a2aa93403bbf530797506  diffusion_models/minimax_h3_image_pruned_nvfp4.safetensors
35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6  text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
SUMS
)
```

Add `--nvfp4-text` for the AWQ text encoder and `--nvfp4-dit` for the diffusion transformer. On V100 the loader converts the blocked scale layout and E2M1 nibble order, and expands weights to FP16 for multiplication. The global and per-block scales, text input smoothing and separate projection scales are preserved. Activations remain FP16. This is a weight-only implementation on SM70. NVFP4 changes the weights and can change composition, object details and lettering at the same seed. Use INT8 for comparisons with previous INT8 renders.

## Render and measure

Use four V100s with full NVLink connectivity for tensor parallelism. A fresh output directory avoids overwriting earlier images. Choose the memory policy independently of the checkpoint.

| Configuration | Memory policy |
| --- | --- |
| Four cards with at least 25 GiB free on each | Expand weights once at load time. |
| Four cards with less than 25 GiB free on any card, including 4 × 16 GiB | Keep quantized weights resident. Reuse one projection buffer per device. |
| Four cards with `--low-vram` | Force the packed policy even when more memory is available. |
| Two 32 GiB cards with `--compact` | Place the packed text encoder and packed denoiser on separate devices. Set `CUDA_VISIBLE_DEVICES=0,1`. |

Automatic selection never changes precision. The initial JSON line reports `devices`, `packed`, `nvfp4_text` and `nvfp4_dit`. The 25 GiB threshold selects a policy and cannot guarantee capacity for every combination of prompt and image size.

```bash
export LD_LIBRARY_PATH="$PWD/build/cpp:${LD_LIBRARY_PATH:-}"
CUDA_VISIBLE_DEVICES=0,1,2,3 crates/target/release/onecat image \
  --model "$root" --out ./renders --seed 42 \
  --prompt 'A small red ceramic teapot and two lemons on a wooden table by a sunny window.' \
  --size 512x512,1024x1024,1344x768,768x1344,1280x720,1920x1080 --repeat 3
```

Repeat `--prompt` to reuse the loaded model. Each prompt is encoded once without a chat template, padding or truncation. Very short subjects can produce unrelated poster text. For plain English or Chinese phrases up to four tokens, RT adds a local composition hint and reports the exact additions as `prepended_prefix` and `appended_suffix`. The English hint asks for a fully visible subject with space around it and a simple background. Quoted text, special tokens and numeric-only input are preserved. Use `--literal-prompt` for exact token input. For best quality follow [MiniMax's prompt guidance](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) and describe the full scene in detail. This command does not call an external prompt enhancer. The command rejects empty input and more than 4096 tokens.

### Generation and output dimensions

`--size` sets the delivered PNG dimensions, 256–2048 pixels per side. Following [MiniMax's generation settings](https://github.com/MiniMax-AI/MiniMax-H3-Image#request-parameters), RT defaults to `--min-generation-area 4194304`. For a smaller request it scales both axes by the same factor, rounds each to the nearest 32 pixels (ties to even), then resizes the decoded RGB image with Lanczos3. A 512×512 output uses a 2048×2048 canvas. A 1920×1080 output uses 2720×1536. Rounding can put the actual area slightly below the target.

The SM70 implementation accepts a floor of 1024–4194304 pixels. Use `--min-generation-area 1048576` for faster previews or `--min-generation-area 1024` for the previous native grid. At or above the selected floor, RT rounds each axis up to a complete patch and center crops, so native 1920×1080 uses 1920×1088. To replay an earlier short English prompt, also use `--literal-prompt` with the complete previous input (logged prefix + original prompt + logged suffix). Changing the grid changes the seeded noise layout and can change the composition. Longer prompts and more patches increase the quadratic attention workspace. A long prompt can exceed available memory even for a small PNG.

The command prints JSON lines. Compare `canvas` and `min_generation_area` alongside output `width` and `height` when benchmarking. `load_ms` covers setup and weight materialization, `encode_ms` covers Qwen and the two-layer refiner. Each `render_ms` includes workspace setup, six denoising steps, tiled VAE decode and any resize or crop. `with_png_ms` adds PNG encoding and writing. For one new prompt on a loaded model, add `encode_ms` to `with_png_ms`. For a cold CLI process also count model load, startup and teardown. The seed uses RT's own packed-patch noise generator. Matching an external sampler's seed does not fix its initial latent.

## Numerical and performance checks

Both four-card policies partition the text layers across devices and split DiT heads and MLP channels four ways. A single reusable workspace can hold the largest recent render. The input prompt, noise and position table are refreshed as needed. The two-card path releases denoising buffers before decoding. All modes use FP16 matrix operands and FP32 accumulation. The refiner and DiT use power-of-two scaling throughout each residual stream, including bias and variance compensation. The SwiGLU value branch is scaled independently. No denoising steps are skipped. A non-finite stage output aborts the render.

```bash
cargo test --locked --manifest-path crates/Cargo.toml -p onecat-ops --test convrot -- --ignored
cargo test --locked --manifest-path crates/Cargo.toml -p onecat-vision --test h3_image_cuda -- --ignored
cargo test --locked --manifest-path crates/Cargo.toml -p onecat-vision --lib h3_image
cargo test --locked --manifest-path crates/Cargo.toml -p onecat-vision --lib nvfp4_codes_scales_and_smoothing -- --ignored
```

Use identical prompts, shape, seed and checkpoint to compare the two four-card policies. Check PNG hashes across repeats, changes in aspect ratio and changes of prompt. Report the first image separately from repeated renders to expose workspace setup. Two-card execution changes the reduction order. For that comparison and for checkpoint changes, inspect pixel differences, subject counts, typography, geometry and tile seams. Quantization loss relative to BF16 needs a matched higher-precision reference with identical conditioning and initial noise.
