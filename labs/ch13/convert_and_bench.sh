#!/bin/sh
# Lab 13.2 (tier T1, NOT EXECUTED in the book's build environment): convert, quantise and benchmark one model in
# MLX and in llama.cpp on the same prompts. Needs an Apple silicon Mac set up with env/bootstrap (Chapter 10),
# mlx and mlx-lm from the project lock, a pinned llama.cpp build (Chapter 12), and the 16-bit model files
# fetched once at a pinned commit. Record the environment-lock digest with every result.
#
# Part A  conversions (MLX): uniform 4-bit at g32, g64, g128; mixed_4_6; 8-bit g64
# Part B  conversions (llama.cpp): Q4_K_M and Q8_0 from the same 16-bit files (Chapter 12's commands)
# Part C  speed: decode and prompt rates at 512 and 8,192 prompt tokens, 128 generated, 5 repeats, on mains power
# Part D  two Macs (optional): mlx.launch with the ring backend, then JACCL if both Macs have Thunderbolt 5 and
#         macOS 26.2+, measuring all-reduce latency with a 16 kB message before any model run
# Part E  quality: Lab 12.2's 40 synthetic notices, greedy, label agreement and per-token KLD against the 16-bit model
set -eu
SRC=${SRC:?set SRC to the pinned 16-bit model directory}
OUT=${OUT:-$HOME/models/ch13}
mkdir -p "$OUT"

# Part A
for g in 32 64 128; do
  mlx_lm.convert --hf-path "$SRC" --mlx-path "$OUT/mlx-4bit-g$g" -q --q-bits 4 --q-group-size "$g"
done
mlx_lm.convert --hf-path "$SRC" --mlx-path "$OUT/mlx-mixed_4_6" -q --quant-predicate mixed_4_6 --q-group-size 64
mlx_lm.convert --hf-path "$SRC" --mlx-path "$OUT/mlx-8bit-g64" -q --q-bits 8 --q-group-size 64
du -sk "$OUT"/mlx-* > "$OUT/sizes_mlx.txt"

# Part B (paths as in Chapter 12; llama.cpp build recorded in the lock)
python3 "$LLAMA_CPP/convert_hf_to_gguf.py" "$SRC" --outtype bf16 --outfile "$OUT/model-bf16.gguf"
"$LLAMA_CPP/build/bin/llama-quantize" "$OUT/model-bf16.gguf" "$OUT/model-Q4_K_M.gguf" Q4_K_M
"$LLAMA_CPP/build/bin/llama-quantize" "$OUT/model-bf16.gguf" "$OUT/model-Q8_0.gguf" Q8_0
ls -l "$OUT"/*.gguf > "$OUT/sizes_gguf.txt"

# Part C
for m in "$OUT"/mlx-*; do
  python3 labs/ch13/mlx_speed.py --model "$m" --prompt-tokens 512 8192 --gen 128 --repeats 5 >> "$OUT/speed_mlx.jsonl"
done
for f in "$OUT"/model-Q4_K_M.gguf "$OUT"/model-Q8_0.gguf; do
  "$LLAMA_CPP/build/bin/llama-bench" -m "$f" -p 512,8192 -n 128 -r 5 -o jsonl >> "$OUT/speed_llamacpp.jsonl"
done
echo "Part C done: compare decode tok/s with Lab 13.1 section F's ceilings and per-step overheads"
