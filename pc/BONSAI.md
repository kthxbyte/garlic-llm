# Bonsai 9B: a ternary model on the 9B engine

[Ternary Bonsai 2-9B](https://huggingface.co/prism-ml) is Qwen3.5-9B with its weights quantized to `{-1, 0, +1}`
times an fp16 scale per group of 128, and a **Hadamard rotation folded into the weights** that the runtime has to
apply to the activations. Its GGUF comes in `PQ2_0` (2.125 bits a weight) or `PTQ1_0` (1.625).

The engine already ran this geometry (32 layers, one in four full attention, heads of 256, RoPE 64, Gated DeltaNet
with a 128-wide state): what was missing was the weight format, the rotation and one detail of the DeltaNet's value
heads. These tools convert the published GGUF into the files the app reads, and check the result against llama.cpp.

## What is where

| File | |
|---|---|
| `pc/convert_bonsai.py` | GGUF `PQ2_0` -> `bonsai-9b-q4s.bin` + `model.idx` (q4s/q3s, the Hadamard left folded) |
| `pc/verify_bonsai.py` | reads the written tiles back and compares them with the source tensors |
| `pc/check_bonsai_bin.py` | pre-flight of the pair: record order, `gpu_size`, `scales` as an offset, the embedding |
| `pc/check_bonsai_chain.py` | layer 0 of the **converted file** against llama.cpp's intermediates, end to end |
| `pc/gguf_ref.py` | `PQ2_0` reader, the 16384 signs, the Walsh-Hadamard |
| `pc/binread.py` | reads a converted `.bin` by tensor name |
| `pc/bonsai_ref.cpp`, `pc/build_bonsai_ref.py` | dump llama.cpp's intermediates with the PrismML fork (the reference) |
| `shaders/fwht.h`, `shaders/fwht.cl` | the 4096-point Walsh-Hadamard kernel (signs, `/64`, the value-head permutation) |
| `chat/bonsai_signs.h` | the 16384 `prism.hadamard.sign_values`, as `BONSAI_SIGNS` |
| `pc/add_kernel.py` | compile one shader and replace its kernels in `kernels.bin` (no full export needed) |

`GARLIC_BONSAI` points at the folder with the model and the dumps (see `pc/bonsai_paths.py`).

## The four things that are not obvious

1. **`PQ2_0` bit order.** Element `j` of a 128-weight block lives in field `(j & 3)` of byte `j >> 2`, least
   significant bits first: `q = (qs[j >> 2] >> ((j & 3) * 2)) & 3`, and `w = (q - 1) * d`. Reading the fields from
   the other end of the byte permutes the columns of every ternary matrix. With the 8192 rows of `attn_qkv` as the
   test, the right order correlates `+1.0000` with llama.cpp and the others `+0.19` and `+0.08`.
2. **The rotation is convention, not arithmetic.** `x' = FWHT(x * signs) / 64`, signs **before** the butterflies,
   blocks of 4096. For the *embedding* the order is the other one: `H` first, then the signs
   (`qwen35.cpp:747-757`). Getting that backwards is a silent `sqrt(2)`.
3. **`gdn_v_grouped`.** `ssm_out` reads its value heads in `[hd, nk, rep]` order, so before its rotation the vector
   must be reordered `y[hd + 128p] = x[hd + 128((p>>1) + 16(p&1))]`. Without it the layer output is plausible but
   wrong (rms 0.070 against 0.00020, over |ref| 0.068).
4. **The value heads pair with the key heads *in turn*.** llama.cpp repeats q and k from 16 to 32 heads with
   `ggml_repeat_4d`, and the fused op uses `iv1 % neq1`, i.e. `kh = h % n_kh`; `delta_step` used
   `h / (n_vh / n_kh)` (blocks), which only matches for head 0.

## The loop

```sh
export GARLIC_BONSAI=/path/to/_bonsai     # Ternary-Bonsai-2-9B-PQ2_0.gguf, model.idx.orig, out/, _refdump/
export LLAMA_CPP_PRISM=/path/to/llama.cpp-prism

python pc/convert_bonsai.py --plan        # rows, columns and sizes against the 9B's stock model.idx
python pc/convert_bonsai.py --write       # -> $GARLIC_BONSAI/out/bonsai-9b-q4s.bin and model.idx
python pc/verify_bonsai.py                # the written tiles against the GGUF
python pc/check_bonsai_bin.py             # pre-flight; must end in "listo para subir"

python pc/build_bonsai_ref.py             # llama-ref of the fork, next to the model
cd $GARLIC_BONSAI && ./bonsai_ref.exe Ternary-Bonsai-2-9B-PQ2_0.gguf "Hola, como estas" > _ref7.log
cd - && python pc/check_bonsai_chain.py   # the converted file against those dumps; must end in "CADENA: OK"

cp $GARLIC_BONSAI/out/model.idx chat/assets_9b/model.idx
python pc/add_kernel.py shaders/fwht.cl                       # only the first time
python pc/add_kernel.py shaders/qwen35.cl --only delta_step   # after touching the DeltaNet
python build_chat.py --test
```

Then the package and the weights go to the console, and `/data/ps4ai_log.txt` says which model it loaded (its
`model.idx` FNV fingerprint) and prints a layer-0 probe to compare with the numbers above.

## What was measured (a base PS4)

The whole layer 0 of the converted file against llama.cpp, four tokens of prompt:

```
w_in qkv (folded)                 rms 3.4e-03   (|ref| 2.5618)
w_in beta / alpha (F32 -> q4s)    4.4 % / 4.1 % of |ref|
attn_gate (z)                     rms 3.3e-03
conv 4 taps (oldest first)        exact
final_output (delta rule + gate)  rms 4.3e-09  (exactly the formula)
linear_attn_out (perm + ssm_out)  rms 1.4e-04
```

The remaining few percent in the console's probes is the engine's int8 activation quantization, not a difference in
the arithmetic. The model answers coherently at about 19-20 tokens/s reading 4.64 GB, which is the q4s size: this
is the *correctness* stage. The ternary formats (`t13`, 1.625 bits a weight, written for the 27B in
`shaders/tern.h`) are the next step and would cut the file to about 1.9 GB.
