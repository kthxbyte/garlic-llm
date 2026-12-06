"""Test de pre-vuelo del .bin y del model.idx, ANTES de subirlos a la consola.

Comprueba lo que ya nos ha costado horas descubrir, y contra la referencia del PC (llama.cpp):
  1. indice: orden canonico de registros (embedding el 0), gpu_size = offset del embedding,
     `scales` como OFFSET, ids al final.
  2. embedding: la fila del token 65717 del .bin coincide con la del GGUF ya rotada.
  3. primera matvec: w_in de la capa 0 aplicada a esa entrada coincide con llama.cpp (_ref.log).
  4. presupuesto: gpu_size cabe en la GPU.

Salida 0 = todo bien; cualquier otra cosa = NO subir.
"""
import os
import struct
import sys

import numpy as np

import convert_bonsai as cb
import gguf_ref as gr
import verify_bonsai as vb
from gguf_ref import fwht_rows as fwht

import bonsai_paths as bp
BIN = str(bp.BIN)
IDX = str(bp.IDX)
REFLOG = str(bp.DATA / "_ref2.log")
TOK = 65717
GPU_BUDGET = 4512 << 20

fails, warns = [], []


def fail(msg):
    fails.append(msg)
    print(f"  FALLA  {msg}")


def ok(msg):
    print(f"  ok     {msg}")


def warn(msg):
    warns.append(msg)
    print(f"  aviso  {msg}")


# ---------------------------------------------------------------- indice
d = open(IDX, "rb").read()
n = struct.unpack_from("<I", d, 188)[0]
gpu_size = struct.unpack_from("<Q", d, 180)[0]
g = cb.GGUF(cb.GGUF_PATH)
sl, _ = cb.slots(g)
names = [s[0] for s in sl] + ["ids"]
rec = {k: struct.unpack_from("<QQIIQI", d, 224 + 36 * i) for i, k in enumerate(names)}

if names[0] != "embed":
    fail("el registro 0 no es el embedding (el motor asigna slots por posicion)")
else:
    ok("registro 0 = embedding")
if names[-1] != "ids":
    fail("el ultimo registro no es ids")
else:
    ok("ultimo registro = ids")

e_off, e_size = rec["embed"][0], rec["embed"][1]
if gpu_size != e_off:
    fail(f"gpu_size {gpu_size:,} != offset del embedding {e_off:,}")
else:
    ok(f"gpu_size = offset del embedding ({e_off:,})")
if gpu_size > GPU_BUDGET:
    fail(f"gpu_size {gpu_size/2**20:.0f} MiB no cabe en {GPU_BUDGET/2**20:.0f} MiB")
else:
    ok(f"gpu_size {gpu_size/2**20:.0f} MiB dentro del presupuesto")

bad_scales = 0
for k in names:
    off, size, rows, cols, sc, fmt = rec[k]
    if fmt in (6, 8):
        want = size - (rows // 128) * (cols // 32) * 256
        if sc != want:
            bad_scales += 1
if bad_scales:
    fail(f"{bad_scales} registros con `scales` distinto del offset")
else:
    ok("`scales` es el offset en todos los q4s/q3s")

# ---------------------------------------------------------------- embedding
gg = gr.GGUFRef()
S = gg.signs
emb = gg.pq2_0("token_embd.weight", TOK, TOK + 1)[0]
x_ref = fwht(emb[None, :])[0] * S          # H y luego signos (lo que hace llama.cpp)

rb = rec["embed"][3] // 2 + rec["embed"][3] // 16
f = open(BIN, "rb")
f.seek(rec["embed"][0] + TOK * rb)
row = f.read(rb)
cols = rec["embed"][3]
p = np.frombuffer(row[:cols // 2], np.uint8).reshape(cols // 32, 16)
q = np.concatenate([p & 15, p >> 4], axis=1).reshape(cols).astype(np.int16) - 8
dd = np.frombuffer(row[cols // 2:], np.float16).astype(np.float32)
x_bin = fwht(((q * np.repeat(dd, 32)).astype(np.float32))[None, :])[0] * S
derr = float(np.abs(x_bin - x_ref).max())
if derr > 0.15:
    fail(f"embedding del .bin difiere del GGUF: max|dif| {derr:.4f}")
else:
    ok(f"embedding coincide con el GGUF (max|dif| {derr:.4f}, cuantizacion 4 bits)")

# ---------------------------------------------------------------- primera matvec
if not os.path.exists(REFLOG):
    warn("no hay _ref2.log: se omite la comparacion de la matvec")
else:
    raw = open(REFLOG, "rb").read()
    txt = raw.decode("utf-16" if raw[:2] == b"\xff\xfe" else "utf-8", "replace")
    line = [l for l in txt.splitlines() if "linear_attn_qkv_mixed-0" in l]
    if not line:
        warn("_ref2.log sin linear_attn_qkv_mixed-0")
    else:
        REF = np.array([float(v) for v in line[0].split(":", 1)[1].split()])
        w_norm = gg.f32("blk.0.attn_norm.weight", 0, 1)[0]
        eps = float(gg.meta.get("qwen35.attention.layer_norm_rms_epsilon", 1e-6))
        xn = x_ref / np.sqrt((x_ref * x_ref).mean() + eps) * w_norm
        off, size, rows, cols2, sc, fmt = rec["0.w_in"]
        nb = cols2 // 32
        wtile, stile = 2048 * nb, 256 * nb
        f.seek(off); wb = f.read(wtile)
        f.seek(off + rows // 128 * wtile); sb = f.read(stile)
        qq, ddd = vb.from_q4s(wb, sb, 128, cols2)
        W = ((qq.astype(np.int16) - 8).reshape(128, nb, 32) * ddd.reshape(128, nb, 1)).reshape(128, cols2)
        y = W[:REF.size].astype(np.float32) @ fwht((xn * S)[None, :])[0]   # signos y luego H
        rms = float(np.sqrt(((y - REF) ** 2).mean()))
        if rms > 0.02:
            fail(f"primera matvec desviada de llama.cpp: rms {rms:.4f} (tolerancia 0.02)")
        else:
            ok(f"primera matvec coincide con llama.cpp (rms {rms:.4f})")
f.close()

print()
if fails:
    print(f"PRE-VUELO: NO SUBIR ({len(fails)} fallo(s), {len(warns)} aviso(s))")
    sys.exit(1)
print(f"PRE-VUELO: listo para subir ({len(warns)} aviso(s))")
