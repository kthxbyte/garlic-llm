"""Fase 0: Bonsai 2 9B (PQ2_0 ternario) -> q4s EXACTO para Garlic LLM.

Idea de la Fase 0: los pesos son {−1, 0, +1}, asi que se guardan sin perdida como q4s con d = 1 y
nibbles q = w + 8 ∈ {7, 8, 9}. Se reutiliza el kernel matvec_q4s tal cual; lo unico nuevo en la app sera
la Hadamard y la permutacion de cabezas v.

  GARLIC_BONSAI=DIR python pc/convert_bonsai.py --plan     valida filas/columnas/tamanos contra el model.idx de referencia
  GARLIC_BONSAI=DIR python pc/convert_bonsai.py --write    escribe el .bin y el model.idx  (Fase 0)

to_q4s y pad128 son copias de pc/convert_9b_q4s.py (mismo autor, GPLv3) para no depender de sus globals.
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

import bonsai_paths as bp              # GARLIC_BONSAI: donde estan el GGUF, el .bin y el model.idx
GGUF_PATH = bp.GGUF
REF_IDX = bp.REF_IDX                   # el model.idx original del 9B (el de assets_9b lo sustituimos)
OUT_DIR = bp.OUT
WEIGHTS_NAME = "bonsai-9b-q4s"          # -> /data/bonsai-9b-q4s.bin  (no toca los pesos actuales)
VOCAB = 248070                          # tokens que conoce chat/assets/tokenizer.bin (el GGUF trae 248.320)
NH, NKV, HD = 16, 4, 256                # cabezas de atencion completa y dimension de cabeza
Q_IDX = np.array([h * 2 * HD + i for h in range(NH) for i in range(HD)], np.int64)
G_IDX = Q_IDX + HD                      # filas de la puerta dentro de attn_q (intercaladas por cabeza)
FMT = {"q4": 2, "q8": 1, "q4i": 3, "q4row": 4, "q3i": 5, "q4s": 6, "ids": 7, "q3s": 8}
QK = 128                                # bloque de PQ2_0


# --------------------------------------------------------------------------------------- GGUF
class GGUF:
    TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0", 30: "BF16", 42: "Q2_0", 142: "PQ2_0", 143: "PTQ1_0"}
    SCALAR = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4),
              6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}

    def __init__(self, path):
        self.f = open(path, "rb")
        self.buf = self.f.read(64 << 20)
        self.pos = 0
        assert self.u32() == 0x46554747, "no es un GGUF"
        self.version = self.u32()
        n_tensors = self.u64()
        n_kv = self.u64()
        self.meta = {}
        for _ in range(n_kv):
            k = self.s()
            v = self.value(self.u32())
            self.meta[k] = v
        self.tensors = {}
        for _ in range(n_tensors):
            name = self.s()
            nd = self.u32()
            dims = [self.u64() for _ in range(nd)]
            ttype = self.u32()
            off = self.u64()
            self.tensors[name] = (dims, self.TYPES.get(ttype, ttype), off)
        # los datos empiezan tras la tabla, alineados a `general.alignment`
        align = self.meta.get("general.alignment", 32)
        self.data_start = (self.pos + align - 1) // align * align
        self.f.close()

    def u32(self):
        v = struct.unpack_from("<I", self.buf, self.pos)[0]; self.pos += 4; return v

    def u64(self):
        v = struct.unpack_from("<Q", self.buf, self.pos)[0]; self.pos += 8; return v

    def s(self):
        n = self.u64(); v = bytes(self.buf[self.pos:self.pos + n]).decode("utf-8", "replace")
        self.pos += n; return v

    def value(self, t):
        if t == 8:
            return self.s()
        if t == 9:
            et = self.u32(); n = self.u64()
            if et == 8:
                return [self.s() for _ in range(n)]
            pos0 = self.pos
            self.pos += self.SCALAR[et][1] * n
            fmt, sz = self.SCALAR[et]
            return list(struct.unpack_from("<" + fmt[1] * n, self.buf, pos0)) if n else []
        fmt, sz = self.SCALAR[t]
        v = struct.unpack_from(fmt, self.buf, self.pos)[0]; self.pos += sz; return v


def gguf_rows(path, name, info, data_start, r0, r1):
    """Filas [r0, r1) de un tensor, como uint8 (codigos) o float32, segun el tipo."""
    dims, ttype, off = info
    cols = dims[0]
    with open(path, "rb") as f:
        if ttype == "PQ2_0":
            nb = cols // QK
            rb = nb * 34
            f.seek(data_start + off + r0 * rb)
            raw = np.frombuffer(f.read((r1 - r0) * rb), np.uint8).reshape(r1 - r0, nb, 34)
            d = raw[:, :, 0:2].copy().view(np.float16).reshape(r1 - r0, nb)
            # 32 bytes = 128 codigos de 2 bits, el primero en los bits bajos
            codes = np.zeros((r1 - r0, cols), np.uint8)
            for byte in range(32):
                b = raw[:, :, 2 + byte]
                for j in range(4):
                    codes[:, byte * 4 + j] = (b >> (2 * j)) & 3
            return codes, d
        if ttype == "F32":
            f.seek(data_start + off + r0 * cols * 4)
            return np.frombuffer(f.read((r1 - r0) * cols * 4), np.float32).reshape(r1 - r0, cols), None
        raise RuntimeError(f"tipo no soportado: {ttype}")


def gguf_flat(path, name, info, data_start):
    """Tensor 1-D o F32 completo, como bytes (se copia tal cual)."""
    dims, ttype, off = info
    n = int(np.prod(dims))
    nbytes = n * 4 if ttype == "F32" else None
    with open(path, "rb") as f:
        f.seek(data_start + off)
        return f.read(nbytes)


# --------------------------------------------------------------------------------------- q4s
def to_q4s(q, d):
    """q [rows, cols] nibbles 0..15, d [rows, nb] fp16 -> (palabras, escalas); rows % 128 == 0.
    Copia literal de pc/convert_9b_q4s.py."""
    rows, cols = q.shape
    T, nb = rows // 128, cols // 32
    q = q.astype(np.uint32).reshape(T, 2, 64, nb, 8, 4)
    half = q[..., 0] | (q[..., 1] << 4) | (q[..., 2] << 8) | (q[..., 3] << 12)
    words = half[:, 0] | (half[:, 1] << 16)
    words = words.reshape(T, 64, nb, 2, 4).transpose(0, 2, 3, 1, 4)
    d = d.astype(np.float16).view(np.uint16).astype(np.uint32).reshape(T, 2, 64, nb)
    sc = (d[:, 0] | (d[:, 1] << 16)).transpose(0, 2, 1)
    return np.ascontiguousarray(words).tobytes(), np.ascontiguousarray(sc).tobytes()


def to_q3s(q, d):
    """q [rows, cols] en 0..7, w = (q - 4) * d. Copia literal de pc/convert_9b_q4s.py."""
    rows, cols = q.shape
    T, nb = rows // 128, cols // 32
    q = q.astype(np.uint32).reshape(T, 2, 64, nb, 32)
    w = np.zeros((T, 64, nb, 6), np.uint32)
    for h in range(2):
        for k in range(6):
            for i in range(5):
                w[..., k] |= q[:, h, :, :, 5 * k + i] << (16 * h + 3 * i)
        for j in range(3):
            w[..., j] |= ((q[:, h, :, :, 30] >> j) & 1) << (16 * h + 15)
            w[..., 3 + j] |= ((q[:, h, :, :, 31] >> j) & 1) << (16 * h + 15)
    run0 = w[..., :4].transpose(0, 2, 1, 3)
    run1 = w[..., 4:].transpose(0, 2, 1, 3)
    words = np.concatenate([run0.reshape(T, nb, 256), run1.reshape(T, nb, 128)], axis=2)
    dd = d.astype(np.float16).view(np.uint16).astype(np.uint32).reshape(T, 2, 64, nb)
    sc = (dd[:, 0] | (dd[:, 1] << 16)).transpose(0, 2, 1)
    return np.ascontiguousarray(words).tobytes(), np.ascontiguousarray(sc).tobytes()


def pad128(q, d):
    """Rellena a multiple de 128 con (q=8, d≈0) -> contribucion nula. Copia de pc/convert_9b_q4s.py."""
    rows = q.shape[0]
    p = (-rows) % 128
    if p:
        q = np.concatenate([q, np.full((p, q.shape[1]), 8, np.uint8)])
        d = np.concatenate([d, np.full((p, d.shape[1]), 6.2e-5, np.float16)])
    return q, d


# --------------------------------------------------------------------------------------- slots
def slots(g):
    """[(slot, [tensores GGUF en orden], cols, kind)] en el orden del model.idx de Garlic."""
    n = g.meta["qwen35.block_count"]
    mask = 0
    full_mask = 0
    out = [("embed", ["token_embd.weight"], 4096, "q4row"),
           ("final_norm", ["output_norm.weight"], 0, "f32")]
    for i in range(n):
        # layer_types: en Bonsai, la atencion completa es i % 4 == 3 (0x88888888)
        full = (i % 4) == 3
        full_mask |= full << i
        base = f"blk.{i}."
        out.append((f"{i}.attn_norm", [base + "attn_norm.weight"], 0, "f32"))
        out.append((f"{i}.mlp_norm", [base + "post_attention_norm.weight"], 0, "f32"))
        if full:
            out += [(f"{i}.q_norm", [base + "attn_q_norm.weight"], 0, "f32"),
                    (f"{i}.k_norm", [base + "attn_k_norm.weight"], 0, "f32"),
                    (f"{i}.wqkv", [base + "attn_q.weight", base + "attn_k.weight", base + "attn_v.weight"], 4096, "wqkv"),
                    (f"{i}.wo", [base + "attn_output.weight"], 4096, "q4s")]
        else:
            out += [(f"{i}.w_in", [base + "attn_qkv.weight", base + "attn_gate.weight",
                                   base + "ssm_beta.weight", base + "ssm_alpha.weight"], 4096, "q4s"),
                    (f"{i}.conv", [base + "ssm_conv1d.weight"], 0, "f32"),
                    (f"{i}.A", [base + "ssm_a"], 0, "f32"),
                    (f"{i}.dt_bias", [base + "ssm_dt.bias"], 0, "f32"),
                    (f"{i}.gnorm", [base + "ssm_norm.weight"], 0, "f32"),
                    (f"{i}.wout", [base + "ssm_out.weight"], 4096, "q4s")]
        out += [(f"{i}.wgu", [base + "ffn_gate.weight", base + "ffn_up.weight"], 4096, "q3s"),
                (f"{i}.wdown", [base + "ffn_down.weight"], 12288, "q4s")]
    out.append(("lm_head", ["output.weight"], 4096, "q4s"))
    return out, full_mask


def slot_rows(g, srcs):
    return sum(g.tensors[s][0][1] for s in srcs)


def q4s_size(rows, cols):
    """Tamano exacto que produce to_q4s para un tensor (filas ya rellenadas a 128)."""
    T, nb = rows // 128, cols // 32
    return T * nb * (2048 + 256)      # 64 carriles x (32 B pesos + ... ) -> palabras 2048 B + escalas 256 B


def q3s_size(rows, cols):
    T, nb = rows // 128, cols // 32
    return T * nb * (1536 + 256)      # 6 palabras x 64 carriles x 4 B = 1536 B + escalas 256 B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    g = GGUF(GGUF_PATH)
    print(f"GGUF v{g.version}: {len(g.meta)} claves, {len(g.tensors)} tensores, datos en {g.data_start:,}")

    sl, full_mask = slots(g)
    print(f"slots {len(sl)}, mascara atencion completa {full_mask:#010x}")

    # referencia
    d = REF_IDX.read_bytes()
    nref = struct.unpack_from("<I", d, 224 - 36)[0]
    ref = [struct.unpack_from("<QQIIQI", d, 224 + 36 * i) for i in range(nref)]
    print(f"referencia: {nref} registros, {len(d)} bytes")

    total = 0
    ok = True
    print(f"\n{'slot':16} {'filas':>7} {'ref':>7} {'bytes':>12} {'ref bytes':>12}")
    for (name, srcs, cols, kind), r in zip(sl, ref):
        rows = slot_rows(g, srcs) if kind in ("q4s", "q3s", "q4row", "wqkv") else 0
        if name == "lm_head":
            rows = min(rows, VOCAB)
        if kind in ("q4s", "q3s", "wqkv"):
            rows_p = (rows + 127) // 128 * 128
            size = q4s_size(rows_p, cols) if kind in ("q4s", "wqkv") else q3s_size(rows_p, cols)
        elif kind == "q4row":
            size = rows * (cols // 2 + cols // 16)
            rows_p = rows
        else:
            dims = g.tensors[srcs[0]][0]
            size = int(np.prod(dims)) * 4
            rows_p = 0
        total += size
        mark = ""
        if name == "lm_head":
            mark = "  (recortado a los 248.070 tokens del tokenizer, relleno a 248.192)"
        elif size != r[1]:
            mark = "  <<< DIFIERE"; ok = False
        if name in ("embed", "final_norm", "lm_head") or name.endswith((".w_in", ".wqkv", ".wout", ".wgu", ".wdown")):
            print(f"{name:16} {rows_p:>7} {r[2]:>7} {size:>12,} {r[1]:>12,}{mark}")
        else:
            if size != r[1]:
                print(f"{name:16} {rows_p:>7} {r[2]:>7} {size:>12,} {r[1]:>12,}{mark}")
    print(f"\ntotal GPU+embed+ids aprox: {total/2**20:.0f} MiB")
    print("PLAN OK" if ok else "PLAN CON DIFERENCIAS")

    if a.write:
        write_all(g, sl, full_mask)


# --------------------------------------------------------------------------------------- escritura
def _tile_sources(g, srcs, a, b):
    """Tramos que tocan las filas [a, b) del slot: (tensor, r0, r1, pos) con r0/r1 dentro del tensor y pos en la tesela."""
    out, base = [], 0
    for s in srcs:
        n = g.tensors[s][0][1]
        lo, hi = max(a, base), min(b, base + n)
        if lo < hi:
            out.append((s, lo - base, hi - base, lo - a))
        base += n
    return out


def _read_codes(f, g, name, r0, r1, add, levels):
    """Filas r0..r1 de una fuente de matriz, ya en el esquema destino.

    Devuelve (q, d32): q con los codigos del destino (q4s 0..15 con centro 8, q3s 0..7 con centro 4)
    y d32 con una escala fp16 por bloque de 32 columnas.

    PQ2_0 (tipo 142) es exacto: el codigo c del GGUF vale w = (c - 1) * d128, asi que q = c + add
    (add = 7 para q4s / q4row, 3 para q3s) y la escala del grupo de 128 se replica a sus 4 bloques.
    El orden de bits es el de `dequantize_row_pq2_0`: el elemento j del bloque usa
    `(qs[j >> 2] >> ((j & 3) * 2)) & 3`, o sea los bits BAJOS del byte primero (~(6 - 2*j) permuta
    las columnas y el modelo da basura).

    F32 (tipo 0): el caso de ssm_beta / ssm_alpha, que van dentro de w_in. Se cuantizan por bloque de 32.
    """
    dims, ttype, off = g.tensors[name]
    cols = dims[0]
    if ttype == "PQ2_0":
        nb128 = cols // QK
        rb = nb128 * 34
        f.seek(g.data_start + off + r0 * rb)
        raw = np.frombuffer(f.read((r1 - r0) * rb), np.uint8).reshape(r1 - r0, nb128, 34)
        d = raw[:, :, 0:2].copy().view(np.float16).reshape(r1 - r0, nb128)
        bits = raw[:, :, 2:]
        codes = np.empty((r1 - r0, nb128, QK), np.uint8)
        for j in range(4):
            codes[:, :, j::4] = (bits >> (2 * j)) & 3
        q = (codes.reshape(r1 - r0, cols) + add).astype(np.uint8)
        return q, np.repeat(d, QK // 32, axis=1)
    if ttype == "F32":
        f.seek(g.data_start + off + r0 * cols * 4)
        w = np.frombuffer(f.read((r1 - r0) * cols * 4), np.float32).reshape(r1 - r0, cols)
        nb32 = cols // 32
        amax = np.abs(w).reshape(r1 - r0, nb32, 32).max(axis=2)
        d = (amax / (levels - 1)).astype(np.float16)
        d[d == 0] = np.float16(1.0)
        q = np.clip(np.rint(w / d.astype(np.float32).repeat(32, axis=1)) + levels, 0, 2 * levels - 1)
        return q.astype(np.uint8), d
    raise SystemExit(f"{name}: tipo {ttype} no soportado en una matriz")


def write_all(g, sl, full_mask):
    """Escribe el .bin (q4s/q3s exactos, F32 tal cual, embedding q4row) y el model.idx."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = OUT_DIR / f"{WEIGHTS_NAME}.bin"
    idx_path = OUT_DIR / "model.idx"
    m = g.meta
    vocab = VOCAB                      # el tokenizer de la app tiene 248.070; el GGUF trae 250 filas de relleno

    f = open(bin_path, "wb")
    src = open(GGUF_PATH, "rb")
    tensors = {}

    def put(slot, data, sb=b"", **meta):
        off = f.tell()
        f.write(data)
        f.write(sb)
        tensors[slot] = dict(offset=off, size=len(data) + len(sb), **meta)
        f.write(b"\0" * ((-f.tell()) % 256))

    total = len(sl)
    # (local) el embedding va SIEMPRE al final: el motor carga en la GPU los primeros gpu_size bytes y
    # lee la tabla del embedding por filas desde el disco, asi que tiene que quedar fuera de ese bloque.
    data_order = [s for s in sl if s[0] != "embed"] + [s for s in sl if s[0] == "embed"]
    gpu_size = 0
    for n_done, (name, srcs, cols, kind) in enumerate(data_order, 1):
        if name == "embed":
            gpu_size = f.tell()
        if kind in ("q4s", "q3s"):
            rows = sum(g.tensors[s][0][1] for s in srcs)
            if name == "lm_head":
                rows = min(rows, VOCAB)          # solo los tokens que conoce el tokenizer de la app
            add = 7 if kind == "q4s" else 3       # w = (q - 8) d  /  w = (q - 4) d  ->  codigo origen + 7 / + 3
            pad_code = 8 if kind == "q4s" else 4
            lv = 8 if kind == "q4s" else 4
            pad_rows = (-rows) % 128
            wparts, sparts = [], []
            for a in range(0, rows + pad_rows, 128):
                b = min(a + 128, rows)
                q = np.full((128, cols), pad_code, np.uint8)
                d = np.zeros((128, cols // 32), np.float16)
                for s, r0, r1, pos in _tile_sources(g, srcs, a, min(b, rows)):
                    c, dd = _read_codes(src, g, s, r0, r1, add, lv)
                    q[pos:pos + (r1 - r0)] = c
                    d[pos:pos + (r1 - r0)] = dd
                wb, sb = to_q4s(q, d) if kind == "q4s" else to_q3s(q, d)
                wparts.append(wb); sparts.append(sb)
            wb = b"".join(wparts); sb = b"".join(sparts)
            put(name, wb, sb, rows=(rows + 127) // 128 * 128, cols=cols,
                scales=len(wb), fmt="q4s" if kind == "q4s" else "q3s")
        elif kind == "wqkv":
            # Garlic espera [q | k | v | puerta]; el GGUF trae q y puerta intercaladas por cabeza
            rows = NH * 2 * HD + 2 * NKV * HD                      # 10240
            cq, dq = _read_codes(src, g, srcs[0], 0, g.tensors[srcs[0]][0][1], 7, 8)
            ck, dk = _read_codes(src, g, srcs[1], 0, g.tensors[srcs[1]][0][1], 7, 8)
            cv, dv = _read_codes(src, g, srcs[2], 0, g.tensors[srcs[2]][0][1], 7, 8)
            Q = np.empty((rows, cols), np.uint8)
            D = np.empty((rows, cols // 32), np.float16)
            Q[0:4096] = cq[Q_IDX]
            D[0:4096] = dq[Q_IDX]
            Q[4096:5120] = ck
            D[4096:5120] = dk
            Q[5120:6144] = cv
            D[5120:6144] = dv
            Q[6144:10240] = cq[G_IDX]
            D[6144:10240] = dq[G_IDX]
            wparts, sparts = [], []
            for t in range(rows // 128):
                wb, sb = to_q4s(Q[t * 128:(t + 1) * 128], D[t * 128:(t + 1) * 128])
                wparts.append(wb); sparts.append(sb)
            sball = b"".join(sparts)
            put(name, b"".join(wparts), sball, rows=rows, cols=cols, scales=len(b"".join(wparts)), fmt="q4s")
        elif kind == "q4row":
            rows = sum(g.tensors[s][0][1] for s in srcs)
            off0 = f.tell()
            step = 2048
            for a in range(0, rows, step):
                b = min(a + step, rows)
                q = np.zeros((b - a, cols), np.uint8)
                d = np.zeros((b - a, cols // 32), np.float16)
                for s, r0, r1, pos in _tile_sources(g, srcs, a, b):
                    c, dd = _read_codes(src, g, s, r0, r1, 7, 8)
                    q[pos:pos + (r1 - r0)] = c
                    d[pos:pos + (r1 - r0)] = dd
                # (local) q4row: el motor lee, por bloque de 32 columnas, los 16 bytes como q[0..15] y
                # sus nibbles altos como q[16..31]. Con pares consecutivos la fila salia permutada.
                g32 = (q + 0).reshape(b - a, cols // 32, 32)
                packed = (g32[:, :, :16] | (g32[:, :, 16:] << 4)).reshape(b - a, cols // 2).astype(np.uint8)
                row = np.concatenate([packed, d.view(np.uint8).reshape(b - a, cols // 16)], axis=1)
                f.write(row.tobytes())
            tensors[name] = dict(offset=off0, size=f.tell() - off0, rows=rows, cols=cols, scales=0, fmt="q4row")
            f.write(b"\0" * ((-f.tell()) % 256))
        else:
            dims, ttype, off = g.tensors[srcs[0]]
            src.seek(g.data_start + off)
            put(name, src.read(int(np.prod(dims)) * 4), fmt="f32")

        if n_done % 40 == 0 or n_done == total:
            print(f"  {n_done}/{total} {name}: {f.tell()/2**20:.0f} MiB", flush=True)

    if not gpu_size:                      # (local) ya lo fijo la posicion del embedding
        gpu_size = f.tell()
    ids = np.arange(vocab, dtype=np.uint32).tobytes()
    tensors["ids"] = dict(offset=f.tell(), size=len(ids), rows=vocab, cols=1, scales=0, fmt="ids")
    f.write(ids)
    size = f.tell()
    f.close(); src.close()

    head = struct.pack("<4s10I2f128sQI", b"PMQ5", m["qwen35.block_count"], 4096, 12288,
                       m["qwen35.attention.head_count"], m["qwen35.attention.head_count_kv"], 256, vocab,
                       8192, 248046, 248044, m["qwen35.attention.layer_norm_rms_epsilon"],
                       float(m["qwen35.rope.freq_base"]), f"/data/{WEIGHTS_NAME}.bin".encode(),
                       gpu_size, len(sl) + 1)
    head += struct.pack("<8I", m["qwen35.ssm.group_count"], m["qwen35.ssm.group_count"] * 2, 128, 128, 64,
                        full_mask, 248045, 7)
    order = [n for n, *_ in sl] + ["ids"]
    head += b"".join(struct.pack("<QQIIQI", tensors[k]["offset"], tensors[k]["size"], tensors[k].get("rows", 0),
                                 tensors[k].get("cols", 0), tensors[k].get("scales", 0), FMT.get(tensors[k]["fmt"], 0))
                     for k in order)
    idx_path.write_bytes(head)
    print(f"\n{bin_path.name}: {size:,} B ({size/2**20:.0f} MiB), GPU {gpu_size/2**20:.0f} MiB")
    print(f"{idx_path}: {len(head)} B, {len(order)} registros, flags 7, path /data/{WEIGHTS_NAME}.bin")
    (OUT_DIR / f"{WEIGHTS_NAME}.json").write_text(json.dumps({"size": size, "gpu_size": gpu_size, "vocab": vocab}, indent=1))


if __name__ == "__main__":
    main()
