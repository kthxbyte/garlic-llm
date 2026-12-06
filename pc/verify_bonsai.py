"""Comprueba que el .bin generado deshace exactamente los pesos del GGUF.

Para cada slot/tramo elegido: dequantiza lo que hemos escrito (from_q4s) y lo compara con
(code - 1) * d del GGUF original. Debe coincidir bit a bit.
"""
import struct
import sys

import numpy as np

import convert_bonsai as cb

FMT = cb.FMT


def from_q4s(wb, sb, rows, cols):
    T, nb = rows // 128, cols // 32
    words = np.frombuffer(wb, np.uint32).reshape(T, nb, 2, 64, 4).transpose(0, 3, 1, 2, 4).reshape(T, 64, nb, 8)
    q = np.zeros((T, 2, 64, nb, 8, 4), np.uint8)
    for h in range(2):
        for i in range(4):
            q[:, h, :, :, :, i] = (words >> (16 * h + 4 * i)) & 15
    sc = np.frombuffer(sb, np.uint32).reshape(T, nb, 64).transpose(0, 2, 1)
    d = np.stack([(sc & 0xFFFF).astype(np.uint16), (sc >> 16).astype(np.uint16)], axis=1).view(np.float16)
    return q.reshape(rows, cols), d.reshape(rows, nb)


def from_q3s(wb, sb, rows, cols):
    """Inverso de to_q3s: 6 palabras de 32 bits por carril y bloque, 5 columnas por mitad de 16 bits."""
    T, nb = rows // 128, cols // 32
    w = np.frombuffer(wb, np.uint32).reshape(T, nb, 384)
    run0 = w[:, :, :256].reshape(T, nb, 64, 4).transpose(0, 2, 1, 3)      # (T, lane, block, word)
    run1 = w[:, :, 256:].reshape(T, nb, 64, 2).transpose(0, 2, 1, 3)
    w6 = np.concatenate([run0, run1], axis=3)                              # 6 palabras por carril y bloque
    q = np.zeros((T, 2, 64, nb, 32), np.uint8)
    for h in range(2):
        for k in range(6):
            for i in range(5):
                q[:, h, :, :, 5 * k + i] = (w6[..., k] >> (16 * h + 3 * i)) & 7
        for j in range(3):
            q[:, h, :, :, 30] |= ((w6[..., j] >> (16 * h + 15)) & 1) << j
            q[:, h, :, :, 31] |= ((w6[..., 3 + j] >> (16 * h + 15)) & 1) << j
    sc = np.frombuffer(sb, np.uint32).reshape(T, nb, 64).transpose(0, 2, 1)
    d = np.stack([(sc & 0xFFFF).astype(np.uint16), (sc >> 16).astype(np.uint16)], axis=1).view(np.float16)
    return q.reshape(rows, cols), d.reshape(rows, nb)


def wqkv_map(g, srcs):
    """Fila de wqkv -> (indice de tensor fuente, fila). q y puerta van intercaladas por cabeza en attn_q."""
    nk = g.tensors[srcs[1]][0][1]
    nv = g.tensors[srcs[2]][0][1]
    m = [(0, int(r)) for r in cb.Q_IDX]
    m += [(1, i) for i in range(nk)]
    m += [(2, i) for i in range(nv)]
    m += [(0, int(r)) for r in cb.G_IDX]
    return m


def expected_tile(g, srcs, a, b, cols, kind, real=None):
    """Lo que el conversor escribe para las filas [a,b) del slot, ya decodificado: (q - centro) * d.

    `real` es el numero de filas con datos (lm_head se recorta y w_in se rellena): por encima, ceros.
    """
    center = 4 if kind == "q3s" else 8
    out = np.zeros((b - a, cols), np.float32)
    b_eff = b if real is None else max(a, min(b, real))
    runs = []                                   # [tensor, r0, r1, posicion en [a,b))
    if kind == "wqkv":                          # no es una concatenacion: q y puerta se des-intercalan
        m = wqkv_map(g, srcs)
        for i in range(a, b_eff):
            t, r = m[i]
            if runs and runs[-1][0] == t and runs[-1][2] == r:
                runs[-1][2] += 1
            else:
                runs.append([t, r, r + 1, i - a])
    else:
        for s, r0, r1, pos in cb._tile_sources(g, srcs, a, b_eff):
            runs.append([srcs.index(s), r0, r1, pos])
    src = open(cb.GGUF_PATH, "rb")
    for t, r0, r1, pos in runs:
        q, d = cb._read_codes(src, g, srcs[t], r0, r1, center - 1, center)
        w = (q.astype(np.int32) - center).astype(np.float32) * np.repeat(d.astype(np.float32), 32, axis=1)
        out[pos:pos + (r1 - r0)] = w
    src.close()
    return out


def main():
    g = cb.GGUF(cb.GGUF_PATH)
    sl, _ = cb.slots(g)
    by_name = {n: (srcs, cols, kind) for n, srcs, cols, kind in sl}

    d = (cb.OUT_DIR / "model.idx").read_bytes()
    n = struct.unpack_from("<I", d, 224 - 36)[0]
    recs = [struct.unpack_from("<QQIIQI", d, 224 + 36 * i) for i in range(n)]
    rec = {k: r for k, r in zip([x[0] for x in sl] + ["ids"], recs)}

    binf = open(cb.OUT_DIR / f"{cb.WEIGHTS_NAME}.bin", "rb")

    def check(slot, a, b):
        srcs, cols, kind = by_name[slot]
        off, size, rows, _c, scales, fmt = rec[slot]
        nb = cols // 32
        T0 = a // 128
        q4 = kind in ("q4s", "wqkv")                        # wqkv se empaqueta como q4s
        wtile = (2048 if q4 else 1536) * nb                 # bytes de palabras por tesela
        stile = 256 * nb                                    # bytes de escalas por tesela
        wb = b""
        sb = b""
        for t in range(T0, (b + 127) // 128):
            binf.seek(off + t * wtile)
            wb += binf.read(wtile)
            binf.seek(off + rows // 128 * wtile + t * stile)
            sb += binf.read(stile)
        ntiles = (b - a + 127) // 128
        dec = from_q4s if q4 else from_q3s
        q, dd = dec(wb, sb, ntiles * 128, cols)
        center = 4 if kind == "q3s" else 8
        got = (q.astype(np.int32) - center).astype(np.float32) * np.repeat(dd.astype(np.float32), 32, axis=1)
        got = got.reshape(-1, cols)[: b - a]
        # lm_head se recorta a los tokens que conoce el tokenizer: por encima de eso el conversor rellena con ceros
        real = min(cb.slot_rows(g, srcs), cb.VOCAB) if slot == "lm_head" else cb.slot_rows(g, srcs)
        want = expected_tile(g, srcs, a, b, cols, kind, real)
        diff = np.abs(got - want).max()
        print(f"  {slot:12} filas {a:>6}..{b:<6} ({kind})  max|diff| = {diff:g}  {'OK' if diff == 0 else 'FALLA'}")
        return diff == 0

    ok = True
    ok &= check("3.wqkv", 0, 128)          # q, cabeza 0: attn_q filas 0..128
    ok &= check("3.wqkv", 4096, 4224)      # k
    ok &= check("3.wqkv", 5120, 5248)      # v
    ok &= check("3.wqkv", 6144, 6272)      # puerta, cabeza 24: attn_q filas 12288..12416
    ok &= check("0.w_in", 0, 128)          # attn_qkv
    ok &= check("0.w_in", 8192, 8320)      # cruza a attn_gate
    ok &= check("0.w_in", 12288, 12416)    # ssm_beta (32) + ssm_alpha (32) + relleno (64) -> orden y ceros
    ok &= check("0.wgu", 0, 128)           # q3s
    ok &= check("0.wgu", 12288, 12416)     # cruza de gate a up
    ok &= check("lm_head", 248064, 248192)  # ultima tesela (el slot tiene 248.192 filas)
    print("\nVERIFICACION OK" if ok else "\nHAY FALLOS")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
