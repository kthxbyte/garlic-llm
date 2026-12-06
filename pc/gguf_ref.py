"""Acceso al GGUF original de Bonsai, que es la referencia de verdad.

Extraido de ref_check.py para poder reutilizarlo. Decodifica PQ2_0 con el orden de bits
CORRECTO (MSB primero), que es el que reproduce lo que calcula llama.cpp.
"""
import struct

import numpy as np

import bonsai_paths as bp

GGUF = str(bp.GGUF)

SC = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4),
      6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}


class GGUFRef:
    def __init__(self, path=GGUF):
        self.buf = open(path, "rb").read()
        pos = 0

        def u32():
            nonlocal pos
            v = struct.unpack_from("<I", self.buf, pos)[0]; pos += 4; return v

        def u64():
            nonlocal pos
            v = struct.unpack_from("<Q", self.buf, pos)[0]; pos += 8; return v

        def st():
            nonlocal pos
            n = u64(); v = self.buf[pos:pos + n].decode("utf-8", "replace"); pos += n; return v

        assert u32() == 0x46554747, "no es un GGUF"
        u32()
        nten, nkv = u64(), u64()
        align = 32
        self.meta = {}
        for _ in range(nkv):
            k = st(); t = u32()
            if t == 9:
                et = u32(); n = u64()
                if et == 8:
                    self.meta[k] = [st() for _ in range(n)]
                else:
                    f, sz = SC[et]
                    self.meta[k] = list(np.frombuffer(self.buf, np.dtype(f), n, pos)); pos += sz * n
            elif t == 8:
                self.meta[k] = st()
            else:
                f, sz = SC[t]
                self.meta[k] = struct.unpack_from(f, self.buf, pos)[0]; pos += sz
                if k == "general.alignment":
                    align = int(self.meta[k])
        self.tensors = {}
        for _ in range(nten):
            name = st(); nd = u32()
            dims = [u64() for _ in range(nd)]
            tt = u32(); off = u64()
            self.tensors[name] = (dims, tt, off)
        self.data0 = (pos + align - 1) // align * align
        self.signs = np.array(self.meta["prism.hadamard.sign_values"], np.int32)[:4096].astype(np.float32)

    def pq2_0(self, name, r0, r1):
        """Filas r0..r1 de un tensor PQ2_0 (bloques de 34 B: fp16 d + 32 B de codigos).

        Orden de bits = el de `dequantize_row_pq2_0`: el elemento j del bloque usa
        `(qs[j>>2] >> ((j&3)*2)) & 3`, o sea el primer elemento en los bits BAJOS del byte.
        Con np.unpackbits (MSB primero) eso es emparejar cada dos bits como (1,2), no (2,1).
        """
        dims, tt, off = self.tensors[name]
        assert tt == 142, f"{name}: tipo {tt}"
        cols = dims[0]
        q, d = self.pq2_0_codes(name, r0, r1)
        return ((q.astype(np.float32) - 1.0) * d[:, :, None]).reshape(r1 - r0, cols)

    def pq2_0_codes(self, name, r0, r1):
        """Solo los codigos 0..3, con el desplazamiento explicito (sin unpackbits).

        `dequantize_row_pq2_0`: el elemento j del bloque usa
        `(qs[j>>2] >> ((j&3)*2)) & 3`. Es la version de referencia y la que usa
        `pc/convert_bonsai.py`; sirve para contrastar `pq2_0`.
        """
        dims, tt, off = self.tensors[name]
        assert tt == 142, f"{name}: tipo {tt}"
        cols = dims[0]
        nb = cols // 128
        rb = nb * 34
        raw = np.frombuffer(self.buf, np.uint8, (r1 - r0) * rb, self.data0 + off + r0 * rb)
        blk = raw.reshape(r1 - r0, nb, 34)
        by = blk[:, :, 2:]
        q = np.empty((r1 - r0, nb, 128), np.uint8)
        for k in range(4):
            q[:, :, k::4] = (by >> (2 * k)) & 3
        d = blk[:, :, :2].copy().view("<f2").astype(np.float32)[:, :, 0]
        return q, d

    def f32(self, name, r0, r1):
        dims, tt, off = self.tensors[name]
        assert tt == 0, f"{name}: tipo {tt}"
        cols = dims[0]
        return np.frombuffer(self.buf, np.float32, (r1 - r0) * cols,
                             self.data0 + off + r0 * cols * 4).reshape(r1 - r0, cols)


def fwht_rows(w):
    """Transformada de Walsh-Hadamard normalizada por filas (H/64)."""
    n = w.shape[-1]
    r = np.array(w, np.float32, copy=True)
    h = 1
    while h < n:
        r = r.reshape(*r.shape[:-1], n // (2 * h), 2, h)
        a = r[:, :, 0, :].copy()
        b = r[:, :, 1, :].copy()
        r[:, :, 0, :] = a + b
        r[:, :, 1, :] = a - b
        r = r.reshape(*w.shape)
        h *= 2
    return r / 64.0
