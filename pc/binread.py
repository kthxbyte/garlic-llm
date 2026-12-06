"""Lector del .bin generado: tensores por nombre, ya dequantizados a float32.

Lo usan las comprobaciones que validan el ARTEFACTO (no el GGUF) contra el volcado de llama.cpp.
"""
import struct

import numpy as np

import convert_bonsai as cb
import verify_bonsai as vb

import bonsai_paths as bp

BIN = bp.BIN
IDX = bp.IDX


class Bin:
    def __init__(self, idx=IDX, binp=BIN):
        d = open(idx, "rb").read()
        self.n = struct.unpack_from("<I", d, 188)[0]
        self.gpu_size = struct.unpack_from("<Q", d, 180)[0]
        g = cb.GGUF(cb.GGUF_PATH)
        sl, _ = cb.slots(g)
        names = [s[0] for s in sl] + ["ids"]
        assert len(names) == self.n, f"{len(names)} nombres para {self.n} registros"
        self.rec = {k: struct.unpack_from("<QQIIQI", d, 224 + 36 * i) for i, k in enumerate(names)}
        self.srcs = {s[0]: s[1] for s in sl}
        self.dims = g.tensors
        self.f = open(binp, "rb")

    def close(self):
        self.f.close()

    # fmt: 0 F32, 4 q4row, 6 q4s, 7 ids, 8 q3s
    def f32(self, name):
        off, size, _rows, _cols, _sc, fmt = self.rec[name]
        assert fmt == 0, f"{name}: fmt {fmt}"
        dims = self.dims[self.srcs[name][0]][0]          # [cols, filas] como en el GGUF
        shape = (dims[1], dims[0]) if len(dims) > 1 else (1, dims[0])
        self.f.seek(off)
        a = np.frombuffer(self.f.read(size), np.float32)
        assert a.size == shape[0] * shape[1], f"{name}: {a.size} valores para {shape}"
        return a.reshape(shape)

    def rows(self, name, r0, r1):
        """Filas r0..r1 de una matriz q4s/q3s, dequantizadas (w = (q - 8) d  /  (q - 4) d)."""
        off, size, rows, cols, sc, fmt = self.rec[name]
        nb = cols // 32
        # q4s: 2048 B de palabras por (tesela, bloque de 32); q3s: 1536 B. Escalas: 256 B en ambos.
        wtile = (2048 if fmt == 6 else 1536) * nb
        stile = 256 * nb
        nb_t = rows // 128
        a, b = r0 // 128, (r1 + 127) // 128
        wparts, sparts = [], []
        for t in range(a, b):
            self.f.seek(off + t * wtile)
            wparts.append(self.f.read(wtile))
            self.f.seek(off + nb_t * wtile + t * stile)
            sparts.append(self.f.read(stile))
        wb, sb = b"".join(wparts), b"".join(sparts)
        center = 8 if fmt == 6 else 4          # q4s: w = (q - 8) d   q3s: w = (q - 4) d
        q, d = (vb.from_q4s(wb, sb, (b - a) * 128, cols) if fmt == 6
                else vb.from_q3s(wb, sb, (b - a) * 128, cols))
        W = ((q.astype(np.int16) - center).reshape((b - a) * 128, nb, 32) * d.reshape((b - a) * 128, nb, 1))
        return W.reshape((b - a) * 128, cols)[r0 - a * 128:r1 - a * 128].astype(np.float32)


if __name__ == "__main__":
    b = Bin()
    print(f"{b.n} registros, gpu_size {b.gpu_size:,}")
    W = b.rows("0.w_in", 0, 256)
    print("0.w_in[0:256]", W.shape, W.dtype, "max", float(np.abs(W).max()))
    A = b.f32("0.A")
    print("0.A", A.shape, A[:4].ravel())
    b.close()
