// Transformada de Walsh-Hadamard de 4096 puntos, normalizada y con vector de signos, para los pesos
// "plegados" de Bonsai (prism.hadamard: normalized-sylvester-walsh-hadamard, block_size 4096,
// axis input-last-dimension, sign_mode explicit).
//
// El runtime de llama.cpp calcula  x' = H (x * signs) / 64,  es decir los signos ANTES de la mariposa.
// Un grupo de 256 hilos por fila: 16 elementos por hilo y 12 etapas en memoria local (16 KiB de LDS).
// Mismo orden de mariposa que la referencia, para que los flotantes coincidan.

#ifndef FWHT_H
#define FWHT_H

#define FWHT_N 4096u
#define FWHT_LOG2 12u

// x [rows * blocks][4096] en el sitio; un grupo por bloque de 4096.
// signs: blocks * 4096 valores (4096 para las matrices de 4096 columnas; 3 * 4096 para wdown, 12288).
// perm != 0: la entrada viene en orden "tiled" [hd, nk, rep] y la fold uso "grouped" [hd, rep, nk].
// El bloque de 4096 de la salida del DeltaNet son 32 cabezas de valor x 128 dimensiones (hd = 128,
// no 32): la permutacion es sobre CABEZAS enteras, no dentro de grupos de 32 columnas.
//   cabeza en la salida (orden agrupado)  p = rep + 2*nk,  p = k >> 7
//   cabeza de la que se lee (orden tiled) h = nk + 16*rep = (p >> 1) + 16*(p & 1)
//   indice dentro del bloque               k = hd + 128*p        ->      hd + 128*h
// Verificado contra llama.cpp (_refdump): con esta direccion, ssm_out de la capa 0 da rms 2e-4
// sobre |ref| 0,068; sin permutar 0,070 y con la inversa 0,059.
// perm: 0 = sin permutar, 1 = tiled->grouped (la correcta), 2 = la inversa (por si acaso).
#define GDN_HD 128u
#define GDN_NH 32u

static inline uint gdn_perm(uint k, uint mode) {
    uint hd = k & (GDN_HD - 1u);
    uint p  = (k >> 7) & (GDN_NH - 1u);
    uint h  = mode == 2u ? ((p & 15u) << 1) + (p >> 4)          // grouped->tiled (la inversa)
                         : (p >> 1) + ((p & 1u) << 4);          // tiled->grouped
    return hd + (h << 7);
}

kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void fwht4096(global float* x, global const float* signs, uint rows, uint blocks, uint perm) {
    local float s[FWHT_N];
    uint g = GID;                       // indice de bloque global
    uint base = g * FWHT_N;
    uint sbase = (g % blocks) * FWHT_N;
    uint t = LID;

    for (uint i = 0; i < FWHT_N / 256u; i++) {
        uint k = t + (i << 8);
        float v = x[base + (perm ? gdn_perm(k, perm) : k)];
        s[k] = v * signs[sbase + k];
    }
    BARRIER();

    for (uint h = 1; h < FWHT_N; h <<= 1) {
        // 2048 parejas por etapa, 8 por hilo
        for (uint i = 0; i < (FWHT_N / 2u) / 256u; i++) {
            uint p = t + (i << 8);                       // indice de pareja 0..2047
            uint lo = (p & (h - 1u)) + (((p / h) << 1) * h);
            float a = s[lo];
            float b = s[lo + h];
            s[lo] = a + b;
            s[lo + h] = a - b;
        }
        BARRIER();
    }

    for (uint i = 0; i < FWHT_N / 256u; i++) {
        uint k = t + (i << 8);
        x[base + k] = s[k] * 0.015625f;                  // 1 / sqrt(4096) = 1 / 64
    }
}

#endif
