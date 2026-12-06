"""Puerta de verificacion del ARTEFACTO: reproduce la capa 0 completa desde el .bin ya escrito y la
compara con el volcado real de llama.cpp (_refdump/). Devuelve 0 solo si todo cuadra.

A diferencia de check_bin.py (estructura + primera matvec), aqui se comprueba la cadena entera:
  w_in (qkv|gate|beta|alpha) -> conv(salteada, se toma del volcado) -> regla delta -> rmsnorm con
  puerta -> permutacion de cabezas v -> ssm_out

Referencia: llama-ref.exe con el prompt de 4 tokens 65717, 11, 7702, 45907 ("Hola, como estas").
  python build_llama.py && llama-ref.exe _bonsai\\...gguf "Hola, como estas" > _ref7.log
"""
import sys

import numpy as np

import binread
import gguf_ref as gr

import bonsai_paths as bp

D = str(bp.DUMP)
TOKENS = [65717, 11, 7702, 45907]
T, NK, NV, SV = 4, 16, 32, 128
EPS = 1e-6

fails = []


def check(label, got, ref, tol):
    d = float(np.sqrt(((got - ref) ** 2).mean()))
    m = float(np.abs(got - ref).max())
    ok = d <= tol
    print(f"  {'ok    ' if ok else 'FALLA '} {label:34} rms {d:10.3e}  max|dif| {m:10.3e}"
          f"  (|ref| {float(np.sqrt((ref**2).mean())):.4f}, tol {tol:g})")
    if not ok:
        fails.append(label)


def fwht(x, n=4096):
    r = np.asarray(x, np.float32).reshape(-1, n).copy()
    h = 1
    while h < n:
        r = r.reshape(r.shape[0], n // (2 * h), 2, h)
        a = r[:, :, 0, :].copy()
        b = r[:, :, 1, :].copy()
        r[:, :, 0, :] = a + b
        r[:, :, 1, :] = a - b
        r = r.reshape(-1, n)
        h *= 2
    return (r / np.sqrt(n)).reshape(np.shape(x))


load = lambda n: np.fromfile(rf"{D}\{n}.f32", np.float32)
need = ("attn_norm-0", "linear_attn_qkv_mixed-0", "beta-0", "alpha-0", "z-0",
        "q_conv_predelta-0", "k_conv_predelta-0", "v_conv_predelta-0",
        "final_output-0", "linear_attn_out-0")
try:
    refs = {n: load(n) for n in need}
except FileNotFoundError as e:
    sys.exit(f"falta el volcado {e.filename}: regeneralo con llama-ref.exe (ver cabecera)")

for n in need:
    if refs[n].size % T:
        sys.exit(f"{n}: {refs[n].size} valores, no es el volcado de {T} tokens")

gg = gr.GGUFRef()
S = gg.signs
b = binread.Bin()

xn = refs["attn_norm-0"].reshape(T, 4096)
rot = lambda x: fwht(np.asarray(x, np.float32) * S)

print(f"artefacto: {b.n} registros, gpu_size {b.gpu_size:,}; referencia: {T} tokens")

# --- 1) w_in: qkv|gate (plegados) y beta|alpha (primales, dentro del mismo tensor) ------
W = b.rows("0.w_in", 0, 12288)
got = np.stack([W[0:8192] @ rot(xn[t]) for t in range(T)])
check("w_in qkv (plegado)", got.reshape(-1), refs["linear_attn_qkv_mixed-0"], 0.05)

tail = b.rows("0.w_in", 12288, 12352)
beta_bin_raw = tail[:32] @ xn.T                             # (32, T), pre-sigmoid
alpha_bin = tail[32:] @ xn.T                                # (32, T)
# beta/alpha son F32 en el modelo y van a 4 bits dentro de w_in: la comparacion es RELATIVA
for label, got, ref in (("w_in beta (F32 -> q4s)", beta_bin_raw, refs["beta-0"]),
                        ("w_in alpha (F32 -> q4s)", alpha_bin, refs["alpha-0"])):
    d = float(np.sqrt(((got.T.reshape(-1) - ref) ** 2).mean()))
    rel = d / float(np.sqrt((ref ** 2).mean()))
    ok = rel < 0.06
    print(f"  {'ok    ' if ok else 'FALLA '} {label:34} rms {d:10.3e}  ({rel*100:5.2f} % de |ref|, tol 6 %)")
    if not ok:
        fails.append(label)

# --- 2) attn_gate (tambien dentro de w_in, plegada) ------------------------------
zg = np.stack([W[8192:12288] @ rot(xn[t]) for t in range(T)])
check("attn_gate (z)", zg.reshape(-1), refs["z-0"], 0.05)

# --- 3) convolucion causal: valida el orden de los taps que usa conv_silu -------------
conv_in = load("linear_attn_qkv_mixed-0").reshape(T, 8192)
conv_ref = load("conv_output_raw-0").reshape(T, 8192)
Wc = b.f32("0.conv")                                     # [8192 canales][4 taps]
yc = np.zeros((T, 8192), np.float32)
for t in range(T):
    for kk in range(4):                                  # w0 con el mas antiguo
        src = t - (3 - kk)
        if src >= 0:
            yc[t] += conv_in[src] * Wc[:, kk]
check("conv 4 taps (antiguo primero)", yc.reshape(-1), conv_ref.reshape(-1), 0.005)

# --- 4) recurrencia delta --------------------------------------------------------
q = refs["q_conv_predelta-0"].reshape(T, NK, SV)
k = refs["k_conv_predelta-0"].reshape(T, NK, SV)
v = refs["v_conv_predelta-0"].reshape(T, NV, SV)
A = b.f32("0.A").ravel()
dt = b.f32("0.dt_bias").ravel()
gnorm = b.f32("0.gnorm").ravel()
z = refs["z-0"].reshape(T, NV, SV)


def chain(beta, alpha_raw):
    """Regla delta con estado cero + normalizacion con puerta; devuelve [T, 4096]."""
    al = alpha_raw + dt[None, :]
    g0 = A[None, :] * np.where(al > 20.0, al, np.log1p(np.exp(al)))
    out = np.zeros((T, NV, SV), np.float32)
    for h in range(NV):
        St = np.zeros((SV, SV), np.float32)
        for t in range(T):
            St *= np.float32(np.exp(g0[t, h]))
            delta = (v[t, h] - St.T @ k[t, h % NK]) * beta[t, h]
            St += np.outer(k[t, h % NK], delta)
            out[t, h] = (St.T @ q[t, h % NK]) / np.sqrt(SV)
    g = out / np.sqrt((out * out).mean(axis=2, keepdims=True) + EPS) * gnorm[None, None, :]
    return (g * (z / (1.0 + np.exp(-z)))).reshape(T, 4096)


# con beta/alpha exactos del volcado: aisla la formula de la recurrencia
hv = chain(1.0 / (1.0 + np.exp(-refs["beta-0"].reshape(T, NV))), refs["alpha-0"].reshape(T, NV))
check("final_output (formula exacta)", hv.reshape(-1), refs["final_output-0"], 0.005)

# con beta/alpha del ARTEFACTO (F32 a 4 bits): mide lo que cuesta ese redondeo
beta_bin = 1.0 / (1.0 + np.exp(-beta_bin_raw))
hv_app = chain(beta_bin.T.copy(), alpha_bin.T.copy())
check("final_output (beta/alpha del .bin)", hv_app.reshape(-1), refs["final_output-0"],
      0.06 * float(np.sqrt((refs["final_output-0"] ** 2).mean())))

# --- 4) permutacion de cabezas v + ssm_out --------------------------------------
perm = np.empty_like(hv)
for p in range(NV):
    src = (p >> 1) + 16 * (p & 1)
    perm[:, SV * p:SV * (p + 1)] = hv[:, SV * src:SV * (src + 1)]
Wo = b.rows("0.wout", 0, 4096)
yo = np.stack([Wo @ rot(perm[t]) for t in range(T)])
check("linear_attn_out (perm + ssm_out)", yo.reshape(-1), refs["linear_attn_out-0"], 0.005)

b.close()
print()
if fails:
    print(f"CADENA: FALLA ({len(fails)}: {', '.join(fails)})")
    sys.exit(1)
print("CADENA: OK")
