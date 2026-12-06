"""Compila UN shader y sustituye en chat/assets_9b/kernels.bin los kernels que define.

No se puede regenerar el fichero entero con pc/export_kernels_9b.py porque s3_relattn2 derrama registros con
LLVM 22 y el exportador aborta. Aqui se compila solo el shader que cambia y se sustituyen sus registros por
nombre (los que ya existian se descartan y se anaden al final del .text; las entradas son offsets dentro de
.text, asi que las demas siguen valiendo).

  python pc/add_kernel.py                 # shaders/fwht.cl (por defecto)
  python pc/add_kernel.py shaders/qwen35.cl --only delta_step,delta_step_rows
"""
import shutil
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_chat  # noqa: E402
from gpu import CLANG, Kernel, elf_symbols  # noqa: E402

ROOT = HERE.parent
SHADERS = ROOT / "shaders"
KBIN = ROOT / "chat" / "assets_9b" / "kernels.bin"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--only")]
    only = set()
    for a in sys.argv[1:]:
        if a.startswith("--only"):
            only = set(a.split("=", 1)[1].split(",")) if "=" in a else set()
    src = Path(args[0]) if args else SHADERS / "fwht.cl"
    if not src.is_absolute():
        src = ROOT / src
    # --only nombre1,nombre2  (tambien acepta --only=...)
    for i, a in enumerate(sys.argv[1:]):
        if a == "--only" and i + 2 < len(sys.argv):
            only = set(sys.argv[i + 2].split(","))
    obj = src.with_suffix(".o")
    print("clang:", " ".join(CLANG))
    print("shader:", src.name, ("solo: " + ",".join(sorted(only))) if only else "(todos)")
    subprocess.run(CLANG + ["-c", str(src), "-o", str(obj)], check=True)
    syms, sections = elf_symbols(obj.read_bytes())
    text = sections[".text"]

    new = []
    for sym, (sec, value, _size) in sorted(syms.items()):
        if sym.endswith(".kd"):
            name = sym[:-3]
            if only and name not in only:
                continue
            entry = syms[name][1]
            assert entry % 256 == 0, f"{name}: entry {entry} no alineada"
            k = Kernel(name, entry, sections[sec][value:value + 64])
            new = [(n, e, k2) for (n, e, k2) in new if n != name]   # si ya estaba, se reemplaza
            new.append((name, entry, k))
    print(f"compilado: {len(new)} kernel(s), {len(text)} B de codigo")
    if not new:
        sys.exit("no hay kernels que sustituir")

    old = KBIN.read_bytes()
    magic, count, textlen = struct.unpack_from("<4sII", old, 0)
    assert magic == b"PKRN", magic
    base = 12 + 52 * count
    assert len(old) == base + textlen, "hay datos tras .text"
    pad = (-textlen) % 256                     # la entrada de cada kernel tiene que caer en multiplo de 256
    print(f"kernels.bin: {count} kernels, {textlen} B de codigo (+{pad} de relleno)")

    rec_bytes = b""
    dropped = 0
    for i in range(count):
        rec = old[12 + 52 * i:12 + 52 * (i + 1)]
        rname = rec[:32].rstrip(b"\0").decode()
        if any(rname == n for n, _e, _k in new):   # idempotente: el registro viejo se sustituye
            dropped += 1
            continue
        rec_bytes += rec
    count -= dropped
    if dropped:
        print(f"  sustituidos {dropped} registro(s) previos del mismo kernel")
    text_old = old[base:base + textlen] + b"\0" * pad

    for name, entry, k in new:
        rec_bytes += struct.pack("<32sIIIII", name.encode(), len(text_old) + entry, k.rsrc1, k.rsrc2,
                                 k.user_sgprs, k.kernarg_sgpr)
    out = struct.pack("<4sII", b"PKRN", count + len(new), len(text_old) + len(text)) + rec_bytes + text_old + text

    shutil.copy2(KBIN, KBIN.with_suffix(".bin.bak"))
    KBIN.write_bytes(out)
    print(f"escrito: {KBIN.name}, {count + len(new)} kernels, {len(out)} B (copia en .bak)")
    for name, entry, k in new:
        assert (len(text_old) + entry) % 256 == 0
        print(f"  {name}: entrada {len(text_old) + entry}, lds {k.lds} B, kernarg {k.kernarg_size} B")


if __name__ == "__main__":
    main()
