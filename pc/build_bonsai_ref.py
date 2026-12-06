"""Compila llama.cpp (fork PrismML con PQ2_0) a mano con Zig, sin CMake.

CMake se atasca en su deteccion de ABI dentro de esta VM, asi que se compilan las fuentes
una a una con `zig cc` / `zig c++` y se enlazan al final. Salida: llama-ref.exe con
nuestro programa de volcado de logits/tensores.

  python build_llama.py
"""
import os
import subprocess
import sys
from pathlib import Path

import bonsai_paths as bp

WS = bp.DATA                     # el .exe y los objetos van junto al modelo (GARLIC_BONSAI)
SRC = Path(bp.LLAMA_SRC)         # LLAMA_CPP_PRISM: el fork de llama.cpp
ZIG = bp.REPO / "toolchain" / "zig" / "zig.exe"
OBJ = WS / "llama-obj"
OUT = WS / "bonsai_ref.exe"

env = dict(os.environ)
env["ZIG_GLOBAL_CACHE_DIR"] = str(WS / "_zigcache")

INC = ["-I" + str(SRC / p) for p in ("include", "ggml/include", "ggml/src", "ggml/src/ggml-cpu", "src", "common")]
INC.append("-I" + str(WS / "llama-stub"))
DEF = ["-DNDEBUG", "-D_GNU_SOURCE", "-DGGML_USE_CPU=1", "-D_FILE_OFFSET_BITS=64"]
CSTD = ["-std=c11"]
CXXSTD = ["-std=c++17"]


def sources():
    out = []
    out += sorted(p for p in (SRC / "ggml" / "src").glob("*.c"))
    out += sorted(p for p in (SRC / "ggml" / "src").glob("*.cpp"))
    out += sorted(p for p in (SRC / "ggml" / "src" / "ggml-cpu").glob("*.c"))
    out += sorted(p for p in (SRC / "ggml" / "src" / "ggml-cpu").glob("*.cpp"))
    out += sorted((SRC / "ggml" / "src" / "ggml-cpu" / "arch" / "x86").glob("*.c"))
    out += sorted((SRC / "ggml" / "src" / "ggml-cpu" / "arch" / "x86").glob("*.cpp"))
    out += sorted((SRC / "ggml" / "src" / "ggml-cpu" / "tiled").glob("*.c"))
    out += sorted((SRC / "ggml" / "src" / "ggml-cpu" / "tiled").glob("*.cpp"))
    out += sorted(p for p in (SRC / "src").glob("*.cpp"))
    out += sorted(p for p in (SRC / "src" / "models").glob("*.cpp"))
    return out


def stub_build_info():
    d = WS / "llama-stub"
    d.mkdir(exist_ok=True)
    p = d / "build-info-stub.cpp"
    p.write_text(
        '#include "build-info.h"\n'
        'int llama_build_number(void) { return 0; }\n'
        'const char * llama_commit(void) { return "local"; }\n'
        'const char * llama_compiler(void) { return "zig clang"; }\n'
        'const char * llama_build_target(void) { return "x86_64-windows-gnu"; }\n'
        'const char * llama_build_info(void) { return "local build"; }\n'
        'void llama_print_build_info(const char * prefix, FILE * f) { (void)prefix; (void)f; }\n')
    return p


def obj_for(src: Path) -> Path:
    try:
        rel = src.relative_to(SRC)
    except ValueError:
        rel = Path("stub") / src.name
    return OBJ / (str(rel).replace("\\", "_").replace("/", "_") + ".o")


def compile_one(src: Path) -> tuple[Path, int, str]:
    obj = obj_for(src)
    if obj.exists() and obj.stat().st_mtime > src.stat().st_mtime:
        return obj, 0, ""
    is_c = src.suffix == ".c"
    cmd = [str(ZIG), "cc" if is_c else "c++", "-O2", "-fno-strict-aliasing",
           *(CSTD if is_c else CXXSTD), *DEF, *INC, "-c", str(src), "-o", str(obj)]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    return obj, r.returncode, (r.stdout or "") + (r.stderr or "")


def main():
    OBJ.mkdir(parents=True, exist_ok=True)
    stub = stub_build_info()
    srcs = sources() + [stub]
    print(f"{len(srcs)} fuentes", flush=True)
    objs, fails = [], []
    for i, s in enumerate(srcs, 1):
        obj, rc, log = compile_one(s)
        if rc != 0:
            fails.append((s, log))
            print(f"[{i}/{len(srcs)}] FALLA {s.name}", flush=True)
        else:
            objs.append(obj)
            if i % 20 == 0:
                print(f"[{i}/{len(srcs)}] ok", flush=True)
    print(f"compilados {len(objs)}, fallos {len(fails)}", flush=True)
    for s, log in fails[:6]:
        print(f"--- {s.relative_to(SRC)}", flush=True)
        print("\n".join(log.strip().splitlines()[:6]), flush=True)
    if fails:
        sys.exit(1)
    # enlazar con el programa de volcado
    main_cpp = bp.REPO / "pc" / "bonsai_ref.cpp"
    link = [str(ZIG), "c++", "-O2", *CXXSTD, *DEF, *INC, str(main_cpp),
            *[str(o) for o in objs], "-o", str(OUT)]
    print("enlazando…", flush=True)
    r = subprocess.run(link, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        print("\n".join((r.stdout or "").splitlines()[-25:]))
        print("\n".join((r.stderr or "").splitlines()[-25:]))
        sys.exit(1)
    print("listo:", OUT, flush=True)


if __name__ == "__main__":
    main()
