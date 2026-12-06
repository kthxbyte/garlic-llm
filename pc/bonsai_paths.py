"""Where the Bonsai 9B tools keep the model, the converted file and the reference dumps.

Nothing here is needed to build or run the app: it is only for pc/convert_bonsai.py and the checks.

  GARLIC_BONSAI    folder with the inputs and the outputs (default: <repo>/_bonsai)
  LLAMA_CPP_PRISM  checkout of the PrismML fork of llama.cpp, only for build_bonsai_ref.py

What lives in GARLIC_BONSAI:
  Ternary-Bonsai-2-9B-PQ2_0.gguf   the model as its authors publish it (Hugging Face, prism-ml)
  model.idx.orig                   the 9B's stock model.idx, to compare sizes against
  out/bonsai-9b-q4s.bin            what convert_bonsai.py writes (the weights the app reads)
  out/model.idx                    what convert_bonsai.py writes (becomes chat/assets_9b/model.idx)
  _refdump/*.f32                   what bonsai_ref.cpp dumps from llama.cpp, for check_bonsai_chain.py
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("GARLIC_BONSAI") or (REPO / "_bonsai"))
GGUF = DATA / "Ternary-Bonsai-2-9B-PQ2_0.gguf"
REF_IDX = DATA / "model.idx.orig"
OUT = DATA / "out"
DUMP = DATA / "_refdump"
BIN = OUT / "bonsai-9b-q4s.bin"
IDX = OUT / "model.idx"
LLAMA_SRC = os.environ.get("LLAMA_CPP_PRISM", "")
