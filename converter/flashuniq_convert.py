#!/usr/bin/env python3
"""FlashUniQ Zero-Calibration GGUF Converter.

Converts any GGUF architecture (Dense, MoE, Looped Dense, Looped MoE, Hybrid Attention)
into FlashUniQ format in ~7-30 seconds with zero calibration data:
  - 16-point Walsh-Hadamard Transform (H_16) + Universal 1 KB 2D Codebook VQ2D_K256 (4.25 bpw)
    for heavy 2D/3D body and expert matrices (ne00 % 256 == 0, >= 1M elements).
  - Automatic sparing of small/sensitive control tensors (norms, biases, routers,
    convs, attn_k/v, loop control gates, hc_*, res_query, embeddings, LM head).
  - For BF16/F16/F32 sources: converts embeddings, LM head, and attn_k/v to lossless Q8_0,
    unlocking the Q8_0 Exact 2-Stage MIPS LM Head kernel at inference.
"""
import argparse
import ctypes as c
import os
import struct
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gguf
import numpy as np

KIND = gguf.GGMLQuantizationType
HERE = Path(__file__).resolve().parent

SPARE_SUBSTRINGS = (
    "norm",
    "bias",
    "scale",
    "conv",
    "rope",
    "ffn_gate_inp",
    "exp_probs",
    "hc_",
    "loop_",
    "res_query",
    "attn_rel",
    "attn_sink",
    "clip",
    "per_layer",
    "ssm_",
    "mtp.",
)

Q8_KEEP_SUBSTRINGS = (
    ".attn_k.",
    ".attn_v.",
)


def find_ggml_lib(explicit: Path | None) -> Path:
    candidates = []
    if explicit:
        candidates.append(explicit)
    if os.environ.get("LLAMA_CPP_DIR"):
        candidates.append(Path(os.environ["LLAMA_CPP_DIR"]) / "build/bin/libggml-base.dylib")
    if os.environ.get("LL"):
        candidates.append(Path(os.environ["LL"]) / "build/bin/libggml-base.dylib")
    repo_root = HERE.parent
    candidates += [
        repo_root / "llama-build/bin/libggml-base.dylib",
        Path.home() / ".unsloth/llama.cpp/build/bin/libggml-base.dylib",
        Path("/opt/homebrew/lib/libggml-base.dylib"),
    ]
    for p in candidates:
        if p and p.exists():
            return p
    raise FileNotFoundError(
        "Could not locate libggml-base.dylib. Build with metal/build_metal.sh or pass --ggml-lib /path/to/libggml-base.dylib."
    )


def load_encoder_lib():
    cfile = HERE / "vqlut_enc.c"
    sofile = HERE / "libvqlut_enc.dylib"
    if not sofile.exists() or sofile.stat().st_mtime < cfile.stat().st_mtime:
        subprocess.run(["clang", "-O3", "-shared", "-fPIC", str(cfile), "-o", str(sofile)], check=True)
    lib = c.CDLL(str(sofile))
    fn = lib.encode_rows_vqlut256
    fn.argtypes = [c.c_void_p, c.c_int, c.c_int, c.c_void_p, c.c_void_p]
    fn.restype = None
    return lib


def build_voronoi_grid(C: np.ndarray, grid_n: int = 1024, lim: float = 4.0) -> np.ndarray:
    """Exact 1024x1024 2D Voronoi LUT (1 MB, L2-resident) mapping (x, y) -> nearest centroid in C."""
    xs = np.linspace(-lim, lim, grid_n, dtype=np.float32)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    c2 = np.sum(C * C, axis=1)
    grid = np.empty(pts.shape[0], dtype=np.uint8)
    for s in range(0, pts.shape[0], 65536):
        sub = pts[s : s + 65536]
        grid[s : s + 65536] = np.argmin(c2[None, :] - 2.0 * (sub @ C.T), axis=1).astype(np.uint8)
    return np.ascontiguousarray(grid.reshape(grid_n, grid_n))


def bf16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    return (raw_u16.astype(np.uint32) << 16).view(np.float32)


def make_dequant_fn(ggml_lib, ttype: KIND):
    if ttype == KIND.BF16:
        return "bf16"
    if ttype == KIND.F16:
        return "f16"
    if ttype == KIND.F32:
        return "f32"
    for name in (
        "dequantize_row_" + ttype.name.lower().replace("_k", "_K"),
        "dequantize_row_" + ttype.name.lower(),
    ):
        if hasattr(ggml_lib, name):
            fn = getattr(ggml_lib, name)
            fn.argtypes = [c.c_void_p, c.c_void_p, c.c_int64]
            fn.restype = None
            return fn
    return None


def decide_action(t, ggml_lib, min_elems: int = 1_048_576, convert_q4: bool = True):
    nm = t.name
    shape = list(map(int, t.shape))
    width = shape[0]
    tt = t.tensor_type

    if len(shape) not in (2, 3):
        return "copy", tt

    is_fp = tt in (KIND.BF16, KIND.F16, KIND.F32)

    if nm in ("token_embd.weight", "output.weight"):
        if is_fp and width % 32 == 0:
            return "q8_0", KIND.Q8_0
        return "copy", tt

    if any(s in nm for s in Q8_KEEP_SUBSTRINGS):
        if is_fp and width % 32 == 0:
            return "q8_0", KIND.Q8_0
        return "copy", tt

    if any(s in nm for s in SPARE_SUBSTRINGS):
        return "copy", tt

    if width % 256 != 0 or int(t.n_elements) < min_elems:
        return "copy", tt

    skip_types = {KIND.IQ4_XS, KIND.IQ3_S, KIND.IQ3_XXS, KIND.IQ2_XS, KIND.IQ2_XXS, KIND.IQ2_S, KIND.Q2_K, KIND.Q3_K}
    if not convert_q4:
        skip_types |= {KIND.Q4_K, KIND.Q4_0, KIND.Q4_1, KIND.IQ4_NL}
        for extra in ("NVFP4", "MXFP4"):
            if hasattr(KIND, extra):
                skip_types.add(getattr(KIND, extra))
    if tt in skip_types:
        return "copy", tt

    if make_dequant_fn(ggml_lib, tt) is None:
        return "copy", tt

    # Stored using GGML_TYPE_IQ4_XS wire slot (136 B / 256 weights = 4.25 bpw)
    return "vq256", KIND.IQ4_XS


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True, help="Input GGUF path (BF16/F16/Q8/Q4_K_XL/etc.)")
    ap.add_argument("--dst", type=Path, required=True, help="Output FlashUniQ GGUF path")
    ap.add_argument("--ggml-lib", type=Path, default=None, help="Path to libggml-base.dylib (auto-detected if omitted)")
    ap.add_argument("--threads", type=int, default=min(12, os.cpu_count() or 8), help="CPU worker threads")
    ap.add_argument("--inspect", action="store_true", help="Dry-run: print tensor plan without writing")
    ap.add_argument("--no-convert-q4", action="store_true", help="Preserve existing <=4.5-bit tensors (e.g. NVFP4/Q4_K); convert only Q8/Q6/Q5/FP")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite --dst if it exists")
    args = ap.parse_args()

    ggml_path = find_ggml_lib(args.ggml_lib)
    ggml_lib = c.CDLL(str(ggml_path))
    quant_q8 = ggml_lib.quantize_row_q8_0_ref
    quant_q8.argtypes = [c.c_void_p, c.c_void_p, c.c_int64]
    quant_q8.restype = None

    r = gguf.GGUFReader(args.src)
    plan = []
    counts = {"vq256": 0, "q8_0": 0, "copy": 0}
    src_b = {"vq256": 0, "q8_0": 0, "copy": 0}
    dst_b = {"vq256": 0, "q8_0": 0, "copy": 0}

    for t in sorted(r.tensors, key=lambda x: x.data_offset):
        act, tgt = decide_action(t, ggml_lib, convert_q4=not args.no_convert_q4)
        counts[act] += 1
        src_b[act] += int(t.n_bytes)
        width = int(t.shape[0])
        rows = int(t.n_elements) // width
        if act == "vq256":
            est = rows * (width // 256) * 136
        elif act == "q8_0":
            est = rows * (width // 32) * 34
        else:
            est = int(t.n_bytes)
        dst_b[act] += est
        plan.append((act, t.name, list(map(int, t.shape)), tgt, t))

    tot_src = sum(src_b.values()) / 1e9
    tot_dst = sum(dst_b.values()) / 1e9
    print(f"Source: {args.src.name} ({tot_src:.2f} GB, {len(plan)} tensors)")
    for k in ("vq256", "q8_0", "copy"):
        print(f"  {k:6s}: {counts[k]:4d} tensors | {src_b[k]/1e9:6.2f} GB -> {dst_b[k]/1e9:6.2f} GB")
    print(f"  TOTAL : {tot_src:.2f} GB -> ~{tot_dst:.2f} GB ({100*(tot_dst/tot_src-1):+.1f}%)")

    if args.inspect:
        print("\nSample tensor decisions:")
        seen = set()
        for act, nm, shape, tgt, src in plan:
            key = (act, nm.split(".")[0] if not nm.startswith("blk.") else "blk.*." + ".".join(nm.split(".")[2:]), src.tensor_type.name)
            if key not in seen:
                seen.add(key)
                print(f"  {act:6s} {nm:42s} shape={str(shape):20s} {src.tensor_type.name:6s} -> {tgt.name}")
        return

    if args.dst.exists() and not args.overwrite:
        print(f"Already exists: {args.dst} (pass --overwrite to replace)")
        return
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    if args.dst.exists():
        args.dst.unlink()

    enc_lib = load_encoder_lib()
    C256 = np.load(HERE / "C256.npy").astype(np.float32)
    grid256 = build_voronoi_grid(C256)
    t0 = time.monotonic()

    def deq_rows(src, deq, r0, n, width, row_src_bytes):
        if deq == "bf16":
            u16 = np.frombuffer(src.data, dtype=np.uint16).reshape(-1, width)
            return np.ascontiguousarray(bf16_to_f32(u16[r0 : r0 + n]))
        if deq == "f16":
            f16 = np.frombuffer(src.data, dtype=np.float16).reshape(-1, width)
            return np.ascontiguousarray(f16[r0 : r0 + n].astype(np.float32))
        if deq == "f32":
            f32 = np.frombuffer(src.data, dtype=np.float32).reshape(-1, width)
            return np.ascontiguousarray(f32[r0 : r0 + n])
        scratch = np.empty(n * width, dtype=np.float32)
        deq(src.data.ctypes.data + r0 * row_src_bytes, scratch.ctypes.data, n * width)
        return scratch

    def encode_vq256(src, pool):
        width = int(src.shape[0])
        rows = int(src.n_elements) // width
        row_src_bytes = int(src.n_bytes) // rows
        row_dst_bytes = (width // 256) * 136
        out = np.empty((rows, row_dst_bytes), dtype=np.uint8)
        base_dst = out.ctypes.data
        deq = make_dequant_fn(ggml_lib, src.tensor_type)
        step = max(32, 262144 // width)

        def worker(r0):
            n = min(step, rows - r0)
            scratch = deq_rows(src, deq, r0, n, width, row_src_bytes)
            enc_lib.encode_rows_vqlut256(
                scratch.ctypes.data, n, width, grid256.ctypes.data, base_dst + r0 * row_dst_bytes
            )

        list(pool.map(worker, range(0, rows, step)))
        return out

    def encode_q8(src, pool):
        width = int(src.shape[0])
        rows = int(src.n_elements) // width
        row_src_bytes = int(src.n_bytes) // rows
        row_dst_bytes = (width // 32) * 34
        out = np.empty((rows, row_dst_bytes), dtype=np.uint8)
        base_dst = out.ctypes.data
        deq = make_dequant_fn(ggml_lib, src.tensor_type)
        step = max(64, 524288 // width)

        def worker(r0):
            n = min(step, rows - r0)
            scratch = deq_rows(src, deq, r0, n, width, row_src_bytes)
            quant_q8(scratch.ctypes.data, base_dst + r0 * row_dst_bytes, n * width)

        list(pool.map(worker, range(0, rows, step)))
        return out

    first_ti_off = min(t.field.offset for t in r.tensors)
    prefix = bytearray(r.data[:first_ti_off])
    struct.pack_into("<Q", prefix, 8, len(plan))

    ti_buf = bytearray()
    off_positions = []
    for _act, nm, shape, ttype, _src in plan:
        nb = nm.encode("utf-8")
        ti_buf += struct.pack("<Q", len(nb)) + nb
        ti_buf += struct.pack("<I", len(shape))
        for d in shape:
            ti_buf += struct.pack("<Q", int(d))
        ti_buf += struct.pack("<I", int(ttype))
        off_positions.append(len(prefix) + len(ti_buf))
        ti_buf += struct.pack("<Q", 0)

    header = prefix + ti_buf
    align = r.alignment
    header += b"\x00" * ((-len(header)) % align)
    data_start = len(header)

    tmp = args.dst.with_suffix(".partial")
    if tmp.exists():
        tmp.unlink()

    n_done = 0
    with tmp.open("wb") as f, ThreadPoolExecutor(max_workers=args.threads) as pool:
        f.write(header)
        for idx, (act, nm, shape, ttype, src) in enumerate(plan):
            if act == "copy":
                raw = src.data
            elif act == "vq256":
                raw = encode_vq256(src, pool)
                n_done += 1
            elif act == "q8_0":
                raw = encode_q8(src, pool)
                n_done += 1
            else:
                raise ValueError(act)
            pad = (-f.tell()) % align
            if pad:
                f.write(b"\x00" * pad)
            struct.pack_into("<Q", header, off_positions[idx], f.tell() - data_start)
            f.write(memoryview(raw).cast("B"))
            if act != "copy" and (n_done <= 4 or n_done % 30 == 0):
                print(f"  [{time.monotonic()-t0:5.1f}s] {idx+1:3d}/{len(plan)} {act:6s} {nm}", flush=True)
        f.seek(0)
        f.write(header)

    tmp.replace(args.dst)
    orig_gb = args.src.stat().st_size / 1e9
    new_gb = args.dst.stat().st_size / 1e9
    print(f"DONE in {time.monotonic()-t0:.1f}s! {orig_gb:.2f} GB -> {new_gb:.2f} GB ({100*(new_gb/orig_gb-1):+.1f}%) -> {args.dst}")


if __name__ == "__main__":
    main()
