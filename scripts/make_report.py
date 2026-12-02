"""Turn results/*.json into the results section of README.md (between the RESULTS markers).

Runs anywhere, no GPU needed:  python scripts/make_report.py
"""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
NAMES = {"naive": "1. naive", "coalesced": "2. coalesced", "smem": "3. shared mem tiling",
         "regtile": "4. 2D register tiling", "cublas": "cuBLAS (torch.matmul)"}


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def sgemm_section(d):
    rows = d["results"]
    sizes = sorted({r["n"] for r in rows})
    big = max(sizes)
    out = [f"### SGEMM (fp32, square N x N)", "",
           f"GFLOP/s and % of cuBLAS at N = {big}:", "",
           "| kernel | ms | GFLOP/s | % of cuBLAS |", "|---|---:|---:|---:|"]
    for k in ["naive", "coalesced", "smem", "regtile", "cublas"]:
        r = next(r for r in rows if r["kernel"] == k and r["n"] == big)
        out.append(f"| {NAMES[k]} | {r['ms']:.2f} | {r['gflops']:.0f} | {r['pct_cublas']:.1f}% |")
    out += ["", "GFLOP/s at every size:", "",
            "| kernel | " + " | ".join(f"N={n}" for n in sizes) + " |",
            "|---|" + "---:|" * len(sizes)]
    for k in ["naive", "coalesced", "smem", "regtile", "cublas"]:
        vals = [next(r for r in rows if r["kernel"] == k and r["n"] == n) for n in sizes]
        out.append(f"| {NAMES[k]} | " + " | ".join(f"{v['gflops']:.0f} ({v['pct_cublas']:.0f}%)" for v in vals) + " |")
    return out


def softmax_section(d):
    out = ["### Fused scale + causal mask + softmax", "",
           "Causal: fused kernel vs eager `x * scale -> masked_fill -> softmax` (what the block runs).  ",
           "Plain: fused kernel vs one `torch.softmax` call, same work, so no fusion advantage.  ",
           "GB/s = one read + one write of the tensor / time (T4 peak is 320 GB/s).  ",
           "The win comes from fusion and skipping the masked half. On plain softmax the kernel only matches "
           "PyTorch up to 2048 columns and is slower on 4096-wide rows, where it falls back to the block-per-row "
           "path that reads each row twice.", "",
           "| shape (BH, S, S) | eager causal ms | fused causal ms | speedup | torch.softmax ms | fused plain ms | fused plain GB/s | speedup |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in d["results"]:
        c, p = r["causal"], r["plain"]
        shape = "x".join(map(str, r["shape"]))
        out.append(f"| {shape} | {c['eager_ms']:.3f} | {c['fused_ms']:.3f} | **{c['speedup']:.2f}x** | "
                   f"{p['torch_ms']:.3f} | {p['fused_ms']:.3f} | {p['fused_gbs']:.0f} | {p['speedup']:.2f}x |")
    return out


def block_section(d):
    c = d["config"]
    b, a = d["before"], d["after"]
    sm_keys = ("scale (mul)", "masked_fill", "softmax", "fused softmax (ours)")
    sm_before = sum(b["categories"].get(k, 0) for k in sm_keys)
    sm_after = sum(a["categories"].get(k, 0) for k in sm_keys)
    pct_before = 100 * sm_before / b["gpu_ms_per_forward"]
    gemm_pct = 100 * b["categories"].get("GEMM (cuBLAS)", 0) / b["gpu_ms_per_forward"]
    return ["### Transformer block, end to end", "",
            f"batch {c['batch']}, seq {c['seq']}, d_model {c['d_model']}, {c['n_heads']} heads, fp32 forward. "
            f"Profiles: [before](results/profile_before.md), [after](results/profile_after.md).", "",
            "| version | ms / forward | speedup |", "|---|---:|---:|",
            f"| eager PyTorch | {d['eager_ms']:.3f} | 1.00x |",
            f"| fused softmax | {d['fused_ms']:.3f} | **{d['speedup']:.2f}x** |", "",
            f"Max abs difference between the two outputs: {d['max_abs_err']:.1e}.", "",
            f"The fused kernel cuts the softmax path from {sm_before:.2f} ms to {sm_after:.2f} ms per forward "
            f"(scale + masked_fill + softmax was {pct_before:.0f}% of GPU time). The rest of the block is mostly "
            f"cuBLAS GEMMs ({gemm_pct:.0f}%), so the end to end gain is about {100 * (d['speedup'] - 1):.0f}%. "
            "The GEMM totals in the two profiler runs differ because the T4 changes clocks between runs, so I use "
            "the CUDA event timings above for the speedup, not the profiler totals."]


def ncu_section(d):
    out = ["### Nsight Compute", ""]
    if d is None:
        return out + ["Not run yet."]
    if d["status"] != "ok":
        return out + [f"Did not work on Colab: {d['message']}. "
                      "So the SGEMM analysis above relies on the CUDA event timings instead of hardware counters. "
                      "Raw output is in `results/ncu_sgemm.log`."]
    out += [f"ncu worked on Colab (`{d['ncu']}`, the counters were not blocked).",
            "SGEMM at N = 2048 (`bench/ncu_target.py`), full output in `results/ncu_sgemm.log`:", "",
            "| kernel | SM throughput % | memory throughput % | DRAM throughput % | regs / thread | achieved occupancy % |",
            "|---|---:|---:|---:|---:|---:|"]
    for k in ["naive", "coalesced", "smem", "regtile", "cublas"]:
        m = d["kernels"].get(k)
        if m:
            g = lambda key: m.get(key, "")  # noqa: E731
            out.append(f"| {NAMES[k]} | {g('sm_throughput_pct')} | {g('memory_throughput_pct')} | "
                       f"{g('dram_throughput_pct')} | {g('registers_per_thread')} | {g('achieved_occupancy_pct')} |")
    return out


def tests_line():
    p = RES / "pytest.xml"
    if not p.exists():
        return None
    root = ET.parse(p).getroot()
    s = root if root.tag == "testsuite" else root.find("testsuite")
    n, f, e, sk = (int(s.get(a, 0)) for a in ("tests", "failures", "errors", "skipped"))
    passed = n - f - e - sk
    return f"**Tests:** {passed}/{n} passed" + (f", {f} failed" if f else "") + (f", {e} errors" if e else "") \
        + (f", {sk} skipped" if sk else "") + " (`pytest tests/` on the same GPU)."


def main():
    sg, sm, blk, ncu = load("sgemm.json"), load("softmax.json"), load("block.json"), load("ncu_sgemm.json")
    env = next((d["env"] for d in (sg, sm, blk) if d), None)
    if env is None:
        raise SystemExit("no results in results/ yet")
    out = [f"All numbers from a **{env['gpu']}** on Google Colab, torch {env['torch']}, CUDA {env['cuda']}, "
           f"driver {env.get('driver')}, {env['date']}. Timing: CUDA events, 10 warmup runs, median of 50.", ""]
    t = tests_line()
    if t:
        out += [t, ""]
    for d, fn in ((sg, sgemm_section), (sm, softmax_section), (blk, block_section)):
        if d:
            out += fn(d) + [""]
    out += ncu_section(ncu)

    readme = ROOT / "README.md"
    text = readme.read_text()
    new = START + "\n" + "\n".join(out).strip() + "\n" + END
    text = re.sub(re.escape(START) + ".*?" + re.escape(END), lambda _: new, text, flags=re.S)
    readme.write_text(text)
    print("README.md updated")


if __name__ == "__main__":
    main()
