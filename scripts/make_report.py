"""Turn results/*.json into the results section of README.md (between the RESULTS markers).

results/*.json is the first T4 run and stays as it is. results/run2/ is the second run
(SGEMM 5, torch.compile and Triton comparison); its numbers are added next to the first
run's instead of replacing them.

Runs anywhere, no GPU needed:  python scripts/make_report.py
"""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
RUN2 = RES / "run2"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
NAMES = {"naive": "1. naive", "coalesced": "2. coalesced", "smem": "3. shared mem tiling",
         "regtile": "4. 2D register tiling", "warptile": "5. float4 + warp tiling + double buffering",
         "cublas": "cuBLAS (torch.matmul)"}
FIRST_RUN = ["naive", "coalesced", "smem", "regtile"]


def load(name, folder=RES):
    p = folder / name
    return json.loads(p.read_text()) if p.exists() else None


def find(rows, kernel, n):
    return next((r for r in rows if r["kernel"] == kernel and r["n"] == n), None)


def sgemm_section(d, d2=None):
    rows = d["results"]
    rows2 = d2["results"] if d2 else []
    sizes = sorted({r["n"] for r in rows})
    big = max(sizes)
    # first run rows, then SGEMM 5 from run 2 (its % is against cuBLAS from run 2), then cuBLAS
    table = [(k, rows) for k in FIRST_RUN] + ([("warptile", rows2)] if find(rows2, "warptile", big) else []) \
        + [("cublas", rows)]
    out = [f"### SGEMM (fp32, square N x N)", "",
           f"GFLOP/s and % of cuBLAS at N = {big}:", "",
           "| kernel | ms | GFLOP/s | % of cuBLAS |", "|---|---:|---:|---:|"]
    for k, src in table:
        r = find(src, k, big)
        name = f"**{NAMES[k]}**" if src is rows2 else NAMES[k]
        out.append(f"| {name} | {r['ms']:.2f} | {r['gflops']:.0f} | {r['pct_cublas']:.1f}% |")
    out += ["", "GFLOP/s at every size:", "",
            "| kernel | " + " | ".join(f"N={n}" for n in sizes) + " |",
            "|---|" + "---:|" * len(sizes)]
    for k, src in table:
        vals = [find(src, k, n) for n in sizes]
        cells = [f"{v['gflops']:.0f} ({v['pct_cublas']:.0f}%)" if v else "" for v in vals]
        name = f"**{NAMES[k]}**" if src is rows2 else NAMES[k]
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    if rows2 and find(rows2, "warptile", big):
        cb2, rt2 = find(rows2, "cublas", big), find(rows2, "regtile", big)
        cb1, rt1 = find(rows, "cublas", big), find(rows, "regtile", big)
        out += ["", f"Row 5 is from a second run ({d2['env']['date']}, `results/run2/`). Its % is against cuBLAS "
                f"from that same run, which took {cb2['ms']:.2f} ms at N={big} (first run: {cb1['ms']:.2f} ms). "
                f"Kernel 4 got {rt2['pct_cublas']:.1f}% of cuBLAS at N={big} in that run vs "
                f"{rt1['pct_cublas']:.1f}% in the first, so the two runs are comparable. "
                f"All of run 2's numbers are in `results/run2/sgemm.json`."]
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


def short_kernel(name):
    """'void ns::foo_kernel<16>(float const*, ...)' -> 'foo_kernel'"""
    name = name.replace("(anonymous namespace)", "anon")
    if name.startswith("void "):
        name = name[5:]
    name = name.split("(")[0].split("<")[0].strip()
    return name.split("::")[-1]


def compare_section(d):
    r = d["results"]
    shape = "x".join(map(str, d["shape"]))
    labels = {"eager": "eager PyTorch (mul, masked_fill, softmax)", "compile": "torch.compile (Inductor, Triton)",
              "triton": "Triton, hand written", "cuda": "fused CUDA kernel (ours)"}
    out = [f"### Fused softmax vs torch.compile vs Triton ({shape}, the block's shape)", "",
           f"All four compute the same causal scale + mask + softmax. These numbers are from the second run "
           f"({d['env']['date']}, `results/run2/softmax_compare.json`).", "",
           "| version | ms | GB/s | vs eager | CUDA kernel is faster by | GPU kernels launched |",
           "|---|---:|---:|---:|---:|---|"]
    for k in ("eager", "compile", "triton", "cuda"):
        v = r[k]
        ours = v["ms"] / r["cuda"]["ms"]
        kern = ", ".join(f"`{short_kernel(n)}`" for n in v["kernels"])
        out.append(f"| {labels[k]} | {v['ms']:.3f} | {v['gbs']:.0f} | {v['speedup_vs_eager']:.2f}x | "
                   f"{ours:.2f}x | {kern} |")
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


def ncu_row(k, m, bold=False):
    g = lambda key: m.get(key, "")  # noqa: E731
    name = f"**{NAMES[k]}**" if bold else NAMES[k]
    return (f"| {name} | {g('sm_throughput_pct')} | {g('memory_throughput_pct')} | "
            f"{g('dram_throughput_pct')} | {g('registers_per_thread')} | {g('achieved_occupancy_pct')} |")


def ncu_section(d, d2=None):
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
    new = d2["kernels"].get("warptile") if d2 and d2.get("status") == "ok" else None
    for k in FIRST_RUN:
        if d["kernels"].get(k):
            out.append(ncu_row(k, d["kernels"][k]))
    if new:
        out.append(ncu_row("warptile", new, bold=True))
    if d["kernels"].get("cublas"):
        out.append(ncu_row("cublas", d["kernels"]["cublas"]))
    if new:
        cb2 = d2["kernels"].get("cublas", {})
        out += ["", "Row 5 is from the second run (`results/run2/ncu_sgemm.json`, full output in "
                f"`results/run2/ncu_sgemm.log`). cuBLAS in that run: {cb2.get('sm_throughput_pct', '?')}% SM "
                f"throughput, {cb2.get('achieved_occupancy_pct', '?')}% achieved occupancy."]
    return out


def tests_line():
    p = RUN2 / "pytest.xml"
    if not p.exists():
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
    sg2, cmp2, ncu2 = load("sgemm.json", RUN2), load("softmax_compare.json", RUN2), load("ncu_sgemm.json", RUN2)
    env = next((d["env"] for d in (sg, sm, blk) if d), None)
    if env is None:
        raise SystemExit("no results in results/ yet")
    out = [f"All numbers from a **{env['gpu']}** on Google Colab, torch {env['torch']}, CUDA {env['cuda']}, "
           f"driver {env.get('driver')}, {env['date']}. Timing: CUDA events, 10 warmup runs, median of 50."]
    env2 = next((d["env"] for d in (sg2, cmp2) if d), None)
    if env2:
        out += [f"Rows in **bold** and the torch.compile / Triton table come from a second run on a "
                f"**{env2['gpu']}**, torch {env2['torch']}, CUDA {env2['cuda']}, {env2['date']} "
                "(`results/run2/`, which also has a full re-run of everything else)."]
    out.append("")
    t = tests_line()
    if t:
        out += [t, ""]
    if sg:
        out += sgemm_section(sg, sg2) + [""]
    if sm:
        out += softmax_section(sm) + [""]
    if cmp2:
        out += compare_section(cmp2) + [""]
    if blk:
        out += block_section(blk) + [""]
    out += ncu_section(ncu, ncu2)

    readme = ROOT / "README.md"
    text = readme.read_text()
    new = START + "\n" + "\n".join(out).strip() + "\n" + END
    text = re.sub(re.escape(START) + ".*?" + re.escape(END), lambda _: new, text, flags=re.S)
    readme.write_text(text)
    print("README.md updated")


if __name__ == "__main__":
    main()
