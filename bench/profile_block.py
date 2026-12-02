"""Profile the transformer block before and after swapping in the fused softmax.

Writes results/profile_before.md, results/profile_after.md and results/block.json.

    python -m bench.profile_block
"""

import re
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

from gpu_kernels.model import Block

from .common import RESULTS, env_info, save_json, time_ms

CFG = dict(batch=8, seq=512, d_model=512, n_heads=8)
PROFILE_ITERS = 10

# kernel name regex -> bucket. First match wins, so order matters.
CATEGORIES = [
    ("fused softmax (ours)", r"fused_softmax"),
    ("GEMM (cuBLAS)", r"gemm|cutlass|xmma"),
    ("softmax", r"softmax|SoftMax"),
    ("masked_fill", r"masked_fill"),
    ("scale (mul)", r"Mul"),
    ("LayerNorm", r"layer_norm|LayerNorm"),
    ("GELU", r"[Gg]elu"),
    ("add (residual / bias)", r"[Aa]dd"),
    ("copy / layout", r"[Cc]opy|cat_|Memcpy|Memset"),
]
SOFTMAX_PATH = {"fused softmax (ours)", "softmax", "masked_fill", "scale (mul)"}


def category(name):
    for label, pattern in CATEGORIES:
        if re.search(pattern, name):
            return label
    return "other"


def gpu_kernels(prof):
    """(name, total_us, calls) for every GPU kernel / memcpy the profiler saw."""
    rows = []
    for e in prof.key_averages():
        if "CUDA" not in str(e.device_type):
            continue
        t = getattr(e, "self_device_time_total", None)
        if t is None:
            t = e.self_cuda_time_total
        if t > 0:
            rows.append((e.key, t, e.count))
    return sorted(rows, key=lambda r: -r[1])


def run_profile(model, x):
    with torch.no_grad():
        for _ in range(5):
            model(x)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(PROFILE_ITERS):
                model(x)
            torch.cuda.synchronize()
    kernels = gpu_kernels(prof)
    by_cat = defaultdict(float)
    for name, t, _ in kernels:
        by_cat[category(name)] += t
    total = sum(t for _, t, _ in kernels)
    per_fwd = lambda us: us / PROFILE_ITERS / 1000  # noqa: E731  (us over all iters -> ms per forward)
    return {
        "gpu_ms_per_forward": per_fwd(total),
        "categories": {k: per_fwd(v) for k, v in sorted(by_cat.items(), key=lambda kv: -kv[1])},
        "kernels": [
            {"name": n, "category": category(n), "ms_per_forward": per_fwd(t), "pct": 100 * t / total,
             "calls_per_forward": c / PROFILE_ITERS}
            for n, t, c in kernels
        ],
    }


def short(name, n=90):
    name = name.replace("|", "\\|")
    return name if len(name) <= n else name[: n - 3] + "..."


def md_report(title, env, prof, extra=""):
    total = prof["gpu_ms_per_forward"]
    lines = [
        f"# {title}",
        "",
        f"GPU: **{env['gpu']}**, torch {env['torch']}, CUDA {env['cuda']}",
        "",
        f"Block: batch {CFG['batch']}, seq {CFG['seq']}, d_model {CFG['d_model']}, "
        f"{CFG['n_heads']} heads, fp32, forward only (no_grad). "
        f"Profiled {PROFILE_ITERS} forwards with torch.profiler; times below are per forward.",
        "",
        f"Total GPU kernel time per forward: **{total:.3f} ms**",
        "",
    ]
    if extra:
        lines += [extra, ""]
    lines += ["## GPU time by op type", "", "| op type | ms / fwd | % of GPU time |", "|---|---:|---:|"]
    for k, v in prof["categories"].items():
        lines.append(f"| {k} | {v:.3f} | {100 * v / total:.1f}% |")
    lines += ["", "## Top kernels by GPU time", "",
              "| # | kernel | op type | calls / fwd | ms / fwd | % |", "|---:|---|---|---:|---:|---:|"]
    for i, k in enumerate(prof["kernels"][:15], 1):
        lines.append(f"| {i} | `{short(k['name'])}` | {k['category']} | {k['calls_per_forward']:.0f} | "
                     f"{k['ms_per_forward']:.3f} | {k['pct']:.1f}% |")
    return "\n".join(lines) + "\n"


def main():
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    env = env_info()
    RESULTS.mkdir(parents=True, exist_ok=True)

    model = Block(CFG["d_model"], CFG["n_heads"]).cuda().eval()
    x = torch.randn(CFG["batch"], CFG["seq"], CFG["d_model"], device="cuda")

    # before: plain PyTorch
    model.use_fused_softmax = False
    before = run_profile(model, x)
    with torch.no_grad():
        ref = model(x)
        before_ms = time_ms(lambda: model(x))

    sm = sum(v for k, v in before["categories"].items() if k in SOFTMAX_PATH)
    ln = before["categories"].get("LayerNorm", 0.0)
    target = "softmax" if sm >= ln else "LayerNorm"
    decision = (
        f"**Which kernel to fuse:** the attention softmax path (scale + masked_fill + softmax) takes "
        f"{sm:.3f} ms per forward ({100 * sm / before['gpu_ms_per_forward']:.1f}%), LayerNorm takes "
        f"{ln:.3f} ms ({100 * ln / before['gpu_ms_per_forward']:.1f}%). "
        f"So the fused kernel to write is **{target}**."
    )
    (RESULTS / "profile_before.md").write_text(md_report("Profile before (eager PyTorch)", env, before, decision))
    print("wrote results/profile_before.md")

    # after: same weights, fused scale + mask + softmax kernel
    model.use_fused_softmax = True
    after = run_profile(model, x)
    with torch.no_grad():
        out = model(x)
        after_ms = time_ms(lambda: model(x))
    max_err = (out - ref).abs().max().item()
    speedup = before_ms / after_ms

    comp = [
        "## End to end",
        "",
        "Wall time of one forward, CUDA events, median of 50 runs after warmup.",
        "",
        "| version | ms / forward | speedup |",
        "|---|---:|---:|",
        f"| eager PyTorch | {before_ms:.3f} | 1.00x |",
        f"| fused softmax | {after_ms:.3f} | **{speedup:.2f}x** |",
        "",
        f"Max abs difference vs eager output: {max_err:.2e}",
        "",
        "## Softmax path, before vs after",
        "",
        "| | ms / fwd |",
        "|---|---:|",
        f"| before: scale + masked_fill + softmax | {sm:.3f} |",
        f"| after: fused kernel | {after['categories'].get('fused softmax (ours)', 0.0):.3f} |",
    ]
    (RESULTS / "profile_after.md").write_text(
        md_report("Profile after (fused softmax swapped in)", env, after, "\n".join(comp))
    )
    print("wrote results/profile_after.md")

    save_json("block.json", {
        "env": env,
        "config": CFG,
        "fused_target": target,
        "eager_ms": before_ms,
        "fused_ms": after_ms,
        "speedup": speedup,
        "max_abs_err": max_err,
        "before": {k: before[k] for k in ("gpu_ms_per_forward", "categories")},
        "after": {k: after[k] for k in ("gpu_ms_per_forward", "categories")},
    })
    print(f"eager {before_ms:.3f} ms, fused {after_ms:.3f} ms, speedup {speedup:.2f}x, max err {max_err:.1e}")


if __name__ == "__main__":
    main()
