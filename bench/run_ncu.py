"""Try Nsight Compute on the SGEMM kernels.

Colab may not expose the GPU performance counters (ERR_NVGPUCTRPERM). Whatever
happens is recorded in results/ncu_sgemm.json so the README can say so.

    python -m bench.run_ncu
"""

import csv
import glob
import io
import os
import shutil
import subprocess
import sys

from gpu_kernels import SGEMM_KERNELS

from .common import RESULTS, save_json

METRICS = {
    "Duration": "duration",
    "Compute (SM) Throughput": "sm_throughput_pct",
    "Memory Throughput": "memory_throughput_pct",
    "DRAM Throughput": "dram_throughput_pct",
    "Registers Per Thread": "registers_per_thread",
    "Theoretical Occupancy": "theoretical_occupancy_pct",
    "Achieved Occupancy": "achieved_occupancy_pct",
}


def find_ncu():
    candidates = [shutil.which("ncu"), "/usr/local/cuda/bin/ncu"]
    candidates += sorted(glob.glob("/opt/nvidia/nsight-compute/*/ncu"), reverse=True)
    candidates += sorted(glob.glob("/usr/local/cuda*/bin/ncu"), reverse=True)
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return None


def label(kernel_name):
    for k in SGEMM_KERNELS:
        if f"sgemm_{k}" in kernel_name:
            return k
    return "cublas"


def parse(stdout):
    lines = [l for l in stdout.splitlines() if l.startswith('"')]
    kernels = {}
    for row in csv.DictReader(io.StringIO("\n".join(lines))):
        name, metric = row.get("Kernel Name", ""), row.get("Metric Name", "")
        if metric not in METRICS:
            continue
        k = kernels.setdefault(label(name), {"kernel_name": name[:120]})
        value = row.get("Metric Value", "").replace(",", "")
        try:
            value = float(value)
        except ValueError:
            pass
        key = METRICS[metric]
        if metric == "Duration":
            key = f"duration_{row.get('Metric Unit', '').strip() or 'unit'}"
        k[key] = value
    return kernels


def main():
    ncu = find_ncu()
    log = RESULTS / "ncu_sgemm.log"
    RESULTS.mkdir(parents=True, exist_ok=True)
    if ncu is None:
        save_json("ncu_sgemm.json", {"status": "not_found", "message": "ncu binary not found on this machine"})
        return

    cmd = [ncu, "--target-processes", "all", "--kernel-name", "regex:gemm",
           "--section", "SpeedOfLight", "--section", "Occupancy", "--section", "LaunchStats",
           "--csv", "--page", "details", sys.executable, "-m", "bench.ncu_target"]
    print(" ".join(cmd))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        out = proc.stdout + "\n" + proc.stderr
        code = proc.returncode
    except subprocess.TimeoutExpired as e:
        out, code = f"timed out after {e.timeout}s", -1
    log.write_text(out)

    kernels = parse(out)
    if "ERR_NVGPUCTRPERM" in out:
        status, msg = "blocked", "ncu ran but the GPU performance counters are blocked (ERR_NVGPUCTRPERM)"
    elif kernels:
        status, msg = "ok", f"profiled {len(kernels)} kernels"
    else:
        status, msg = "failed", f"ncu exited with code {code} and no metrics; see {log}"
    print(msg)
    save_json("ncu_sgemm.json", {"status": status, "ncu": ncu, "message": msg, "kernels": kernels})


if __name__ == "__main__":
    main()
