"""Sample GPU activity during inference and summarize throughput per batch."""

import subprocess
from contextlib import contextmanager


@contextmanager
def monitor_gpu(trace):
    with trace.open("w") as log:
        monitor = subprocess.Popen(
            ["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits", "--loop=1"], stdout=log,
        )
        try:
            yield
        finally:
            monitor.terminate()
            monitor.wait()


def gpu_metrics(trace, seconds, tokens):
    rows = [[float(value) for value in line.split(",")] for line in trace.splitlines() if line.strip()]
    if not rows:
        return dict(seconds=seconds, samples=0, output_tokens_per_second=tokens / seconds)
    util = [row[0] for row in rows]
    vram = [100 * used / total for _, used, total in rows]
    return dict(seconds=seconds, samples=len(rows), output_tokens_per_second=tokens / seconds,
                mean_gpu_pct=sum(util) / len(rows), peak_gpu_pct=max(util),
                peak_vram_pct=max(vram), mean_vram_pct=sum(vram) / len(rows),
                fraction_gpu_ge_99=sum(v >= 99 for v in util) / len(rows),
                fraction_gpu_eq_100=util.count(100) / len(rows),
                fraction_vram_ge_95=sum(v >= 95 for v in vram) / len(rows))
