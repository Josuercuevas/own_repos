"""Time of one batched symmetric eigendecomposition (torch.linalg.eigh) on a device, for the batch
sizes and dimensions of the IPOP-CMA-ES-GPU study, next to one batched matrix product of the same
shape (the other dense O(n^3) step of an iteration). Writes <out>/eigh.jsonl."""
import argparse
import json
import time
from pathlib import Path

import torch


def timed(fn, device, reps):
    fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - t) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dims", default="10,30,32,33,50,100")
    ap.add_argument("--batches", default="1,4,16,30,64,128")
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    dev = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev)
    with (out / "eigh.jsonl").open("w") as fh:
        for n in map(int, a.dims.split(",")):
            for R in map(int, a.batches.split(",")):
                A = torch.randn(R, n, n, device=dev, dtype=torch.float64)
                C = A @ A.transpose(1, 2) / n + torch.eye(n, device=dev, dtype=torch.float64)
                t_eigh = timed(lambda: torch.linalg.eigh(C), dev, a.reps)
                t_mm = timed(lambda: torch.bmm(C, C), dev, a.reps)
                row = {"device": name, "torch": torch.__version__, "dim": n, "batch": R,
                       "eigh_ms": 1e3 * t_eigh, "eigh_ms_per_matrix": 1e3 * t_eigh / R, "bmm_ms": 1e3 * t_mm}
                fh.write(json.dumps(row) + "\n")
                print(f"  n={n:4d} R={R:4d}: eigh {row['eigh_ms']:8.3f} ms ({row['eigh_ms_per_matrix']:.3f}/matrix), "
                      f"bmm {row['bmm_ms']:.3f} ms", flush=True)


if __name__ == "__main__":
    main()
