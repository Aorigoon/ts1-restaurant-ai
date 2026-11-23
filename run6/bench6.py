#!/usr/bin/env python3
"""TS1 run-6 CPU timing bench: train.py vs train6.py, same batch.

CPU ONLY — no CUDA, no Kaggle. Run from ~/workspace/restaurant-ai:
    .venv/bin/python run6/bench6.py train
    .venv/bin/python run6/bench6.py train6

Measures (same synthetic batch for both models):
  * forward @512, batch 1: mean over 10 timed iters after 3 warmup
  * full training step @512, batch 2: mean over 5 timed steps after
    2 warmup (forward + FCOS loss + backward + AdamW step)
  * peak RSS of the process (resource.getrusage)

Run one model per process so peak RSS is per-model.
"""
import importlib
import resource
import statistics
import sys
import time

import torch

sys.path.insert(0, "/home/hatch/workspace/restaurant-ai")

torch.set_num_threads(4)


def make_batch():
    """Fixed synthetic batch: 2 images + targets incl. a distant table."""
    torch.manual_seed(7)
    images = torch.rand(2, 3, 512, 512)
    targets = [
        {"boxes": torch.tensor([[100.0, 100.0, 300.0, 250.0],
                                [192.0, 143.5, 208.0, 156.5],
                                [50.0, 300.0, 90.0, 380.0]]),
         "labels": torch.tensor([2, 2, 0])},
        {"boxes": torch.tensor([[200.0, 200.0, 260.0, 240.0],
                                [400.0, 100.0, 430.0, 130.0]]),
         "labels": torch.tensor([1, 2])},
    ]
    return images, targets


def bench_forward(mod, model):
    x = torch.rand(1, 3, 512, 512)
    model.eval()
    with torch.no_grad():
        for _ in range(3):  # warmup
            model(x)
        times = []
        for _ in range(10):
            t0 = time.perf_counter()
            model(x)
            times.append(time.perf_counter() - t0)
    return statistics.mean(times), statistics.median(times)


def bench_step(mod, model, images, targets):
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4,
                            weight_decay=1e-4)
    model.train()

    def step():
        opt.zero_grad(set_to_none=True)
        cls_out, reg_out, ctr_out = model(images)
        loss, _, _, _ = mod.fcos_loss(cls_out, reg_out, ctr_out,
                                      targets, model, 512)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return float(loss.detach())

    for _ in range(2):  # warmup
        step()
    times, losses = [], []
    for _ in range(5):
        t0 = time.perf_counter()
        losses.append(step())
        times.append(time.perf_counter() - t0)
    return statistics.mean(times), statistics.median(times), losses


def main():
    name = sys.argv[1]
    mod = importlib.import_module(name)
    torch.manual_seed(42)
    model = mod.TableDetector(num_classes=3, fpn_width=128)
    n = sum(p.numel() for p in model.parameters())
    images, targets = make_batch()

    f_mean, f_med = bench_forward(mod, model)
    print(f"[{name}] params {n:,}")
    print(f"[{name}] forward @512 batch 1: mean {f_mean * 1000:.1f} ms, "
          f"median {f_med * 1000:.1f} ms (10 iters, 3 warmup)")
    s_mean, s_med, losses = bench_step(mod, model, images, targets)
    print(f"[{name}] train step @512 batch 2: mean {s_mean:.2f} s, "
          f"median {s_med:.2f} s (5 iters, 2 warmup)")
    print(f"[{name}] step losses: {[round(l, 4) for l in losses]}")
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[{name}] peak RSS: {peak_mb:.0f} MB")


if __name__ == "__main__":
    main()
