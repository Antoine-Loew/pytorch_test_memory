#!/usr/bin/env python3
"""
Measure peak memory + wall time of InMemoryDataset.to_on_disk_dataset().

Usage:
    # 1. build the source dataset once (writes to --root)
    python bench_to_on_disk.py --build

    # 2. measure, once per git checkout you want to compare
    git checkout master
    python bench_to_on_disk.py --measure --label master

    git checkout my-fix-branch
    python bench_to_on_disk.py --measure --label generator

Peak RSS is sampled from /proc/self/statm on a background thread, so the
number reported covers ONLY the conversion, not dataset construction or
the initial torch.load.
"""
import argparse
import inspect
import os
import os.path as osp
import shutil
import threading
import time

import torch

from torch_geometric.data import Data, InMemoryDataset

PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")


def rss_bytes() -> int:
    """Current resident set size. Linux only."""
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * PAGE_SIZE


class PeakSampler:
    """Samples RSS on a thread so we capture the peak of one code region."""

    def __init__(self, interval: float = 0.01):
        self.interval = interval
        self.peak = 0
        self.baseline = 0
        self._stop = threading.Event()
        self._thread = None

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, rss_bytes())
            self._stop.wait(self.interval)

    def __enter__(self):
        self.baseline = rss_bytes()
        self.peak = self.baseline
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, rss_bytes())

    @property
    def delta(self) -> int:
        return self.peak - self.baseline


class SyntheticDataset(InMemoryDataset):
    """Small homogeneous graphs, enough of them for overhead to show up."""

    def __init__(self, root, num_graphs=5000, num_nodes=20, num_feats=16):
        self._num_graphs = num_graphs
        self._num_nodes = num_nodes
        self._num_feats = num_feats
        super().__init__(root)
        self.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return "data.pt"

    def download(self):
        pass

    def process(self):
        g = torch.Generator().manual_seed(0)
        data_list = []
        for _ in range(self._num_graphs):
            n = 15  # petite molécule
            data_list.append(Data(
                pos=torch.randn(n, 3, generator=g),
                atomic_numbers=torch.randint(1, 20, (n,), generator=g),
                forces=torch.randn(n, 3, generator=g),
                energy=torch.randn(1, generator=g),
                cell=torch.randn(3, 3, generator=g),
                stress=torch.randn(6, generator=g),
                edge_index=torch.randint(0, n, (2, n * 8), generator=g),
                shifts=torch.randn(n * 8, 3, generator=g),
            ))
        self.save(data_list, self.processed_paths[0])


def detect_variant() -> str:
    """Report which implementation is actually installed, so you can't
    accidentally benchmark the same code twice."""
    src = inspect.getsource(InMemoryDataset.to_on_disk_dataset)
    if "_iter = [" in src:
        return "list (upstream)"
    if "_iter = (" in src:
        return "generator (patched)"
    return "unknown"


def verify(src_dataset, on_disk_dataset, num_samples=200) -> None:
    """Cheap correctness check: same length, same tensors on a sample."""
    assert len(src_dataset) == len(on_disk_dataset), (
        f"length mismatch: {len(src_dataset)} vs {len(on_disk_dataset)}")
    step = max(1, len(src_dataset) // num_samples)
    for i in range(0, len(src_dataset), step):
        a, b = src_dataset[i], on_disk_dataset[i]
        assert set(a.keys()) == set(b.keys()), f"key mismatch at {i}"
        for key in a.keys():
            va, vb = a[key], b[key]
            if isinstance(va, torch.Tensor):
                assert torch.equal(va, vb), f"tensor mismatch at {i}, key={key}"
            else:
                assert va == vb, f"value mismatch at {i}, key={key}"
    print(f"  correctness: OK ({len(range(0, len(src_dataset), step))} sampled)")


def mb(x: int) -> str:
    return f"{x / 1024 ** 2:8.1f} MB"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="./tmp/pyg_bench")
    p.add_argument("--num-graphs", type=int, default=5000)
    p.add_argument("--num-nodes", type=int, default=20)
    p.add_argument("--num-feats", type=int, default=16)
    p.add_argument("--build", action="store_true",
                   help="build the source dataset and exit")
    p.add_argument("--measure", action="store_true",
                   help="run and measure the conversion")
    p.add_argument("--label", default="run")
    p.add_argument("--no-verify", action="store_true")
    args = p.parse_args()

    if not (args.build or args.measure):
        p.error("pass --build or --measure")

    torch.set_num_threads(1)  # just to be safe
    src_root = osp.join(args.root, "src")
    if args.build:
        shutil.rmtree(args.root, ignore_errors=True)
        t0 = time.perf_counter()
        ds = SyntheticDataset(src_root, args.num_graphs, args.num_nodes,
                              args.num_feats)
        print(f"built {len(ds)} graphs in {time.perf_counter() - t0:.1f}s "
              f"-> {src_root}")
        return

    # --- measure -------------------------------------------------------
    out_root = osp.join(args.root, f"on_disk_{args.label}")
    shutil.rmtree(out_root, ignore_errors=True)  # force process() to rerun

    ds = SyntheticDataset(src_root, args.num_graphs, args.num_nodes,
                          args.num_feats)

    print(f"\nlabel:      {args.label}")
    print(f"variant:    {detect_variant()}")
    print(f"graphs:     {len(ds)}")
    print(f"rss loaded: {mb(rss_bytes())}")

    t0 = time.perf_counter()
    with PeakSampler() as sampler:
        on_disk = ds.to_on_disk_dataset(root=out_root, log=False)
    elapsed = time.perf_counter() - t0

    print(f"  baseline: {mb(sampler.baseline)}")
    print(f"  peak:     {mb(sampler.peak)}")
    print(f"  delta (used memory):    {mb(sampler.delta)}")
    print(f"  time:     {elapsed:.1f}s")

    cache = getattr(ds, "_data_list", None)
    cached = sum(x is not None for x in cache) if cache else 0
    print(f"  _data_list cached entries: {cached}")

    if not args.no_verify:
        verify(ds, on_disk, num_samples=200)


if __name__ == "__main__":
    main()
