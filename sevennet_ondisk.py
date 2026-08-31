#!/usr/bin/env python3
"""
Attribute the memory cost of to_on_disk_dataset on SevenNet data.

Four variants, so you can separate the two effects:

    upstream   stock PyG                       (list, keeps data_info)
    generator  your PyG patch                  (lazy, keeps data_info)
    dropinfo   upstream + honour drop_info     (list, drops data_info)
    both       generator + drop_info           (lazy, drops data_info)

Reports peak RSS during conversion AND the resulting sqlite.db size.
The DB size is deterministic - no run-to-run noise - so it is the more
convincing number for a bug report.

Usage:
    python sevennet_ondisk_experiment.py --build --num-structures 5000 --num-atoms 60
    for v in upstream generator dropinfo both; do
        python sevennet_ondisk_experiment.py --measure --variant $v
    done
"""
import argparse
import os
import os.path as osp
import shutil
import threading
import time
import types
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
from ase import Atoms
from ase.io import write as ase_write
from torch import Tensor
from tqdm import tqdm

import torch_geometric
from torch_geometric.data import Data

PAGE = os.sysconf("SC_PAGE_SIZE")


def rss() -> int:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * PAGE


class PeakSampler:
    def __init__(self, interval=0.01):
        self.interval, self.peak, self.baseline = interval, 0, 0
        self._stop, self._t = threading.Event(), None

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, rss())
            self._stop.wait(self.interval)

    def __enter__(self):
        self.baseline = self.peak = rss()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, rss())

    @property
    def delta(self):
        return self.peak - self.baseline


# --------------------------------------------------------------------------
# extxyz generation
# --------------------------------------------------------------------------

def build_xyz(path: str, n_structures: int, n_atoms: int, seed: int = 0) -> None:
    """Random periodic structures with realistic per-frame info metadata.

    The info dict is what ends up in data_info. Keep it representative of
    a real extxyz: provenance strings, tags, a few scalars.
    """
    rng = np.random.default_rng(seed)
    a = (n_atoms / 0.03) ** (1 / 3)  # rough density
    frames = []
    for i in range(n_structures):
        atoms = Atoms(
            numbers=rng.integers(1, 30, n_atoms),
            positions=rng.random((n_atoms, 3)) * a,
            cell=np.eye(3) * a,
            pbc=True,
        )
        atoms.info.update({
            "config_type": f"md_{i % 7}",
            "source_file": f"/scratch/runs/batch_{i // 500}/OUTCAR_{i}",
            "functional": "PBE",
            "temperature_K": 300.0 + (i % 5) * 100,
            "step": i,
        })
        atoms.arrays["forces"] = rng.normal(0, 0.5, (n_atoms, 3))
        atoms.info["energy"] = float(rng.normal(-5 * n_atoms, 1.0))
        frames.append(atoms)
    ase_write(path, frames, format="extxyz")


# --------------------------------------------------------------------------
# to_on_disk_dataset variants
# --------------------------------------------------------------------------

def make_to_on_disk(lazy: bool, drop_info: bool) -> Callable:
    """Build a to_on_disk_dataset with the two knobs under test."""

    def _to_on_disk(self, root=None, backend="sqlite", log=True):
        if root is None and (self.root is None or not osp.exists(self.root)):
            raise ValueError("pass root")
        root = root or osp.join(self.root, "on_disk")

        src = self
        ref = src.get(0)
        if drop_info:
            ref = ref.clone()
            ref.pop("data_info", None)
        if not isinstance(ref, Data):
            raise NotImplementedError("homogeneous graphs only")

        schema: Dict[str, Any] = {}
        for key, value in ref.to_dict().items():
            if isinstance(value, (int, float, str)):
                schema[key] = value.__class__
            elif isinstance(value, Tensor) and value.dim() == 0:
                schema[key] = dict(dtype=value.dtype, size=(-1,))
            elif isinstance(value, Tensor):
                size = list(value.size())
                size[ref.__cat_dim__(key, value)] = -1
                schema[key] = dict(dtype=value.dtype, size=tuple(size))
            else:
                schema[key] = object

        class OnDiskDataset(torch_geometric.data.OnDiskDataset):
            def __init__(self, root, transform=None):
                super().__init__(root=root, transform=transform,
                                 backend=backend, schema=schema)

            def process(self):
                def _gen():
                    for i in src.indices():
                        d = src.get(i)
                        if drop_info:
                            d.pop("data_info", None)
                        yield d

                _iter = _gen() if lazy else list(_gen())
                if log:
                    _iter = tqdm(_iter, total=len(src), desc="converting")

                data_list: List[Data] = []
                for data in _iter:
                    data_list.append(data)
                    if len(data_list) == 1000:
                        self.extend(data_list)
                        data_list = []
                if data_list:
                    self.extend(data_list)

            def serialize(self, data): return data.to_dict()
            def deserialize(self, data): return Data.from_dict(data)

        return OnDiskDataset(root, transform=src.transform)

    return _to_on_disk


VARIANTS = {
    "upstream":  dict(lazy=False, drop_info=False),
    "generator": dict(lazy=True,  drop_info=False),
    "dropinfo":  dict(lazy=False, drop_info=True),
    "both":      dict(lazy=True,  drop_info=True),
}


def mb(x): return f"{x / 1024 ** 2:8.1f} MB"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="./tmp/sevennet_exp")
    p.add_argument("--num-structures", type=int, default=5000)
    p.add_argument("--num-atoms", type=int, default=60)
    p.add_argument("--cutoff", type=float, default=5.0)
    p.add_argument("--build", action="store_true")
    p.add_argument("--measure", action="store_true")
    p.add_argument("--variant", choices=list(VARIANTS), default="upstream")
    args = p.parse_args()

    if not (args.build or args.measure):
        p.error("pass --build or --measure")

    from sevenn.train.graph_dataset import SevenNetGraphDataset

    torch.set_num_threads(1)
    xyz = osp.join(args.root, "data.extxyz")

    if args.build:
        shutil.rmtree(args.root, ignore_errors=True)
        os.makedirs(args.root, exist_ok=True)
        t0 = time.perf_counter()
        build_xyz(xyz, args.num_structures, args.num_atoms)
        print(f"wrote {xyz} "
              f"({osp.getsize(xyz) / 1024**2:.1f} MB) in "
              f"{time.perf_counter() - t0:.1f}s")
        t0 = time.perf_counter()
        ds = SevenNetGraphDataset(cutoff=args.cutoff, root=args.root,
                                  files=[xyz], processed_name="train.pt")
        pt = osp.join(args.root, "sevenn_data", "train.pt")
        print(f"built {len(ds)} graphs in {time.perf_counter() - t0:.1f}s")
        print(f"train.pt: {osp.getsize(pt) / 1024**2:.1f} MB")
        d0 = ds.get(0)
        print(f"keys: {sorted(d0.keys())}")
        print(f"data_info present via get(): {'data_info' in d0}")
        print(f"data_info present via [0]:   {'data_info' in ds[0]}")
        print(f"data_info contents: {d0.get('data_info')}")
        return

    out = osp.join(args.root, f"on_disk_{args.variant}")
    shutil.rmtree(out, ignore_errors=True)

    ds = SevenNetGraphDataset(cutoff=args.cutoff, root=args.root,
                              files=[xyz], processed_name="train.pt")

    cfg = VARIANTS[args.variant]
    ds.to_on_disk_dataset = types.MethodType(make_to_on_disk(**cfg), ds)

    print(f"\nvariant:  {args.variant}  (lazy={cfg['lazy']}, "
          f"drop_info={cfg['drop_info']})")
    print(f"graphs:   {len(ds)}")

    t0 = time.perf_counter()
    with PeakSampler() as s:
        on_disk = ds.to_on_disk_dataset(root=out, log=False)
    elapsed = time.perf_counter() - t0

    db = osp.join(out, "processed", "sqlite.db")
    print(f"  baseline RSS: {mb(s.baseline)}")
    print(f"  peak RSS:     {mb(s.peak)}")
    print(f"  delta RSS:    {mb(s.delta)}")
    print(f"  sqlite.db:    {mb(osp.getsize(db))}")
    print(f"  time:         {elapsed:.1f}s")

    assert len(on_disk) == len(ds), "length mismatch"
    a, b = ds.get(0), on_disk[0]
    for k in a.keys():
        if k == "data_info" and cfg["drop_info"]:
            continue
        va, vb = a[k], b[k]
        ok = torch.equal(va, vb) if isinstance(va, Tensor) else va == vb
        assert ok, f"mismatch on {k}"
    print("  correctness:  OK")


if __name__ == "__main__":
    main()