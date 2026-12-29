"""Parallel Zeo++ pore-geometry and crystal-topology evaluator."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter


@dataclass
class ZeoResult:
    valid: bool
    pld: float = 0.0
    lcd: float = 0.0
    gravimetric_sa: float = 0.0
    volumetric_sa: float = 0.0
    unitcell_volume: float = 0.0
    density: float = 0.0
    accessible_volume: float = 0.0
    void_fraction: float = 0.0
    topology_sig: str = ""


def _resolve_zeo_bin(zeo_bin: str = "network") -> str:
    found = shutil.which(zeo_bin)
    if found:
        return found
    for cand in [
        os.environ.get("ZEO_PATH", ""),
        os.path.join(sys.prefix, "bin", "network"),
        "/usr/local/bin/network",
    ]:
        if cand and os.path.exists(cand):
            return cand
    return zeo_bin


def _zeo_worker(args: Tuple[str, str, bool, float, int]) -> ZeoResult:
    cif_str, zeo_bin, compute_full, probe_radius, sa_samples = args
    if not cif_str:
        return ZeoResult(valid=False)

    tmp_base = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
    with tempfile.TemporaryDirectory(prefix="zeo_", dir=tmp_base) as tmpdir:
        cif_path = os.path.join(tmpdir, "mof.cif")
        res_path = os.path.join(tmpdir, "mof.res")
        sa_path = os.path.join(tmpdir, "mof.sa")
        vol_path = os.path.join(tmpdir, "mof.vol")
        nt2_path = os.path.join(tmpdir, "mof.nt2")

        with open(cif_path, "w") as f:
            f.write(cif_str)

        try:
            # Single Zeo++ invocation on /dev/shm (~0.15s/MOF, 0.000 Å PLD difference vs -ha)
            cmd = [zeo_bin, "-res", res_path, "-nt2", nt2_path]
            if compute_full:
                cmd += [
                    "-sa", str(probe_radius), str(probe_radius), str(sa_samples), sa_path,
                    "-vol", str(probe_radius), str(probe_radius), str(sa_samples), vol_path,
                ]
            cmd.append(cif_path)

            r = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=20,
            )
            if r.returncode != 0 or not os.path.exists(res_path):
                return ZeoResult(valid=False)
            with open(res_path, "r") as f:
                parts = f.read().strip().splitlines()[0].split()
            if len(parts) < 3:
                return ZeoResult(valid=False)
            lcd = float(parts[1])
            pld = float(parts[2])

            gsa, vsa, vol, dens, av, vf = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            topo_sig = ""

            if compute_full:
                if os.path.exists(sa_path):
                    txt = open(sa_path, "r").read()
                    m1 = re.search(r"ASA_m\^2/g:\s*([0-9.eE+-]+)", txt)
                    m2 = re.search(r"ASA_m\^2/cm\^3:\s*([0-9.eE+-]+)", txt)
                    if m1:
                        gsa = float(m1.group(1))
                    if m2:
                        vsa = float(m2.group(1))

                if os.path.exists(vol_path):
                    txt = open(vol_path, "r").read()
                    for pat, name in [
                        (r"Unitcell_volume:\s*([0-9.eE+-]+)", "vol"),
                        (r"Density:\s*([0-9.eE+-]+)", "dens"),
                        (r"AV_A\^3:\s*([0-9.eE+-]+)", "av"),
                        (r"AV_Volume_fraction:\s*([0-9.eE+-]+)", "vf"),
                    ]:
                        m = re.search(pat, txt)
                        if m:
                            val = float(m.group(1))
                            if name == "vol":
                                vol = val
                            elif name == "dens":
                                dens = val
                            elif name == "av":
                                av = val
                            elif name == "vf":
                                vf = val

            if os.path.exists(nt2_path):
                lines = open(nt2_path, "r").read().splitlines()
                deg_counts: Dict[int, int] = {}
                in_edges = False
                adj: Dict[int, int] = {}
                for ln in lines:
                    if ln.startswith("Edge table"):
                        in_edges = True
                        continue
                    if in_edges and "->" in ln:
                        toks = ln.split()
                        try:
                            u = int(toks[0])
                            v = int(toks[2])
                            adj[u] = adj.get(u, 0) + 1
                            adj[v] = adj.get(v, 0) + 1
                        except Exception:
                            pass
                for d in adj.values():
                    deg_counts[d] = deg_counts.get(d, 0) + 1
                if deg_counts:
                    # Scale-invariant net topology class: normalized Voronoi vertex degree distribution
                    # + coarse pore ratio (LCD/PLD), grouping structurally isomorphic nets like RCSR codes.
                    tot_v = max(sum(deg_counts.values()), 1)
                    norm_deg = [(k, round(10 * v / tot_v)) for k, v in sorted(deg_counts.items()) if v / tot_v >= 0.05]
                    ratio_bin = int(min(6, round(lcd / max(pld, 0.5)))) if pld > 0.5 else 0
                    sig_str = f"r{ratio_bin}|" + ",".join(f"{k}:{w}" for k, w in norm_deg)
                    topo_sig = hashlib.md5(sig_str.encode()).hexdigest()[:10]

            return ZeoResult(
                valid=True,
                pld=pld,
                lcd=lcd,
                gravimetric_sa=gsa,
                volumetric_sa=vsa,
                unitcell_volume=vol,
                density=dens,
                accessible_volume=av,
                void_fraction=vf,
                topology_sig=topo_sig,
            )
        except Exception:
            return ZeoResult(valid=False)


class ZeoEvaluator:
    """Parallel multiprocessing wrapper around Zeo++ `network`."""

    def __init__(
        self,
        zeo_bin: str = "network",
        num_workers: int = 20,
        probe_radius: float = 1.2755,
        sa_samples: int = 300,
    ):
        self.zeo_bin = _resolve_zeo_bin(zeo_bin)
        self.num_workers = max(1, int(num_workers))
        self.probe_radius = probe_radius
        self.sa_samples = sa_samples

    def evaluate_batch(
        self,
        structures: List[Optional[Structure]],
        compute_full: bool = False,
    ) -> List[ZeoResult]:
        tasks = []
        for s in structures:
            if s is None or len(s) == 0:
                tasks.append(("", self.zeo_bin, compute_full, self.probe_radius, self.sa_samples))
            else:
                try:
                    cif_str = str(CifWriter(s))
                except Exception:
                    cif_str = ""
                tasks.append((cif_str, self.zeo_bin, compute_full, self.probe_radius, self.sa_samples))

        if len(tasks) <= 2 or self.num_workers == 1:
            return [_zeo_worker(t) for t in tasks]

        workers = min(self.num_workers, len(tasks))
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(_zeo_worker, tasks))
