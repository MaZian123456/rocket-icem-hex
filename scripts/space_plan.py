#!/usr/bin/env python3
"""Budget native and Fluent files on the actual target disks. No writes, no cleanup."""
from __future__ import annotations
import argparse
import shutil
from pathlib import Path

GIB = 1 << 30

def estimate(cells, nodes, boundary, projects, cases, live, reserve, available, padding):
    """Byte counts for 3D quad-faced HEX8 and the Fluent classic binary64 layout."""
    if min(cells, nodes, boundary, cases) <= 0 or nodes < 8 or boundary > 6*cells or boundary % 2:
        raise ValueError("Expected positive counts with an even exterior quad count and at least eight nodes.")
    if min(projects, live, reserve, padding, available) < 0:
        raise ValueError("Disk budgets cannot be negative.")
    interior = (6*cells - boundary)//2
    faces = interior + boundary
    msh = 24*(nodes + faces) + 65536
    uns_floor = 40 + 28*nodes + 40*cells + 24*boundary
    peak = cases*(msh+projects)*(1+padding) + live + reserve
    return dict(interior=interior, faces=faces, msh=msh, uns_floor=uns_floor,
                peak=peak, headroom=available-peak,
                ids_ok=max(faces,nodes,cells) < 2**31, uns_risk=uns_floor >= 2**32,
                premesh_offset_risk=28*nodes+40 >= 2**31)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="Existing target folder on the disk to be checked.")
    p.add_argument("--cells", type=int, required=True)
    p.add_argument("--nodes", type=int, required=True)
    p.add_argument("--quads", type=int, required=True, help="Exterior quadrilaterals, including every boundary patch.")
    p.add_argument("--cases", type=int, required=True, help="Remaining full cases, including the next one.")
    p.add_argument("--project-gib", type=float, required=True, help="Per-case TIN, BLK, PRJ and saved pre-mesh together.")
    p.add_argument("--extra-gib", type=float, required=True, help="Maximum extra concurrent temporary data on this disk.")
    p.add_argument("--reserve-gib", type=float, required=True, help="Free space to leave after the peak.")
    p.add_argument("--padding", type=float, default=.03, help="Estimated output size margin as a fraction.")
    a = p.parse_args()
    if not a.folder.is_dir():
        p.error("Specify an existing target folder.")
    available = shutil.disk_usage(a.folder).free
    try:
        r = estimate(a.cells, a.nodes, a.quads, a.project_gib*GIB, a.cases,
                     a.extra_gib*GIB, a.reserve_gib*GIB, available, a.padding)
    except ValueError as e:
        p.error(str(e))
    print(f"Interior faces {r['interior']:,}   total faces {r['faces']:,}")
    print(f"Estimated binary MSH per case {r['msh']/GIB:.3f} GiB   minimum legacy UNS {r['uns_floor']/GIB:.3f} GiB")
    print(f"Free {available/GIB:.2f} GiB   required including reserve {r['peak']/GIB:.2f} GiB   margin {r['headroom']/GIB:.2f} GiB")
    if r["uns_risk"]:
        print("Legacy UNS offset risk. Verify version limits before writing a single full UNS.")
    if r["premesh_offset_risk"]:
        print("A 28-byte point section could exceed signed 32-bit offsets. Verify the native format.")
    if not r["ids_ok"]:
        print("Legacy 32-bit face/node/cell numbering range exceeded.")
    if not r["ids_ok"] or not r["headroom"] >= 0:
        raise SystemExit(2)

if __name__ == "__main__":
    main()

