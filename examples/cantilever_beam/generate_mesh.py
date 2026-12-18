#!/usr/bin/env python3
"""Generate a ~30k-node 3D steel cantilever beam (C3D20R) + linear C3D8 contact probe."""

from pathlib import Path

L = 0.20
B = 0.02
H = 0.005

NX, NY, NZ = 120, 12, 4
PX, PY, PZ = 3, 4, 1
PROBE_X0 = 0.1875
PROBE_Z0 = -0.002


def main() -> None:
    out_path = Path(__file__).resolve().parent / "beam.inp"

    # Build C3D20R beam on a (2*NX, 2*NY, 2*NZ) subgrid keeping nodes where at most
    # one of (i, j, k) is odd (corners + 12 edge midpoints).
    grid_nodes: dict[tuple[int, int, int], int] = {}
    beam_nodes: list[tuple[int, float, float, float]] = []
    nid = 1
    for i in range(2 * NX + 1):
        x = L * i / (2 * NX)
        for j in range(2 * NY + 1):
            y = B * j / (2 * NY)
            for k in range(2 * NZ + 1):
                if (i % 2) + (j % 2) + (k % 2) <= 1:
                    z = H * k / (2 * NZ)
                    grid_nodes[(i, j, k)] = nid
                    beam_nodes.append((nid, x, y, z))
                    nid += 1

    c3d20r_elems: list[tuple[int, list[int]]] = []
    tip_bottom_elems: list[int] = []
    eid = 1
    offsets = [
        (0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0),
        (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2),
        (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0),
        (1, 0, 2), (2, 1, 2), (1, 2, 2), (0, 1, 2),
        (0, 0, 1), (2, 0, 1), (2, 2, 1), (0, 2, 1),
    ]
    for ix in range(NX):
        for iy in range(NY):
            for iz in range(NZ):
                conn = [
                    grid_nodes[(2 * ix + dx, 2 * iy + dy, 2 * iz + dz)]
                    for dx, dy, dz in offsets
                ]
                c3d20r_elems.append((eid, conn))
                if iz == 0 and ix >= 112:
                    tip_bottom_elems.append(eid)
                eid += 1

    # Linear C3D8 contact probe at the bottom tip (x in [PROBE_X0, L], z in [PROBE_Z0, 0])
    probe_base_id = 100001
    probe_grid: dict[tuple[int, int, int], int] = {}
    probe_nodes: list[tuple[int, float, float, float]] = []
    n_contact: list[int] = []
    n_probe_top: list[int] = []
    pnid = probe_base_id
    for ix in range(PX + 1):
        x = PROBE_X0 + (L - PROBE_X0) * ix / PX
        for iy in range(PY + 1):
            y = B * iy / PY
            for iz in range(PZ + 1):
                z = PROBE_Z0 + (0.0 - PROBE_Z0) * iz / PZ
                probe_grid[(ix, iy, iz)] = pnid
                probe_nodes.append((pnid, x, y, z))
                if iz == 0:
                    n_contact.append(pnid)
                elif iz == PZ:
                    n_probe_top.append(pnid)
                pnid += 1

    c3d8_elems: list[tuple[int, list[int]]] = []
    c3d8_offsets = [
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
    ]
    for ix in range(PX):
        for iy in range(PY):
            for iz in range(PZ):
                conn = [
                    probe_grid[(ix + dx, iy + dy, iz + dz)]
                    for dx, dy, dz in c3d8_offsets
                ]
                c3d8_elems.append((eid, conn))
                eid += 1

    n_fixed = [
        grid_nodes[(0, j, k)]
        for j in range(2 * NY + 1)
        for k in range(2 * NZ + 1)
        if (0, j, k) in grid_nodes
    ]
    n_load = grid_nodes[(2 * NX, NY, 2 * NZ)]

    def write_id_list(f, ids: list[int], per_line: int = 12) -> None:
        for idx in range(0, len(ids), per_line):
            f.write(", ".join(str(v) for v in ids[idx : idx + per_line]) + "\n")

    with out_path.open("w", encoding="utf-8") as f:
        f.write("** 3D Steel Cantilever Beam (~30k nodes, C3D20R) + Linear Contact Probe (C3D8) via *TIE\n")
        f.write("*NODE, NSET=NBEAM\n")
        for n, x, y, z in beam_nodes:
            f.write(f"{n}, {x:.8f}, {y:.8f}, {z:.8f}\n")

        f.write("*NODE, NSET=NPROBE\n")
        for n, x, y, z in probe_nodes:
            f.write(f"{n}, {x:.8f}, {y:.8f}, {z:.8f}\n")

        f.write("*ELEMENT, TYPE=C3D20R, ELSET=EBEAM\n")
        for e, conn in c3d20r_elems:
            f.write(f"{e}, " + ", ".join(str(c) for c in conn[:12]) + ",\n")
            f.write(", ".join(str(c) for c in conn[12:]) + "\n")

        f.write("*ELEMENT, TYPE=C3D8, ELSET=EPROBE\n")
        for e, conn in c3d8_elems:
            f.write(f"{e}, " + ", ".join(str(c) for c in conn) + "\n")

        f.write("*NSET, NSET=NFIXED\n")
        write_id_list(f, n_fixed)
        f.write("*NSET, NSET=NLOAD\n")
        f.write(f"{n_load}\n")
        f.write("*NSET, NSET=NPROBE_TOP\n")
        write_id_list(f, n_probe_top)
        f.write("*NSET, NSET=NCONTACT\n")
        write_id_list(f, n_contact)
        f.write("*ELSET, ELSET=ETIP_BOTTOM\n")
        write_id_list(f, tip_bottom_elems)

        f.write("*SURFACE, NAME=S_BEAM_TIP, TYPE=ELEMENT\n")
        f.write("ETIP_BOTTOM, S1\n")
        f.write("*SURFACE, NAME=S_PROBE_TOP, TYPE=NODE\n")
        f.write("NPROBE_TOP\n")
        f.write("*TIE, NAME=PROBE_TIE, POSITION TOLERANCE=1.0E-4\n")
        f.write("S_PROBE_TOP, S_BEAM_TIP\n")
        f.write("*MATERIAL, NAME=STEEL\n")
        f.write("*ELASTIC\n2.1E11, 0.3\n")
        f.write("*DENSITY\n7850.0\n")
        f.write("*SOLID SECTION, ELSET=EBEAM, MATERIAL=STEEL\n")
        f.write("*SOLID SECTION, ELSET=EPROBE, MATERIAL=STEEL\n")
        f.write("*BOUNDARY\nNFIXED, 1, 3, 0.0\n")
        f.write("*STEP\n*FREQUENCY, SOLVER=MATRIXSTORAGE\n10\n*END STEP\n")

    total_nodes = len(beam_nodes) + len(probe_nodes)
    total_elems = len(c3d20r_elems) + len(c3d8_elems)
    print(f"Wrote {out_path}")
    print(f"  Beam nodes: {len(beam_nodes)}, Probe nodes: {len(probe_nodes)}, Total nodes: {total_nodes}")
    print(f"  Elements: {len(c3d20r_elems)} C3D20R + {len(c3d8_elems)} C3D8 = {total_elems}")
    print(f"  NLOAD={n_load}, NCONTACT={len(n_contact)} nodes, NFIXED={len(n_fixed)} nodes")


if __name__ == "__main__":
    main()
