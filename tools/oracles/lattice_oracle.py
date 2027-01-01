"""Brute-force FCC box oracle for PROJECT_SPEC §4.4 (Phase 1 task 3.2).

Written separately from backend/atomwright/validation/lattice.py and deliberately naive: it walks
every (nx, ny, nz) with nx <= ny <= nz and keeps the best one by the spec's rules:
  1. every dimension >= 3 and nz/nx <= 1.5 (near-cubic box);
  2. 4*nx*ny*nz <= 5000;
  3. minimise |4*nx*ny*nz - N|; ties go to the lower nz/nx, then to fewer atoms.
It must never import atomwright. Used to fill `resolved.cells` / `atoms_actual` in
fixtures/validation_cases.jsonl and to cross-check the implementation for every N in 108..5000.
"""
from fractions import Fraction

MAX_ATOMS = 5000
MIN_DIM = 3


def best_box(n: int) -> tuple[int, int, int]:
    best = None
    best_key = None
    nx = MIN_DIM
    while 4 * nx * nx * nx <= MAX_ATOMS:
        ny = nx
        while 4 * nx * ny * ny <= MAX_ATOMS:
            nz = ny
            while 4 * nx * ny * nz <= MAX_ATOMS:
                atoms = 4 * nx * ny * nz
                diff = abs(atoms - n)
                # 2*nz <= 3*nx  <=>  nz/nx <= 1.5
                if 2 * nz <= 3 * nx and (best_key is None or diff <= best_key[0]):
                    key = (diff, Fraction(nz, nx), atoms)
                    if best_key is None or key < best_key:
                        best, best_key = (nx, ny, nz), key
                nz += 1
            ny += 1
        nx += 1
    if best is None:
        raise ValueError(f"no admissible box for N={n}")
    return best


def atoms_for(cells: tuple[int, int, int]) -> int:
    nx, ny, nz = cells
    return 4 * nx * ny * nz
