"""Atom count → FCC box (PROJECT_SPEC §4.4).

All admissible boxes (every dimension >= 3, max/min <= 1.5, 4·nx·ny·nz <= 5000, canonical
nx <= ny <= nz) are listed once; snap() picks the one that minimises |M − N|, ties going to the more
cubic box (lower nz/nx), then to fewer atoms. Cross-checked against tools/oracles/lattice_oracle.py
for every N in 108..5000 (backend/tests/unit/test_lattice.py).
"""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations_with_replacement

ATOMS_PER_CELL = 4
MAX_ATOMS = 5000
MIN_CELLS_PER_DIM = 3
MAX_ASPECT = Fraction(3, 2)


@lru_cache(maxsize=1)
def admissible_boxes() -> tuple[tuple[int, int, int], ...]:
    upper = MAX_ATOMS // (ATOMS_PER_CELL * MIN_CELLS_PER_DIM * MIN_CELLS_PER_DIM)
    boxes = [
        (nx, ny, nz)
        for nx, ny, nz in combinations_with_replacement(range(MIN_CELLS_PER_DIM, upper + 1), 3)
        if ATOMS_PER_CELL * nx * ny * nz <= MAX_ATOMS and Fraction(nz, nx) <= MAX_ASPECT
    ]
    return tuple(boxes)


def atoms_in(cells: tuple[int, int, int]) -> int:
    nx, ny, nz = cells
    return ATOMS_PER_CELL * nx * ny * nz


def snap(n: int) -> tuple[int, int, int]:
    """The (nx, ny, nz) chosen for a requested atom count n (n is already validated: 108..5000)."""
    return min(admissible_boxes(), key=lambda c: (abs(atoms_in(c) - n), Fraction(c[2], c[0]), atoms_in(c)))
