"""P1-B6: the lattice snap agrees with the brute-force oracle for every N in 108..5000."""
import pytest

from atomwright.validation import lattice
from tools.oracles.lattice_oracle import atoms_for, best_box


@pytest.mark.parametrize("n, cells, atoms", [
    (500, (5, 5, 5), 500), (1000, (6, 6, 7), 1008), (5000, (10, 11, 11), 4840), (108, (3, 3, 3), 108),
])
def test_reference_cases(n, cells, atoms):  # PROJECT_SPEC §4.4
    assert lattice.snap(n) == cells
    assert lattice.atoms_in(cells) == atoms


def test_matches_oracle_for_every_n():
    mismatches = [(n, lattice.snap(n), best_box(n)) for n in range(108, 5001) if lattice.snap(n) != best_box(n)]
    assert mismatches == []


def test_every_admissible_box_respects_the_rules():
    boxes = lattice.admissible_boxes()
    assert boxes
    for nx, ny, nz in boxes:
        assert 3 <= nx <= ny <= nz
        assert 2 * nz <= 3 * nx
        assert atoms_for((nx, ny, nz)) <= 5000
