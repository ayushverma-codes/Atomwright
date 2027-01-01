"""Material normalisation (API_AND_SCHEMA §6.1 "Material normalisation rule").

Lower-case and trim the text, drop the filler words; an exact alias match is accepted.
Otherwise two or more metal tokens give MATERIAL_MULTIPLE, anything else MATERIAL_UNSUPPORTED.

"Metal token" is not defined further by the spec. Here it means a word that is the English name of a
metal (case-insensitive), or a metal element symbol written with symbol capitalisation ("Cu", "Ni",
also inside run-together symbols such as "CuNi", or all capitals such as "CU"). Lower-case two-letter
words are not treated as symbols, so ordinary words ("in", "as") are never counted. This is pinned by
V-03/V-04/V-05 and the edge rows of fixtures/validation_cases.jsonl.
"""
import re
from typing import Literal

FILLERS: frozenset[str] = frozenset({"crystal", "fcc", "bulk", "pure", "solid", "metal"})
ALIASES: dict[str, Literal["Cu", "Ni"]] = {"cu": "Cu", "copper": "Cu", "ni": "Ni", "nickel": "Ni"}

METAL_NAMES: frozenset[str] = frozenset({
    "copper", "nickel", "aluminium", "aluminum", "gold", "silver", "iron", "zinc", "tin", "lead",
    "titanium", "platinum", "palladium", "cobalt", "chromium", "manganese", "magnesium", "tungsten",
    "molybdenum", "vanadium", "zirconium", "niobium", "tantalum", "lithium", "sodium", "potassium",
    "calcium", "beryllium", "cadmium", "mercury", "iridium", "osmium", "rhodium", "ruthenium",
    "hafnium", "rhenium", "bismuth", "gallium", "indium", "scandium", "yttrium", "uranium",
})
# Two-letter element symbols of metals (single-letter symbols such as K, V, W are left out: they
# collide with units and ordinary letters).
METAL_SYMBOLS: frozenset[str] = frozenset({
    "Cu", "Ni", "Al", "Au", "Ag", "Fe", "Zn", "Sn", "Pb", "Ti", "Pt", "Pd", "Co", "Cr", "Mn", "Mg",
    "Mo", "Zr", "Nb", "Ta", "Li", "Na", "Ca", "Be", "Cd", "Hg", "Ir", "Os", "Rh", "Ru", "Hf", "Re",
    "Bi", "Ga", "In", "Sc",
})

_WORD = re.compile(r"[A-Za-z]+")
_SYMBOL_RUN = re.compile(r"(?:[A-Z][a-z])+")


def alias(raw: str) -> Literal["Cu", "Ni"] | None:
    """The supported material named by `raw`, or None. Fillers are dropped before the exact match."""
    words = [w for w in raw.strip().lower().split() if w not in FILLERS]
    return ALIASES.get(" ".join(words))


def metal_token_count(raw: str) -> int:
    count = 0
    for word in _WORD.findall(raw):
        if word.lower() in METAL_NAMES:
            count += 1
        elif _SYMBOL_RUN.fullmatch(word):
            count += sum(1 for s in re.findall(r"[A-Z][a-z]", word) if s in METAL_SYMBOLS)
        elif len(word) == 2 and word.isupper() and word.capitalize() in METAL_SYMBOLS:
            count += 1
    return count
