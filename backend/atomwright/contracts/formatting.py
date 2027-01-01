"""Shared number formatting. Copied from MERGE_CONTRACT.md §5.1 (contract v1.1.0). Frozen after G0."""


def fmt_v(x: float) -> str:
    """The catalogue's {v} rule (API_AND_SCHEMA §6): up to 2 decimals, trailing zeros removed.
    s = f"{x:.2f}".rstrip("0").rstrip("."); returns "0" for "-0" or "".
    Examples: 1000.15 -> "1000.15", 300.0 -> "300", 50.0 -> "50", 0.5 -> "0.5", -5.0 -> "-5"."""
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    if s in ("-0", ""):
        return "0"
    return s
