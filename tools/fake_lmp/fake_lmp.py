#!/usr/bin/env python3
"""Fake LAMMPS executable (Phase 1 task 5.2; MERGE_CONTRACT §11.1). Standard library only; dev and test only.

    tools/fake_lmp/fake_lmp.py -in input.lammps -log log.lammps
    FAKE_LMP_MODE=ok|error|exit139|hang|slow   (default ok)
    FAKE_LMP_LOG=<file>                        replay that file to stdout and the log, then exit 0
    FAKE_LMP_DELAY_S=<seconds>                 pause between thermo rows in `slow` (default 0.2)
    tools/fake_lmp/fake_lmp.py -h              help text listing the `eam` pair style (health probe)

Every line goes to stdout and to the -log file (default log.lammps, `-log none` disables it) and is
flushed immediately, like the template's `thermo_modify flush yes`.

Modes (Phase 1 skeleton; Phase 2 makes the numbers match the template's real output):
  ok       reads `run N`, `thermo K` and the `velocity … create T` temperature from the input; prints a
           banner, the header `Step Time Temp PotEng v_pe_atom Density Press Volume`, rows at steps
           0, K, 2K, …, N (deterministic values near copper at T), `Loop time of …`; exit 0
  slow     as ok, sleeping FAKE_LMP_DELAY_S between rows
  error    prints rows up to half the run, then an `ERROR: …` line and `Last command: …`; exit 1
  exit139  prints rows up to half the run, then exits with code 139 (what a shell reports for a
           segfault) and no ERROR line
  hang     prints the header and two rows, then produces no more output until killed
"""
import math
import os
import random
import re
import sys
import time

VERSION = "29 Aug 2024 - Update 1"
HEADER = ("Step", "Time", "Temp", "PotEng", "v_pe_atom", "Density", "Press", "Volume")
MODES = ("ok", "error", "exit139", "hang", "slow")
TIMESTEP_PS = 0.001
VOLUME_PER_ATOM_A3 = 3.615 ** 3 / 4  # copper FCC


class Output:
    def __init__(self, log_path: str | None):
        self.log = open(log_path, "w", encoding="utf-8") if log_path else None

    def line(self, text: str = "") -> None:
        sys.stdout.write(text + "\n")
        sys.stdout.flush()
        if self.log:
            self.log.write(text + "\n")
            self.log.flush()

    def close(self) -> None:
        if self.log:
            self.log.close()


def parse_args(argv: list[str]) -> tuple[str | None, str | None, bool]:
    inp, log, want_help = None, "log.lammps", False
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("-h", "-help"):
            want_help = True
        elif arg in ("-in", "-i") and i + 1 < len(argv):
            inp = argv[i + 1]
            i += 1
        elif arg in ("-log", "-l") and i + 1 < len(argv):
            log = None if argv[i + 1] == "none" else argv[i + 1]
            i += 1
        elif arg in ("-nocite", "-nc"):
            pass
        elif arg in ("-screen", "-sc", "-echo", "-e") and i + 1 < len(argv):
            i += 1
        else:
            sys.stdout.write(f"ERROR: Invalid command-line argument: {arg}\n")
            sys.exit(1)
        i += 1
    return inp, log, want_help


def print_help() -> None:
    sys.stdout.write(
        f"\nLarge-scale Atomic/Molecular Massively Parallel Simulator - {VERSION}\n"
        "(fake_lmp: Atomwright test double, not LAMMPS)\n\n"
        "Installed packages:\n\nMANYBODY\n\n"
        "* Pair styles:\n\neam            eam/alloy       eam/fs          lj/cut          zero\n\n"
    )
    sys.stdout.flush()


def read_input(path: str) -> dict:
    text = open(path, encoding="utf-8").read()

    def find(pattern: str, default):
        m = re.search(pattern, text, re.MULTILINE)
        return type(default)(m.group(1)) if m else default

    box = re.search(r"^\s*region\s+\S+\s+block\s+0\s+(\d+)\s+0\s+(\d+)\s+0\s+(\d+)", text, re.MULTILINE)
    nx, ny, nz = (int(g) for g in box.groups()) if box else (5, 5, 5)
    return {
        "steps": find(r"^\s*run\s+(\d+)", 20000),
        "every": find(r"^\s*thermo\s+(\d+)\s*$", 50),
        "temp": find(r"^\s*velocity\s+\S+\s+create\s+([0-9.eE+-]+)", 300.0),
        "atoms": 4 * nx * ny * nz,
    }


def thermo_row(step: int, temp: float, atoms: int, rng: random.Random) -> str:
    t = temp * (1.0 + rng.uniform(-0.03, 0.03)) if step else temp
    pe_atom = -3.515 + 0.000085 * temp + rng.uniform(-0.002, 0.002)
    density = 8.80 + rng.uniform(-0.01, 0.01)
    press = rng.uniform(-500.0, 500.0)
    volume = atoms * VOLUME_PER_ATOM_A3 * (8.80 / density)
    values = (step, step * TIMESTEP_PS, t, pe_atom * atoms, pe_atom, density, press, volume)
    return (f"{values[0]:>10d} {values[1]:>14.3f} {values[2]:>14.6g} {values[3]:>14.6g} {values[4]:>14.6g} "
            f"{values[5]:>14.6g} {values[6]:>14.6g} {values[7]:>14.6g}")


def run(mode: str, inp: str, out: Output) -> int:
    cfg = read_input(inp)
    steps, every, temp, atoms = cfg["steps"], max(1, cfg["every"]), cfg["temp"], cfg["atoms"]
    rng = random.Random(f"{steps}-{temp}-{atoms}")
    delay = float(os.environ.get("FAKE_LMP_DELAY_S", "0.2")) if mode == "slow" else 0.0

    out.line(f"LAMMPS ({VERSION})")
    out.line("  using 1 OpenMP thread(s) per MPI task")
    out.line(f"Created {atoms} atoms")
    out.line("Neighbor list info ...")
    out.line("  update: every = 1 steps, delay = 0 steps, check = yes")
    out.line("Setting up Verlet run ...")
    out.line("   " + "   ".join(HEADER))

    row_steps = list(range(0, steps + 1, every))
    if row_steps[-1] != steps:
        row_steps.append(steps)
    if mode in ("error", "exit139"):
        row_steps = [s for s in row_steps if 2 * s <= steps]
    if mode == "hang":
        row_steps = row_steps[:2]

    for step in row_steps:
        out.line(thermo_row(step, temp, atoms, rng))
        if delay:
            time.sleep(delay)

    if mode == "hang":
        while True:  # no more output until the parent kills us
            time.sleep(3600)
    if mode == "error":
        out.line(f"ERROR: Lost atoms: original {atoms} current {atoms - 4} (src/thermo.cpp:488)")
        out.line(f"Last command: run {steps}")
        return 1
    if mode == "exit139":
        return 139

    loop = max(0.001, steps * atoms * 1.5e-6)
    out.line(f"Loop time of {loop:.4g} on 1 procs for {steps} steps with {atoms} atoms")
    out.line("")
    out.line(f"Performance: {86.4 * steps * TIMESTEP_PS / loop:.3f} ns/day, {loop / max(1, steps) * 3600:.3f} hours/ns")
    out.line("Total wall time: 0:00:{:02d}".format(min(59, math.ceil(loop))))
    return 0


def main(argv: list[str]) -> int:
    inp, log, want_help = parse_args(argv)
    if want_help:
        print_help()
        return 0
    mode = os.environ.get("FAKE_LMP_MODE", "ok")
    if mode not in MODES:
        sys.stderr.write(f"fake_lmp: FAKE_LMP_MODE must be one of {', '.join(MODES)}, got {mode!r}\n")
        return 2
    out = Output(log)
    try:
        replay = os.environ.get("FAKE_LMP_LOG")
        if replay:
            with open(replay, encoding="utf-8") as fh:
                for raw in fh:
                    out.line(raw.rstrip("\n"))
            return 0
        if inp is None:
            out.line("ERROR: fake_lmp needs -in <file> (stdin input is not supported)")
            return 1
        if not os.path.isfile(inp):
            out.line(f"ERROR: Cannot open input script {inp}: No such file or directory")
            return 1
        return run(mode, inp, out)
    finally:
        out.close()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
