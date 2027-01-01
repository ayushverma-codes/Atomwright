"""tools/fake_lmp/fake_lmp.py in every mode with a tmp input file (Phase 1 task 5.3; P1-F2, smoke level)."""
import os
import subprocess
import sys
import time

import pytest

from helpers import REPO_ROOT

FAKE_LMP = REPO_ROOT / "tools" / "fake_lmp" / "fake_lmp.py"
HEADER = "Step Time Temp PotEng v_pe_atom Density Press Volume".split()
INPUT = """units metal
lattice fcc 3.615
region box block 0 5 0 5 0 5
velocity all create 300.0 4928459 dist gaussian mom yes rot yes
thermo 50
run 200
"""


@pytest.fixture
def lmp_input(tmp_path):
    path = tmp_path / "input.lammps"
    path.write_text(INPUT, encoding="utf-8")
    return path


def run_fake(tmp_path, inp, mode=None, extra_env=None, timeout=20, argv=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FAKE_LMP_")}
    if mode:
        env["FAKE_LMP_MODE"] = mode
    env.update(extra_env or {})
    log = tmp_path / "log.lammps"
    args = argv if argv is not None else ["-in", str(inp), "-log", str(log)]
    proc = subprocess.run([sys.executable, str(FAKE_LMP), *args], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=timeout)
    return proc, log


def thermo_rows(text: str) -> list[list[float]]:
    rows, inside = [], False
    for line in text.splitlines():
        tokens = line.split()
        if tokens == HEADER:
            inside = True
            continue
        if line.startswith("Loop time of"):
            break
        if inside and len(tokens) == 8:
            try:
                rows.append([float(t) for t in tokens])
            except ValueError:
                continue  # e.g. an 8-word ERROR or WARNING line: not a thermo row
    return rows


def test_is_executable_with_python3_shebang():
    assert FAKE_LMP.read_text(encoding="utf-8").startswith("#!/usr/bin/env python3\n")
    assert os.access(FAKE_LMP, os.X_OK), "run: chmod +x tools/fake_lmp/fake_lmp.py"


def test_ok_mode(tmp_path, lmp_input):
    proc, log = run_fake(tmp_path, lmp_input)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rows = thermo_rows(proc.stdout)
    assert [int(r[0]) for r in rows] == [0, 50, 100, 150, 200]
    assert [r[1] for r in rows] == pytest.approx([0.0, 0.05, 0.1, 0.15, 0.2])
    for r in rows:
        assert 8.78 <= r[5] <= 8.82  # density near copper
        assert -3.6 <= r[4] <= -3.4  # PE per atom
    assert "Loop time of" in proc.stdout and "for 200 steps with 500 atoms" in proc.stdout
    assert log.read_text(encoding="utf-8") == proc.stdout  # every line also goes to -log


def test_ok_is_deterministic(tmp_path, lmp_input):
    a, _ = run_fake(tmp_path, lmp_input)
    b, _ = run_fake(tmp_path, lmp_input)
    assert thermo_rows(a.stdout) == thermo_rows(b.stdout)


def test_slow_mode_paces_rows(tmp_path, lmp_input):
    start = time.monotonic()
    proc, _ = run_fake(tmp_path, lmp_input, "slow", {"FAKE_LMP_DELAY_S": "0.1"})
    assert proc.returncode == 0 and len(thermo_rows(proc.stdout)) == 5
    assert time.monotonic() - start >= 0.45


def test_error_mode(tmp_path, lmp_input):
    proc, log = run_fake(tmp_path, lmp_input, "error")
    assert proc.returncode == 1
    assert [int(r[0]) for r in thermo_rows(proc.stdout)] == [0, 50, 100]
    error_lines = [line for line in proc.stdout.splitlines() if line.startswith("ERROR")]
    assert error_lines == ["ERROR: Lost atoms: original 500 current 496 (src/thermo.cpp:488)"]
    assert "Loop time of" not in proc.stdout
    assert log.read_text(encoding="utf-8") == proc.stdout


def test_exit139_mode(tmp_path, lmp_input):
    proc, _ = run_fake(tmp_path, lmp_input, "exit139")
    assert proc.returncode == 139
    assert "ERROR" not in proc.stdout and "Loop time of" not in proc.stdout
    assert len(thermo_rows(proc.stdout)) == 3


def test_hang_mode_goes_silent_until_killed(tmp_path, lmp_input):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FAKE_LMP_")}
    env["FAKE_LMP_MODE"] = "hang"
    log = tmp_path / "log.lammps"
    proc = subprocess.Popen([sys.executable, str(FAKE_LMP), "-in", str(lmp_input), "-log", str(log)],
                            cwd=tmp_path, env=env, stdout=subprocess.PIPE, text=True)
    try:
        lines = []
        while len(thermo_rows("\n".join(lines))) < 2:
            line = proc.stdout.readline()
            assert line, "fake_lmp exited before hanging"
            lines.append(line.rstrip("\n"))
        time.sleep(0.5)
        assert proc.poll() is None, "hang mode must keep running"
        assert len(thermo_rows(log.read_text(encoding="utf-8"))) == 2  # flushed before going silent
    finally:
        proc.kill()
        proc.wait(timeout=5)
        proc.stdout.close()


def test_replay_fixture(tmp_path, lmp_input):
    fixture = tmp_path / "recorded.lammps"
    fixture.write_text("LAMMPS (recorded)\nWARNING: something odd (src/x.cpp:1)\nLoop time of 1 on 1 procs\n",
                       encoding="utf-8")
    proc, log = run_fake(tmp_path, lmp_input, extra_env={"FAKE_LMP_LOG": str(fixture)})
    assert proc.returncode == 0
    assert proc.stdout == fixture.read_text(encoding="utf-8") == log.read_text(encoding="utf-8")


def test_help_lists_eam(tmp_path, lmp_input):
    proc, _ = run_fake(tmp_path, lmp_input, argv=["-h"])
    assert proc.returncode == 0 and "eam" in proc.stdout.split()


def test_missing_input_file(tmp_path):
    proc, _ = run_fake(tmp_path, tmp_path / "nope.lammps")
    assert proc.returncode == 1
    assert proc.stdout.startswith("ERROR: Cannot open input script")


def test_log_none_writes_no_file(tmp_path, lmp_input):
    proc, _ = run_fake(tmp_path, lmp_input, argv=["-in", str(lmp_input), "-log", "none"])
    assert proc.returncode == 0
    assert not (tmp_path / "log.lammps").exists()


def test_unknown_mode_rejected(tmp_path, lmp_input):
    proc, _ = run_fake(tmp_path, lmp_input, "explode")
    assert proc.returncode == 2 and "FAKE_LMP_MODE" in proc.stderr
