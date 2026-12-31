#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 ]] || { echo "Usage: $0 <lmp> <potentials_dir>" >&2; exit 2; }
lmp=$(realpath "$1")
export LAMMPS_POTENTIALS
LAMMPS_POTENTIALS=$(realpath "$2")
export OMP_NUM_THREADS=1
input=$(dirname "$0")/smoke/in.smoke.lammps
work=$(mktemp -d)
work=$(realpath "$work")
trap 'rm -rf -- "$work"' EXIT
cp "$input" "$work/in.smoke.lammps"
cd "$work"
"$lmp" -in in.smoke.lammps -log log.lammps 2>&1 | tee output
if grep -q '^ERROR' output log.lammps; then
    exit 1
fi
awk '/^[[:space:]]*Step[[:space:]]/ { table=1; next }
     /^Loop time/ { table=0 }
     table && $1 ~ /^[0-9]+$/ { last=$1 }
     END { exit (last != 200) }' output
