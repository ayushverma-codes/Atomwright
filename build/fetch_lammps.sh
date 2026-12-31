#!/usr/bin/env bash
set -euo pipefail

die() {
    echo "$*" >&2
    exit 1
}

lock=
dest=
override=
while (($#)); do
    [[ $# -ge 2 && -n $2 ]] || die "Missing argument for $1"
    case "$1" in
        --lock) lock=$2 ;;
        --dest) dest=$2 ;;
        --sha256) override=$2 ;;
        *) die "Unknown option: $1" ;;
    esac
    shift 2
done
[[ -f $lock && -n $dest ]] || die "Usage: $0 --lock FILE --dest DIR [--sha256 HEX]"

version=
url=
sha=
pot_url=
pot_sha=
while IFS= read -r line || [[ -n $line ]]; do
    [[ -z $line || $line == '#'* ]] && continue
    [[ $line =~ ^[A-Z0-9_]+=[^[:space:]]+$ ]] || die "Malformed lock line"
    key=${line%%=*}
    value=${line#*=}
    case "$key" in
        LAMMPS_VERSION) [[ -z $version ]] || die "Duplicate $key"; version=$value ;;
        LAMMPS_URL) [[ -z $url ]] || die "Duplicate $key"; url=$value ;;
        LAMMPS_SHA256) [[ -z $sha ]] || die "Duplicate $key"; sha=$value ;;
        POTENTIALS_URL) [[ -z $pot_url ]] || die "Duplicate $key"; pot_url=$value ;;
        POTENTIALS_SHA256) [[ -z $pot_sha ]] || die "Duplicate $key"; pot_sha=$value ;;
        *) die "Unknown lock key: $key" ;;
    esac
done < "$lock"

[[ $version =~ ^[A-Za-z0-9._-]+$ ]] || die "Invalid LAMMPS_VERSION"
[[ $url == https://* && $sha =~ ^[a-f0-9]{64}$ ]] || die "Invalid LAMMPS pin"
if [[ -n $pot_url || -n $pot_sha ]]; then
    [[ $pot_url == https://* && $pot_sha =~ ^[a-f0-9]{64}$ ]] || die "Invalid potentials pin"
fi
[[ -z $override || $override =~ ^[a-f0-9]{64}$ ]] || die "Invalid SHA-256 override"
mkdir -p -- "$dest"
work=$(mktemp -d "$dest/.fetch.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT

fetch() {
    local address=$1 expected=$2 dir=$3 actual
    curl -fsSL --proto '=https' --proto-redir '=https' --retry 3 "$address" -o "$work/archive"
    actual=$(sha256sum "$work/archive")
    actual=${actual%% *}
    if [[ $actual != "$expected" ]]; then
        die "SHA-256 mismatch for $address: expected $expected, got $actual"
    fi
    mkdir "$dir"
    tar -xf "$work/archive" -C "$dir"
}

fetch "$url" "${override:-$sha}" "$work/static"
binary=$(find "$work/static" -type f \( -name lmp -o -name lmp_* -o -name lmp-* \) -perm -100 -print -quit)
[[ -n $binary ]] || die "No executable LAMMPS binary in $version"
mkdir "$work/bin" "$work/potentials"
install -m 755 "$binary" "$work/bin/lmp"
if [[ -n $pot_url ]]; then
    fetch "$pot_url" "$pot_sha" "$work/extra"
fi
for name in Cu_u3.eam Ni_u3.eam; do
    file=$(find "$work" -type f -name "$name" -size +0c -print -quit)
    [[ -n $file ]] || die "Missing potential: $name"
    install -m 644 "$file" "$work/potentials/$name"
done
"$work/bin/lmp" -h > "$work/help"
grep -qw eam "$work/help" || die "LAMMPS $version does not support eam"
printf '%s\n' "$version" > "$work/VERSION"
mkdir -p "$dest/bin" "$dest/potentials"
mv -f "$work/bin/lmp" "$dest/bin/lmp"
mv -f "$work/potentials/"*.eam "$dest/potentials/"
mv -f "$work/VERSION" "$dest/VERSION"
