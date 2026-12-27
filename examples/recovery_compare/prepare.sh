#!/usr/bin/env bash
# Run once on a host with GitHub access. Copy DEPS to shared storage if needed.
set -euo pipefail
: "${DEPS:=/zds/moegambit_compare_deps}"
mkdir -p "$DEPS"
cd "$DEPS"
fetch_source() {
    local project=$1 version=$2 checksum=$3 directory
    directory="${project##*/}-$version"
    if [[ -f "$directory/.verified" && $(cat "$directory/.verified") == "$checksum" ]]; then
        return
    fi
    [[ ! -e "$directory" ]] || { echo "Unverified directory: $directory" >&2; exit 1; }
    curl --fail --location --retry 3 "https://codeload.github.com/$project/tar.gz/$version" -o "$directory.tar.gz"
    python3 - "$directory.tar.gz" "$checksum" <<'PY'
import hashlib, pathlib, sys
if hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest() != sys.argv[2]:
    raise SystemExit("source archive checksum mismatch")
PY
    tar -xzf "$directory.tar.gz"
    echo "$checksum" > "$directory/.verified"
}
fetch_source msr-fiddle/CheckFreq ee4e3c1cdeeb330bfba997eed89b464ddeffc86d 32f6983c154fe0aee6f75f7c7421d6f57a0f45ba4dbae0dbaa985473c6b4ed23
fetch_source ByteDance-Seed/ByteCheckpoint 6f00167c153f3e65a67240aaa5ef4850a1c740fd 149c2ccc6c1286436ae02040048acd11e0ce5b9c8c9011bca4eaf92947664a8e
