#!/bin/bash
# Run record.py once per test module, all in parallel, from the repository root.
#   record_modules.sh <python> <output directory> <module> [<module> ...]
# Writes <output directory>/<module>.json and .log; prints one line per module.
python=$1; out=$2; shift 2
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
for module in "$@"; do
  timeout 7200 "$python" "$here/record.py" "$out/$module.json" "$module" > "$out/$module.log" 2>&1 &
done
wait
for module in "$@"; do
  echo "$module: $(tail -1 "$out/$module.log" | cut -c1-200)"
done
