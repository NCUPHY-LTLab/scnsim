#!/bin/bash
# Check the eight Engineer Tutorial chapters against their published binding.
# Run from the repository root after a source-only rebinding; prints the exit
# status of each chapter's --check (0 = the binding holds).
for n in 1 2 3 4 5 6 7 8; do
  timeout 900 uv run --locked python "scripts/generate_engineer_chapter$n.py" --check > /dev/null 2>&1
  echo "chapter $n: $?"
done
