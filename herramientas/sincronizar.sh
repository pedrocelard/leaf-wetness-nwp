#!/usr/bin/env bash
# Copies the files listed in ficheros.txt from the development project into this repository.
#   bash herramientas/sincronizar.sh /path/to/development/project
set -euo pipefail
ORIGEN="${1:?usage: sincronizar.sh <development project root>}"
DESTINO="$(cd "$(dirname "$0")/.." && pwd)"
grep -v '^\s*#' "$DESTINO/herramientas/ficheros.txt" | grep -v '^\s*$' | while read -r f; do
  mkdir -p "$DESTINO/$(dirname "$f")"
  cp "$ORIGEN/$f" "$DESTINO/$f"
done
git -C "$DESTINO" status --short
