#!/usr/bin/env bash
# Assemble the FigShare deposit for upload.
#
# Produces two artefacts in the current directory:
#   figshare_deposit.zip           inline items (65 MB): vignettes, source data, code, docs
#   03_extracted_vectors.tar.gz    separate companion item (~4.5 GB)
#
# Usage:
#   cd figshare_package/
#   bash package.sh
#
# Requires: zip, tar, sha256sum. Run from the figshare_package/ directory.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Sanity check
for d in 01_vignettes 02_source_data 04_code; do
  if [ ! -d "$d" ]; then
    echo "ERROR: expected $d/ in current directory. Run from figshare_package/."
    exit 1
  fi
done

VECTORS_SRC="$(cd .. && pwd)/data/vectors"
if [ ! -d "$VECTORS_SRC" ]; then
  echo "WARNING: $VECTORS_SRC not found. Skipping vector archive."
  echo "         Populate ../data/vectors/ before running this script if you want the vectors archive."
  SKIP_VECTORS=1
else
  SKIP_VECTORS=0
fi

echo "==> Generating SHA-256 checksums for inline items"
find . -type f \
  ! -name 'CHECKSUMS.txt' \
  ! -name 'figshare_deposit.zip' \
  ! -name '03_extracted_vectors.tar.gz' \
  -exec sha256sum {} \; | sort > CHECKSUMS.txt
echo "    wrote CHECKSUMS.txt ($(wc -l < CHECKSUMS.txt) files)"

echo "==> Building figshare_deposit.zip (inline items)"
rm -f figshare_deposit.zip
zip -rq figshare_deposit.zip \
  README.md \
  MANIFEST.md \
  LICENCE.md \
  CHECKSUMS.txt \
  03_extracted_vectors_MANIFEST.md \
  01_vignettes \
  02_source_data \
  04_code
echo "    wrote figshare_deposit.zip ($(du -h figshare_deposit.zip | cut -f1))"

if [ "$SKIP_VECTORS" -eq 0 ]; then
  echo "==> Building 03_extracted_vectors.tar.gz from $VECTORS_SRC"
  rm -f 03_extracted_vectors.tar.gz
  tar -czf 03_extracted_vectors.tar.gz \
    -C "$(dirname "$VECTORS_SRC")" \
    --transform "s,^vectors,03_extracted_vectors," \
    vectors
  echo "    wrote 03_extracted_vectors.tar.gz ($(du -h 03_extracted_vectors.tar.gz | cut -f1))"
  echo "==> SHA-256 of vector archive"
  sha256sum 03_extracted_vectors.tar.gz
fi

echo ""
echo "==> Done."
echo "    Upload these to FigShare:"
echo "      - figshare_deposit.zip"
if [ "$SKIP_VECTORS" -eq 0 ]; then
  echo "      - 03_extracted_vectors.tar.gz"
fi
echo ""
echo "    On FigShare, use one item per file (both linked to the same"
echo "    project) so that citations can point to individual DOIs."
