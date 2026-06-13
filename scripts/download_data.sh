#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="$(dirname "$0")/../data"
ZIP_URL="https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
ZIP_FILE="$DATA_DIR/UCI_HAR.zip"

mkdir -p "$DATA_DIR"

echo "[1/3] Downloading UCI HAR Dataset..."
wget -q --show-progress -O "$ZIP_FILE" "$ZIP_URL" || curl -L -o "$ZIP_FILE" "$ZIP_URL"

echo "[2/3] Extracting outer zip..."
unzip -o "$ZIP_FILE" -d "$DATA_DIR"
rm "$ZIP_FILE"

# Handle nested zip (the outer zip contains the real dataset as another zip)
INNER_ZIP=$(find "$DATA_DIR" -name "*.zip" 2>/dev/null | head -1)
if [ -n "$INNER_ZIP" ]; then
    echo "[2.5/3] Extracting inner dataset zip..."
    unzip -o "$INNER_ZIP" -d "$DATA_DIR"
    rm "$INNER_ZIP"
fi

echo "[3/3] Cleaning up..."
rm -rf "$DATA_DIR/__MACOSX" 2>/dev/null || true
find "$DATA_DIR" -name ".DS_Store" -delete 2>/dev/null || true
find "$DATA_DIR" -name "*.names" -delete 2>/dev/null || true

echo "Done. Files in $DATA_DIR:"
ls -lh "$DATA_DIR"/*.txt
