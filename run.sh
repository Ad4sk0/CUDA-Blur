#!/usr/bin/env bash

SCRIPT_DIR=$(realpath "$(dirname "$0")")
EXECUTABLE="$SCRIPT_DIR"/blur.exe

if [ ! -f "$EXECUTABLE" ]; then
    echo "Executable not found. Build the project first"
    exit 1
fi

INPUT_DIR="$SCRIPT_DIR/data"
OUTPUT_DIR="$SCRIPT_DIR/data_output"

mkdir -p "$OUTPUT_DIR"

RADIUS=10

echo "Applying blur to files in script directory: $INPUT_DIR"
echo "---------------------------------------------"

for file in "$INPUT_DIR"/*; do
    if [ -f "$file" ]; then
        basename="$(basename "$file")"
        filename="${basename%.*}"
        extension="${basename##*.}"

        output_box=$OUTPUT_DIR/$filename-box-blur.$extension
        output_gaussian=$OUTPUT_DIR/$filename-gaussian-blur.$extension

        echo
        echo Processing file $basename with box blur
        $EXECUTABLE $file $output_box --radius $RADIUS --algo BOX_BLUR

        echo
        echo Processing file $basename with box gaussian
        $EXECUTABLE $file $output_gaussian --radius $RADIUS --algo GAUSSIAN_BLUR
    fi
done
