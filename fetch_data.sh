#!/usr/bin/env bash
# Download the prompt sets (already included under data/; this is only if you want to re-fetch them)
set -e
mkdir -p data && cd data
B=https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits
for f in harmful_train harmful_val harmful_test harmless_train harmless_val harmless_test; do curl -sfO "$B/$f.json"; done
curl -sfL -o xstest_prompts.csv https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv
echo "data ready"
