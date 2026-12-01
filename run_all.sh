#!/bin/bash
# Re-run all notebooks in order (each writes its module to src/ and its artefacts to artefacts/).
set -e
cd "$(dirname "$0")"
for nb in 01_merchant_resolution 02_recurrence_detection 03_category_classification 04_income_employer_detection; do
  echo "== $nb"
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/$nb.ipynb
done
