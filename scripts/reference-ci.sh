#!/bin/sh
set -eu
npm run models
python -m unittest discover -s tests/reference -v
python -u -m reference.benchmark
python -u -m reference.candidates
