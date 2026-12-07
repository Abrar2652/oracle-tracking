# Environment

All runs used one shared Linux node without a scheduler: 8 × NVIDIA RTX A5000 (24 GB), 40 CPU cores, PyTorch 2.6 from the cu124 wheel index, CPython 3.12 in a `uv` virtual environment (`.venv`). Detector training and graph-tracker training used the GPUs; every Phase 2 run (the parity tracker, all oracles and all reported-split evaluations) runs on CPU from cached detections.

`environment.lock` is the output of `uv pip freeze` for `.venv`. TrackEval is installed in editable mode from `third_party/TrackEval` after `scripts/setup_third_party.sh` (which also patches its removed NumPy aliases).
