# Exploration scripts (Phase 1)

One-off investigation scripts that produced the evidence sheets in
`ml/reports/phase1/review_sheets/explore_*.jpg`. Kept for provenance; the production pipeline is
`ml/preprocessing/run_phase1.sh`. Run from the repo root with `.venv/bin/python -I <script>`.

| Script | Question it answered | Outcome |
|---|---|---|
| explore1.py | What are pHash-identical pairs and border "adjacency" matches? | Re-encoded copies; adjacency matches were mirror images |
| explore2.py | Which dihedral transforms occur as copies? | identity, flip_lr, flip_tb, rot180; no 90° rotations |
| explore3.py | Pixel MAE per pHash distance band | Copies MAE ~1-3, non-copies >= ~11; shifted overlaps exist |
| explore4.py | Overlap MAE bands; residual tile candidates | MAE unreliable on flat surfaces; tile candidates coincidental |
| explore5-7.py | NCC bands with/without MAE bound | NCC >= 0.80 separates overlaps; exposure-shifted pairs need no MAE bound |
