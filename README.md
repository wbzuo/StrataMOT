# StrataMOT

**StrataMOT** builds upon the official [MOTIP](https://github.com/MCG-NJU/MOTIP) (`ffc0e90`, CVPR 2025) framework—following its Deformable DETR detector configuration, pretrained initialization, optimization settings, and training schedules—while introducing:

1. **Decoupled Three-Layer Identity Memory** (`models/stratamot/`):
   - **L1 Recurrent Memory**: decoupled GRU identity state with a differentiable clean-residual writeback gate protecting query, history features, velocity, and box coordinates (`CLEAN_GATE_BOX`).
   - **L2 Temporal Memory**: geometry-keyed causal historical attention with quality readout, grace-period Clean Anchor (`T_grace=200`), and sparse detection-conditioned history reading.
   - **L3 Dormant Memory**: end-to-end 1-stage RoI-ReID appearance head (`0.81M`, physically isolated from active online association) + frozen pure-visual Dual-EMA read-only dormant identity bank (zero external ReID, zero BatchNorm).
2. **Competition-Aware Motion Association**:
   - Adaptive damped motion prediction, learnable cosine temperature coarse scoring, sparse Top-K bipartite graph with intra-frame Det-Det / Track-Track self-attention, competition-aware Birth/Miss heads, bidirectional row+column CE supervision, and official MOTIP `object-max` assignment (with a `*_hungarian.yaml` Hungarian control).
3. **Hybrid Closed-Loop Identity Learning**:
   - Full-clip `G=6` parallel memory rollout pretraining (`Stage A`) followed by closed-loop predicted-trajectory TBPTT finetuning (`Stage B`), IoU-gated overlap-switch perturbation, and clean-filtered Orth-QSC identity representation learning.

## Design Hygiene
- Official `models/deformable_detr/`, `models/motip/`, and `train.py` remain **100% unmodified** relative to `MCG-NJU/MOTIP@ffc0e90`. Multi-scale backbone features (`C2/C3/C4`) for L3 RoI-ReID are captured externally via PyTorch forward hooks in `models/stratamot/detection_adapter.py`.
- Only minimal environment-compatibility patches are kept outside `stratamot/` (`sys.executable` in `submit_and_evaluate.py`, torchvision `make_params` fallback in `data/transforms.py`, deterministic sorted directory listing in `data/dancetrack.py`).

## Quick Start

```bash
# 1. Build Deformable Attention CUDA ops
cd models/ops && sh make.sh && cd ../..

# 2. Verify repository invariants and CPU unit tests
python tools/lint_repo_invariants.py
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. pytest -q tests/stratamot/

# 3. Run P0 / P1 / P2 experiments (see full runbook in docs/EXPERIMENTS.md)
```

- **Full Experimental Runbook & Copy-Paste Commands**: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)
- **Formal Dataset Configs**: `configs/stratamot/{bft,dancetrack,sportsmot}.yaml`
- **P0 / P1 Experiment Configs**: `configs/stratamot/experiments/`
