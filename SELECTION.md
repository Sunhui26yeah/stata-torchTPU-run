SLUG: `stata`

# SELECTION — StatA (Realistic Test-Time Adaptation of Vision-Language Models, CVPR 2025)

- Paper: https://arxiv.org/abs/2501.03729 (v1, read as HTML)
- Code: https://github.com/MaxZanella/StatA @ `2635f9355f9389756064becb5d9ed54c2756809c` (commit 1 of this repository)
- Target: TPU v5e-1 (`issta-v5e1`, us-south1-a) with TorchTPU 0.3.0. Reference: NVIDIA L4 (`issta-g2`, us-east4-a), original code.

## What the experiments are

StatA is training-free. `main.py` (1) encodes every test image and the class prompts with a frozen CLIP model (fp16 on the GPU), then (2) samples `n_tasks` realistic batches with `BatchSampler` (numpy RNG, seed 1) and, for each batch, runs the StatA transductive solver (10 iterations of Gaussian-likelihood + kNN-Laplacian + anchor-regularized updates) and scores the zero-shot and adapted predictions. It prints two numbers, averaged over tasks: `ZERO-shot Accuracy` (CLIP) and `FINAL Accuracy` (StatA). There is no training loss, no checkpoint, and no intermediate evaluation; the only per-run artefacts besides the log are the cached feature tensors `caches/<dataset>/test_f.pt`, `test_l.pt`.

The headline claim (abstract, Table 1, Table 2): StatA improves on zero-shot CLIP in *every* realistic scenario, in particular when a batch contains only a few of the classes (where other transductive methods collapse).

## Candidates

All rows use `main.py` with ViT-B/16 (the paper's backbone). Time = estimate for one full run on one accelerator (Table 3: CLIP inference dominates; ImageNet 50k images ≈ 5 min on an RTX 3090, StatA ≈ seconds per batch).

| # | Scenario (paper) | Dataset (test size) | Paper CLIP → StatA | Est. run time | Fits v5e-1 (16 GB) | Script | Data availability |
|---|---|---|---|---|---|---|---|
| 1 | Table 1(a) Very Low, B=64, K_eff 1–4, 1000 tasks | **DTD** (1,692, 47 cl.) | 43.5 → 46.1 | < 10 min | yes (ViT-B/16 fp16 ≈ 0.3 GB, features 1692×512) | `scripts/StatA_batch.sh` (first loop) | robots.ox.ac.uk tarball (625 MB, HTTP 200) + split JSON on Google Drive (HTTP 200) |
| 2 | same, Very Low | EuroSAT (8,100, 10 cl.) | 48.3 → 56.8 | < 10 min | yes | same | official URL `madm.dfki.de` unreachable (HTTP 000), Zenodo mirror rate-limited (HTTP 429) |
| 3 | same, Very Low | Oxford Pets (3,669, 37 cl.) | 89.1 → 95.5 | < 10 min | yes | same | 792 MB tarball OK; TPU VM disk has 5.7 GB free |
| 4 | Table 1(c) All classes, B=-1 | DTD | 43.5 → 48.4 | < 5 min | yes | same (third loop) | as #1 |
| 5 | Table 1(a), any scenario | ImageNet (50,000) | 66.6 → 72.9 | ≈ 15–30 min | yes | same | needs ImageNet registration; `main.py` ImageNet branch uses an undefined `cfg` (crashes as shipped) |
| 6 | Table 2 online, B=128, γ=0.01, 100 tasks | DTD | 43.5 → 46.8 | < 10 min | yes | `scripts/StatA_online.sh` | as #1; `OnlineSampler` uses an unseeded `np.random.default_rng()` → GPU and TPU would see different streams |

## Chosen: candidate 1 — DTD, Very Low (B=64, K_eff ∈ [1,4]), 1000 tasks

Rationale: the "Very Low" batch scenario is the paper's signature setting (Table 1(a), Fig. 1 of the README: few effective classes per batch, where Dirichlet/ZLaP/TransCLIP degrade and StatA still improves), it has a per-dataset number in Table 1(a), and the repository ships the exact command in `scripts/StatA_batch.sh`. A full run is a few minutes on one accelerator and trivially fits 16 GB. DTD is chosen over EuroSAT (larger reported gain) because EuroSAT's official download is dead and its mirror rate-limits, and over Pets/ImageNet for disk space and registration. Batch (not online) mode is chosen because `BatchSampler` draws from the seeded global numpy RNG, so the GPU and TPU runs evaluate exactly the same 1000 batches — which makes a tight cross-hardware comparison possible; the online sampler is unseeded.

### Exact command (from `scripts/StatA_batch.sh`, batch_size 64, first K_eff pair)

```bash
python3 main.py --root_path "$DATA" --dataset dtd --method StatA --backbone vit_b16 \
                --batch_size 64 --num_class_eff_min 1 --num_class_eff_max 4 --n_tasks 1000
```

Hyperparameters (all repository defaults, `main.py::get_arguments` / `get_hp`): seed 1; alpha 1.0; lambda_y_hat 1; lambda_laplacian 1.0; n_neighbors 3; hard beta (`soft_beta` False); max_iter 10; CLIP ViT-B/16 in fp16 (the GPU path of `clip.load`), solver in fp32 (`.float()` in `StatA_solver`); feature-extraction loader batch 64, 8 workers; template `'{} texture'`; evaluation set = DTD test split of `split_zhou_DescribableTextures.json` (1,692 images). `$DATA/DTD/` holds `images/` and the split JSON (the code reads `root/DTD`, upper case).

- **Smoke caps:** `--n_tasks 50` (the first 50 of the 1000 batches, identical indices because the sampler is seeded). Everything else unchanged. There is no checkpoint or separate evaluation step; the smoke run exercises every code path of the full run (model download/load, text encoding, full feature extraction, sampler, solver, scoring).
- **Full:** the command above, unmodified.
- dtype on TPU: CLIP stays fp16 as on the GPU (it must not fall into `clip.load`'s CPU branch, which casts to fp32); solver fp32.

## Consistency criteria (Part A.3) — fixed before the first TPU run

Reference: one GPU full run of the original code on the L4 with the same seed (1). The two runs see the same 1000 batches, so differences come only from numerics (fp16 CLIP kernels, matmul/top-k/exp implementations), which can flip the prediction of a sample close to a decision boundary or change a kNN neighbour.

Full run (all must pass):

| ID | Metric | Threshold | Justification |
|---|---|---|---|
| F1 | `FINAL Accuracy` (StatA, mean over 1000 tasks), \|TPU − GPU\| | ≤ 0.5 points | Table 1(a) reports one decimal; StatA's gain over CLIP on DTD Very Low is +2.6 points (43.5 → 46.1) and the average gain in this column is +5.2. A 0.5-point band is under 1/5 of the effect being claimed and is about 0.3 flipped samples per 64-sample batch on average — far more than fp16-level feature noise should cause, far less than any real behavioural change. |
| F2 | `ZERO-shot Accuracy` (CLIP), \|TPU − GPU\| | ≤ 0.3 points | Pure fp16 CLIP inference on identical images; only near-tie predictions may flip. Tighter than F1 because no iterative solver amplifies differences. |
| F3 | TPU `FINAL − ZERO-shot` (StatA gain) | ≥ +1.3 points | Half of the paper's +2.6-point DTD gain (Table 1(a)): the headline effect — StatA improves over CLIP in the Very Low scenario — must reproduce on the TPU. |
| F4 | Outputs | the "Final Results" block with both accuracies printed, finite, exit 0 | A.1 |

Informational (not pass/fail): each run's accuracies vs the paper (43.5 / 46.1), and the cosine similarity between the TPU and GPU cached image features (`test_f.pt`).

Smoke check (50 tasks; looser because 50 tasks average over fewer samples, one flip = 1/64/50 ≈ 0.03 pt but solver divergence on a batch can move that batch by several points):

| ID | Metric | Threshold |
|---|---|---|
| S1 | `FINAL Accuracy` \|TPU − GPU\| | ≤ 2.0 points |
| S2 | `ZERO-shot Accuracy` \|TPU − GPU\| | ≤ 1.0 point |
| S3 | Outputs | both accuracies printed, finite, exit 0 |
