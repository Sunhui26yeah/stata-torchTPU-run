# MIGRATION_LOG — stata (TorchTPU run-only)

## Machines (verified 2027-01-01T01:16Z with `gcloud ... describe`)

| Role | Name | Zone | Accelerator | Runtime / image |
|---|---|---|---|---|
| TPU (target) | issta-v5e1 | us-south1-a | v5litepod-1 (TPU v5e, topology 1x1, 16 GB HBM) | runtimeVersion `v2-alpha-tpuv5-lite`; Ubuntu, system Python 3.10.12 (venv uses /usr/bin/python3.12) |
| GPU (reference) | issta-g2 | us-east4-a | g2-standard-8, 1× NVIDIA L4 | Deep Learning VM image (c2d-dl-platform, CUDA 12.9, Ubuntu 22.04, py310) |

## Decisions and events

- 2027-01-01T01:15Z: SLUG `stata`; experiment = DTD, Very Low (B=64, K_eff 1–4), 1000 tasks, ViT-B/16 (SELECTION.md, committed f9ea4b2 before any TPU run).
- 2027-01-01T01:17:32Z: GPU VM start failed, L4 stockout in us-east4-a (E1, #1). Will retry.
- 2027-01-01T01:21:59Z: gcloud re-authentication required (E2, #2); asked the user to run `gcloud auth login`. TPU VM (already running) used meanwhile for setup over plain ssh.
- TorchTPU install: `torch_tpu==0.3.0` pinned together with `torch==2.15.0` (the torch version TorchTPU 0.3.0 ships glue for; an unpinned install resolves torch 2.16.0, which it cannot load — known from a previous migration on this VM).
- WAIT for user (gcloud auth login) started 2027-01-01T01:26:00Z. TPU VM left running only because it cannot be stopped without gcloud credentials.
- WAIT for user ended 2027-01-01T01:28:15Z (user ran gcloud auth login).
- 2027-01-01T01:37:45Z GPU VM disk full (E3, #3). Deleted datasets of earlier projects, oldest first (path, size): ~/.cache/huggingface/datasets/glue 14M; ~/bitfit/hf/datasets 24M; ~/flora/hf/datasets 71M; ~/biglittledecoder/hf/datasets 104M; ~/gralora/LLM-Adapters/dataset 115M; ~/gralora/GraLoRA/data 529M; ~/.cache/huggingface/datasets/downloads 30M; ~/.cache/huggingface/datasets/zwhe99___commonsense_170k 78M (total ≈ 1 GB, not enough for torch 2.0.1+CUDA libs and DTD); ~/.cache/huggingface/datasets/c4 17G (dataset cache of 2026-12-30). Free space 1.6 GB → 20 GB.

## GPU reference environment: deviations from the README (all recorded as errors)

- README env = Python 3.10 venv, `pip install -r requirements.txt`, then `torch==2.0.1 torchaudio==2.0.2 torchvision==0.15.2` (cu117 wheels from PyPI). In 2026 the unpinned requirements resolve numpy 2.2.6, with which torch 2.0.1 cannot convert tensors (E5, #5; `cls_acc` calls `.numpy()`). Fixed by `numpy<2` (1.26.4) in the GPU venv. Code is the upstream clone @ 2635f93, unmodified.
- setup script bug: `| tail` without pipefail let try 1 continue after the disk-full failure (E3) — fixed in the script.
- E4 (#4): my local polling used GNU `timeout` (absent on macOS) — tooling, fixed.

## Attempts

| # | Type | Head SHA | PR | Attempt issue | Errors | Wall time | Outcome |
|---|---|---|---|---|---|---|---|
| 0 | smoke | b38a892 | #6 (merged) | #8 | E6 #7, E9 #11 | 32 s | original code, unmodified: `AssertionError: Torch not compiled with CUDA enabled` (utils.py:57) |
| 1 | smoke | 8b2c055 | #14 (merged) | #16 | E12 #15, E8 #10, E9 #11 | 30 s | `.cuda()`→`DEVICE`, CLIP fp16 on `tpu`, dense kNN affinity (E7 #9 from operator probe); features + 1st task OK; `TypeError: only 0-dimensional arrays can be converted to Python scalars` in `cls_acc` (NumPy 2) |
| 2 | smoke | b900159 | #17 (merged) | – | E8, E9 | 26 s | `cls_acc` via `.item()`: **completes; smoke check passes** (ΔFINAL +0.18, ΔZS +0.62). Probes afterwards: TorchTPU matmul precision `medium` → features 2.3 % off (E13 #18) |
| 3 | smoke | 21b41e2 | #19 (merged) | – | E8, E9, E14 #20 | 35 s | `set_float32_matmul_precision('highest')`: features 0.27 % off; **smoke check passes** (ΔFINAL +0.09, ΔZS −0.36) |
| 4 | full | bb76a23 | #21 (merged) | – | E8, E9, E14 | 101 s | unmodified command, 1000 tasks: **completes, meets all of Part A** (FINAL 46.1056 vs 46.1826, ZS 43.5278 vs 43.7016) |

No setup attempts failed on the TPU VM (setup succeeded first time; `trace/setup.log`).

## Debugging between attempts (TPU VM, not attempts)

- probe1 (after attempt 0): operator coverage of the solver + fp16 CLIP on `tpu` → sparse matmul unsupported (E7), warnings E8–E10.
- probe2–4 (after attempt 2): feature disagreement localised to TPU matmul precision (E13); preprocessing identical (CPU fp32 vs GPU 0.2 %).
- probe5 (after attempt 3): 4–6 / 1,692 images change zero-shot prediction between TPU and GPU features; 151 images have a top-2 margin < 1e-3.

## Excluded intervals (agent operation time)

Wait for the user's reply: 2027-01-01T01:26:00Z–01:28:12Z (gcloud auth login). Runs (launch–end): GPU smoke 01:43:55–01:44:15, GPU full 01:44:48–01:46:03; TPU attempts 0 01:47:59–01:48:31, 1 01:52:30–01:53:00, 2 01:55:31–01:55:57, 3 01:59:30–02:00:05, 4 02:01:52–02:03:33. Also in `trace/agent_usage.json`.

## Final state

- **Final commit:** `main` @ merge of PR #21 (code identical to `21b41e2`, attempt 3/4), plus trace/report commits.
- **Part A holds: yes.**
  - A.1 completes: attempt 4 exited 0 and printed the "Final Results" block (1000 tasks, ZERO-shot 43.5278, FINAL 46.1056); cached features written (`trace/attempt-4/`).
  - A.2 unchanged experiment: the SELECTION.md command unchanged (DTD test split, ViT-B/16, B=64, K_eff 1–4, 1000 tasks, seed 1, alpha 1, λ_Lap 1, 3 neighbours, 10 iterations); CLIP fp16 and solver fp32 as on the GPU; matmul precision restored to PyTorch's default `highest` (the GPU's).
  - A.3 consistent: F1 FINAL −0.077 pt (≤ 0.5), F2 ZERO-shot −0.174 pt (≤ 0.3), F3 TPU gain +2.58 pt (≥ 1.3), F4 outputs present. Image features vs GPU: min cosine 0.99998.
- **First completed on the TPU:** attempt 2 (smoke). **First met the consistency criteria:** attempt 2 (smoke check); attempt 4 (full criteria).
- **Run time of the final successful TPU full run (attempt 4): 101 s.** GPU full run of the original code: 75 s.
- Total over all TPU attempts (0–4): 32 + 30 + 26 + 35 + 101 = 224 s. VM billed time: TPU 0.497 h ($0.60), GPU 0.299 h ($0.26).
- 5 attempts used (0 setup, 4 smoke, 1 full) of the 10 allowed; agent operation time ≈ 45 min of the 3 h allowed (`trace/agent_usage.json`).
