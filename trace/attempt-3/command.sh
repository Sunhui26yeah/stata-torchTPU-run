# TPU VM issta-v5e1, working directory ~/stata/repo (checkout of 21b41e292411255447331e98b3d37cda30b3967e), venv ~/stata/venv (python 3.12, torch 2.15.0, torch_tpu 0.3.0)
# launched by: bash ~/stata/att_launch.sh 3 smoke 21b41e292411255447331e98b3d37cda30b3967e  (vmfiles/att_launch.sh) which runs: cd ~/stata/repo && bash scripts/tpu/run_tpu.sh smoke
# ---- scripts/tpu/run_tpu.sh at that commit:
#!/bin/bash
# run_tpu.sh smoke|full : the command of SELECTION.md on the TPU VM (TorchTPU venv ~/stata/venv); smoke caps --n_tasks to 50, nothing else
TYPE=$1; N=1000; [ "$TYPE" = smoke ] && N=50
cd ~/stata/repo; . ~/stata/venv/bin/activate
export PYTHONUNBUFFERED=1
set -x
python3 main.py --root_path ~/stata/data --dataset dtd --method StatA --backbone vit_b16 \
                --batch_size 64 --num_class_eff_min 1 --num_class_eff_max 4 --n_tasks $N
