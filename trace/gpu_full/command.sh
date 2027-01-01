# GPU VM issta-g2 (NVIDIA L4). Original code, unmodified. venv: Python 3.10, requirements.txt + torch==2.0.1 torchaudio==2.0.2 torchvision==0.15.2 (README) + numpy<2 (E5, #5).
# launched as: bash ~/stata/gpu_launch.sh full (vmfiles/gpu_launch.sh)
# working directory: ~/stata/StatA (upstream @ 2635f9355f9389756064becb5d9ed54c2756809c, unmodified); venv ~/stata/venv (python 3.10, README env + numpy<2)
cd ~/stata/StatA
export PYTHONUNBUFFERED=1
python3 main.py --root_path /home/user/stata/data --dataset dtd --method StatA --backbone vit_b16 --batch_size 64 --num_class_eff_min 1 --num_class_eff_max 4 --n_tasks 1000
