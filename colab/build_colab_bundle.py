"""Generate Google Colab notebook (RK6_3F_Smooth_RL.ipynb) and self-contained zip bundle."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
COLAB_DIR = ROOT_DIR / "colab"
NOTEBOOK_PATH = COLAB_DIR / "RK6_3F_Smooth_RL.ipynb"
BUNDLE_PATH = COLAB_DIR / "rk6_3f_colab_bundle.zip"


def _md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def _code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def build_notebook() -> Path:
    """Create the 7-stage Turkish/English Google Colab training & preview notebook."""
    cells = [
        _md_cell(
            """# RK6-3F Two-Stage Smooth RL Trainer (Google Colab GPU + MuJoCo)

Bu defter **RK6-3F** (6-eksenli masaüstü robot kolu + 3 parmaklı tutucu) için **iki aşamalı yumuşak (minimum-jerk + düşük jerk cezalı PPO)** politika eğitir:
- **Faz 0:** Quintic minimum-jerk öğretmen ile Behavior Cloning ön ısıtma (`SmoothActionFilter` üzerinden)
- **Aşama 1 (`Stage 1`):** Yumuşak 3D hedef takibi (statik + hareketli Lissajous hedefleri)
- **Aşama 2 (`Stage 2`):** Domain Randomization ile dinamik Pick-and-Place (+ %20 Reach tekrarı)

Eğitim bitince indirilen `rk6_smooth_policy.pt` dosyasını yerel bilgisayarda `rl/checkpoints/rk6_smooth_policy.pt` yoluna bırakarak **Isaac Sim 6.2** ve **UE 5.8.4** dijital ikizinde sıfır-ayar (*zero-shot*) çalıştırabilirsiniz."""
        ),
        _md_cell("## 1. GPU Kontrolü ve Bağımlılık Kurulumu"),
        _code_cell(
            """!nvidia-smi
!pip -q install mujoco imageio[ffmpeg] matplotlib"""
        ),
        _md_cell("## 2. `rk6_3f_colab_bundle.zip` Yükle / Aç"),
        _code_cell(
            """import os, zipfile
from pathlib import Path

if not Path('rl/train_colab.py').exists():
    if not Path('rk6_3f_colab_bundle.zip').exists():
        from google.colab import files
        print('Lütfen yerel colab/rk6_3f_colab_bundle.zip dosyasını seçip yükleyin...')
        files.upload()
    with zipfile.ZipFile('rk6_3f_colab_bundle.zip', 'r') as zf:
        zf.extractall('.')
print('Çalışma dizini hazır:', sorted(os.listdir('.')))"""
        ),
        _md_cell("## 3. MuJoCo Sim2Sim 5-Poz FK Parite & Fizik Testi"),
        _code_cell(
            """import os
os.environ['MUJOCO_GL'] = 'egl'
!python tests/test_mujoco_parity.py"""
        ),
        _md_cell("## 4. İki Aşamalı Smooth Eğitim (BC Warm-Start + Stage 1 Reach PPO + Stage 2 Pick-and-Place PPO)"),
        _code_cell(
            """# PRESET seçimi:
# 'FAST_T4'     (~10-14 dk T4 GPU): 180 BC demo, 120k Stage 1, 240k Stage 2
# 'FULL_L4_A100' (~20-25 dk L4/A100): 240 BC demo, 180k Stage 1, 450k Stage 2
PRESET = 'FAST_T4'  # @param ['FAST_T4', 'FULL_L4_A100']

if PRESET == 'FULL_L4_A100':
    !python rl/train_colab.py --backend mujoco --bc-demos 240 --bc-epochs 40 --stage1-steps 180000 --stage2-steps 450000 --num-envs 8 --out-dir rl/checkpoints
else:
    !python rl/train_colab.py --backend mujoco --bc-demos 180 --bc-epochs 35 --stage1-steps 120000 --stage2-steps 240000 --num-envs 8 --out-dir rl/checkpoints"""
        ),
        _md_cell("## 5. Eğitim Grafikleri (Loss, Return, Başarı Oranı ve Jerk Yumuşaklığı)"),
        _code_cell(
            """from IPython.display import Image, display
display(Image(filename='rl/checkpoints/training_curves.png'))"""
        ),
        _md_cell("## 6. Eğitilen Politikayı MuJoCo'da Canlı Test Et & Video Önizleme Oluştur"),
        _code_cell(
            """import torch, imageio, numpy as np
from IPython.display import HTML, display
from base64 import b64encode
from rl.policy import load_policy
from rl.rk6_mujoco_env import RK6MuJoCoEnv

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model, norm, meta = load_policy('rl/checkpoints/rk6_smooth_policy.pt', device=device)
print('Loaded policy meta:', meta)

frames = []
for task_name, steps in [('reach', 140), ('pick_place', 210)]:
    env = RK6MuJoCoEnv(task=task_name, domain_rand=False)
    obs, _ = env.reset(seed=12)
    for _ in range(steps):
        obs_n = torch.from_numpy(norm.normalize(obs)).unsqueeze(0).to(device)
        act, _, _ = model.act(obs_n, deterministic=True)
        obs, rew, term, trunc, info = env.step(act.squeeze(0).cpu().numpy())
        frames.append(env.render_rgb(width=640, height=480))
        if term or trunc:
            break

mp4_path = 'rl/checkpoints/rk6_colab_preview.mp4'
imageio.mimsave(mp4_path, frames, fps=30)
data_url = 'data:video/mp4;base64,' + b64encode(open(mp4_path, 'rb').read()).decode()
display(HTML(f'<video width=640 controls autoplay loop><source src="{data_url}" type="video/mp4"></video>'))"""
        ),
        _md_cell("## 7. `rk6_smooth_policy.pt` Checkpoint Dosyasını İndir (Yerel Isaac Sim & UE5 İçin)"),
        _code_cell(
            """from google.colab import files
files.download('rl/checkpoints/rk6_smooth_policy.pt')
print('İndirilen dosyayı yerel projede rl/checkpoints/rk6_smooth_policy.pt içine kopyalayın!')"""
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    NOTEBOOK_PATH.write_text(json.dumps(nb, indent=2, ensure_ascii=False))
    print(f"[COLAB] Wrote notebook -> {NOTEBOOK_PATH}")
    return NOTEBOOK_PATH


def build_bundle() -> Path:
    """Package minimal self-contained RL + MuJoCo + kinematics codebase into rk6_3f_colab_bundle.zip."""
    include_paths = [
        Path("cad/parameters.py"),
        Path("cad/export/bom_and_inertia.json"),
        Path("control/kinematics.py"),
        Path("control/pick_and_place.py"),
        Path("rl/__init__.py"),
        Path("rl/policy.py"),
        Path("rl/build_mujoco_model.py"),
        Path("rl/rk6_mujoco_env.py"),
        Path("rl/kinematic_env.py"),
        Path("rl/train_colab.py"),
        Path("rl/rk6_3f.xml"),
        Path("tests/test_mujoco_parity.py"),
    ]
    mesh_files = sorted((ROOT_DIR / "rl" / "meshes").glob("*.obj"))
    assert mesh_files, "Missing rl/meshes/*.obj! Run rl/build_mujoco_model.py first."

    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BUNDLE_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in include_paths:
            full = ROOT_DIR / rel
            assert full.exists(), f"Missing bundle file: {full}"
            zf.write(full, arcname=str(rel))
        for mf in mesh_files:
            zf.write(mf, arcname=f"rl/meshes/{mf.name}")
        # Ensure explicit package init markers inside bundle
        for pkg_init in ("cad/__init__.py", "control/__init__.py"):
            p = ROOT_DIR / pkg_init
            if p.exists():
                zf.write(p, arcname=pkg_init)
            else:
                zf.writestr(pkg_init, "")
    size_kb = BUNDLE_PATH.stat().st_size / 1024.0
    print(f"[COLAB] Wrote bundle -> {BUNDLE_PATH} ({size_kb:.1f} KB)")
    return BUNDLE_PATH


if __name__ == "__main__":
    build_notebook()
    build_bundle()
