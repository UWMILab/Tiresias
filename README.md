<h1 align="center">
  <img src="icon.png" alt="Tiresias Logo" height="92"><br>
  Tiresias: A Benchmark and Agent for<br>Language-Guided Planning with World Models
</h1>

<p align="center">
  Fengyi Wu<sup>1,*</sup>,
  Yifei Dong<sup>1,*</sup>,
  Yetong Sha<sup>1,*</sup>,
  Lingdong Kong<sup>1</sup>,
  Qiyu Hu<sup>1</sup>,<br>
  Bohan Xiong<sup>1</sup>,
  Qi Dai<sup>2</sup>,
  Ruixiang Tang<sup>3</sup>,
  Jiachen Li<sup>4</sup>,
  Zhi-Qi Cheng<sup>1,†</sup><br>
  <img src="assets/affiliations/washington.svg" alt="1. University of Washington">
  <img src="assets/affiliations/microsoft.svg" alt="2. Microsoft Research">
  <img src="assets/affiliations/rutgers.svg" alt="3. Rutgers University">
  <img src="assets/affiliations/georgia-tech.svg" alt="4. Georgia Institute of Technology"><br>
  <sub><sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>†</sup>Corresponding author</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.10392">
    <img src="https://img.shields.io/badge/arXiv-2611.10392-b31b1b?style=flat-square&amp;logo=arxiv&amp;logoColor=white" alt="arXiv: 2611.10392">
  </a>
  <img src="https://img.shields.io/badge/Project-Coming_Soon-1f6feb?style=flat-square" alt="Project page: coming soon">
  <a href="https://huggingface.co/datasets/fly1113/Tiresias-Bench">
    <img src="https://img.shields.io/badge/Hugging_Face-Tiresias--Bench-ffd21e?style=flat-square&amp;logo=huggingface&amp;logoColor=black" alt="Tiresias-Bench on Hugging Face">
  </a><br>
  <a href="#overview">Overview</a> &nbsp;&middot;&nbsp;
  <a href="#installation">Installation</a> &nbsp;&middot;&nbsp;
  <a href="#data">Data</a> &nbsp;&middot;&nbsp;
  <a href="#training">Training</a> &nbsp;&middot;&nbsp;
  <a href="#inference">Inference</a> &nbsp;&middot;&nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="highlight.png">
    <img src="highlight.png" alt="Overview of the Tiresias framework, Tiresias-Bench, and Tiresias-Agent" width="100%">
  </a>
</p>

---

## Overview

**Tiresias** is a framework for language-guided planning with world models across navigation, robotics, 3D gaming, and driving:

- **Tiresias-Bench** unifies 15 datasets across four domains under a shared action interface and evaluation protocol, pairing **142,987 episodes** (~4.4M frames) with **428,961 instructions** in three styles (*Concise*, *Intricate*, and *Landmark-based*).
- **Tiresias-Agent** plans via *selective imagination*: a Language-Conditioned Diffusion Policy (**LDP**) proposes 128 candidate trajectories, a Trajectory Ranker (**Tr-Ranker**) shortlists 8 candidates, a video-pretrained **World Model** imagines their visual consequences, and a Visual Ranker (**V-Ranker**) fuses visual and trajectory scores to select the final plan.

<p align="center">
  <a href="architecture.png">
    <img src="architecture.png" alt="Overview of Tiresias-Agent: LDP training, World Model training, and selective-imagination inference" width="100%">
  </a>
  <br>
  <em>Architecture of <strong>Tiresias-Agent</strong>: (a) LDP training, (b) Wan2.2-based world model training, and (c) two-stage selective-imagination inference.</em>
</p>

### Benchmark Domains

| Domain | CLI `--domain` | Datasets |
| :--- | :--- | :--- |
| **Navigation** | `navigation` | Go Stanford, RECON, SCAND, HuRoN, TartanDrive |
| **Robotics** | `robot` | BridgeData V2, DROID, RT-1, LIBERO |
| **3D Gaming** | `gaming` | Minecraft, CS:GO |
| **Driving** | `driving` | nuScenes, KITTI-360, Waymo, Driving-Dojo |

---

## Installation

### Environment

```bash
git clone https://github.com/UWMILab/Tiresias.git
cd Tiresias
conda env create -f environment.yml
conda activate tiresias
```

### Pretrained Models

1. Download [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B):

```bash
mkdir -p pretrained_models
hf download Wan-AI/Wan2.2-TI2V-5B \
  --local-dir pretrained_models/Wan2.2-TI2V-5B
```

2. Clone the official [DINOv3](https://github.com/facebookresearch/dinov3) repository:

```bash
git clone https://github.com/facebookresearch/dinov3.git \
  pretrained_models/dinov3
```

3. Request access to **ViT-L/16 distilled, LVD-1689M** from [Meta](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/), then download it with the URL provided by Meta:

```bash
mkdir -p pretrained_models/dinov3_weights
wget -c "<DINOv3-download-URL>" \
  -O pretrained_models/dinov3_weights/dinov3_vitl16_pretrain_lvd1689m.pth
```

---

## Data

[Tiresias-Bench](https://huggingface.co/datasets/fly1113/Tiresias-Bench) provides one archive per domain and split. Run the following commands from the repository root. To download just one domain, keep only its name in the outer loop.

```bash
for domain in navigation driving gaming robot; do
  hf download fly1113/Tiresias-Bench --repo-type dataset \
    --include "$domain/*.tar" --local-dir data
  for split in train val_seen val_unseen; do
    tar -xf "data/$domain/$split.tar" -C "data/$domain"
  done
done
```

The extracted data follows this directory layout:

```text
data/
├── navigation/
│   ├── train/
│   │   ├── <trajectory>/
│   │   │   ├── <frame>.jpg
│   │   │   └── traj_data.pkl
│   │   └── ...
│   ├── val_seen/
│   └── val_unseen/
├── driving/
│   └── ...
├── gaming/
│   └── ...
└── robot/
    └── ...
```

Prepare the data for [training](#training) and [inference](#inference). If you downloaded only one domain, replace `all` with its name (e.g., `navigation`).

```bash
python -m scripts.prepare_data --domain all
```

Prepared data is written to `data/processed/<domain>/`.

---

## Training

| Stage | Module | Entry Point | Script | Output Checkpoint |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **LDP** | `ldp/train.py` | `scripts/train_ldp.sh` | `weights/diffusion_policy/<domain>/proposal/LDP.pt` |
| 2 | **World Model** | `lcwm/main.py` | `scripts/train_wm.sh` | `weights/world_model/<domain>/model.safetensors` |
| 3 | **Tr-Ranker** | `rankers/tr_ranker/train.py` | `scripts/train_tr_ranker.sh` | `weights/rankers/<domain>/128_to_8/model.pt` |
| 4 | **V-Ranker** | `rankers/v_ranker/train.py` | `scripts/train_v_ranker.sh` | `weights/rankers/<domain>/8_to_1/model.pt` |

> [!NOTE]
> The commands below use `--domain navigation` as an example. Replace it with `driving`, `gaming`, `robot`, or `all` (outputs are written to separate domain directories). All four training commands also support `--data_ratio` (e.g., `--data_ratio 0.1` trains on 10% of the training set).

### 1. Language Diffusion Policy (LDP)

Prepare the language caches (`train`, `val_seen`, and `val_unseen`) and train the policy:

```bash
python -m ldp.cache_language --domain navigation
bash scripts/train_ldp.sh --domain navigation
```

Checkpoint: `weights/diffusion_policy/navigation/proposal/LDP.pt`.

### 2. World Model (WM)

Export DINOv3 features and train the world model (append `--num-processes 1` for single-GPU training):

```bash
python -m lcwm.datasets.export_features --domain navigation
bash scripts/train_wm.sh --domain navigation
```

Checkpoint: `weights/world_model/navigation/model.safetensors`.

### 3. Trajectory Ranker (Tr-Ranker)

Generate candidate trajectories and labels, then train the Stage-1 ranker (`128 → 8`):

```bash
bash scripts/prepare_tr_ranker.sh --domain navigation
bash scripts/train_tr_ranker.sh --domain navigation
```

Checkpoint: `weights/rankers/navigation/128_to_8/model.pt`.

### 4. Visual Ranker (V-Ranker)

Roll out world-model evidence and labels, then train the Stage-2 visual ranker (`8 → 1`):

```bash
bash scripts/prepare_v_ranker.sh --domain navigation
bash scripts/train_v_ranker.sh --domain navigation
```

Checkpoint: `weights/rankers/navigation/8_to_1/model.pt`.

---

## Inference

`tiresias_inference.py` runs the full **LDP → Tr-Ranker (128 → 8) → World Model → V-Ranker & Score Fusion (8 → 1)** pipeline in two mutually exclusive modes (`--split` or `--input`).

### Prepared Split Mode

Evaluate a complete prepared split (set `--domain` to a specific domain or `all`):

```bash
python tiresias_inference.py \
  --domain navigation \
  --split val_seen \
  --output-root outputs
```

Outputs are written to `outputs/<domain>/<split>/`.

### Custom Trajectory Mode

Run inference on custom trajectories by setting `--input` to a single trajectory directory or a parent directory of trajectories following the layout in [Data](#data):

```bash
python tiresias_inference.py \
  --domain navigation \
  --input YOUR_INPUT_DIRECTORY \
  --output-root outputs
```

This prepares the supplied trajectories, caches their instructions, and writes outputs to `outputs/<domain>/input/`.

### Output Artifacts

Both modes write the following artifacts to `RUN_DIRECTORY` (`outputs/<domain>/<split>/` or `outputs/<domain>/input/`):

```text
RUN_DIRECTORY/
├── candidates_n128.pt        # LDP candidates
├── tr_top8_selection.pt      # Trajectory Ranker scores
├── top8.json                 # Top-8 trajectories
├── initial_observations.json
├── wm_config.json
├── wm_evidence.pt            # World-model evidence
├── fused_top1.json           # Fused Top-1 selection
├── selected_actions.jsonl    # Final action sequence
├── wm_input/
└── videos/                   # Generated rollout videos
```

<details>
<summary>Additional files created in <code>--input</code> mode</summary>

```text
input_queries.json        # LDP inputs created from the custom trajectories
input_planning.jsonl      # Metadata for initial observations and action export
input_wm.jsonl            # Metadata for the final world-model rollout
input_language.pt         # Cached instruction embeddings
input_frames/             # Canonically named context frames
```

</details>

---

## Citation

If you find Tiresias useful in your research, please consider citing:

```bibtex
@article{wu2026tiresias,
  title={Tiresias: A Benchmark and Agent for Language-Guided Planning with World Models},
  author={Wu, Fengyi and Dong, Yifei and Sha, Yetong and Kong, Lingdong and Hu, Qiyu and Xiong, Bohan and Dai, Qi and Tang, Ruixiang and Li, Jiachen and Cheng, Zhi-Qi},
  journal={arXiv preprint arXiv:2611.10392},
  year={2026}
}
```

## Acknowledgments

This codebase builds upon [Wan2.2](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) and [DINOv3](https://github.com/facebookresearch/dinov3). We thank the authors for releasing their models and code.
