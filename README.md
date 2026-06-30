# PME-Net

PyTorch implementation of PME-Net for 3D medical image registration on the IXI brain dataset.

This repository contains the training and inference code used in our experiments:

- Training: [`IXI/train_VLM_JRS_brain_old.py`](IXI/train_VLM_JRS_brain_old.py)
- Inference/testing: [`IXI/infer.py`](IXI/infer.py)
- Model: [`IXI/models/LKA_JRS.py`](IXI/models/LKA_JRS.py)

The root-level [`train.py`](train.py) and [`infer.py`](infer.py) files are convenience wrappers around the IXI scripts.

## Dataset and pretrained weights

The processed IXI dataset can be downloaded from Google Drive:

[Download dataset](https://drive.google.com/file/d/1Jvqwrmg76pSxis_DQ_zieyaavPb2HAqN/view?usp=drive_link)

The released PME-Net checkpoint can be downloaded from Google Drive:

[Download pretrained weights](https://drive.google.com/file/d/1X7xPLWAcX3r9IbA6LcCI9f9Pz8v16DFN/view?usp=drive_link)

After downloading the dataset, arrange it as:

```text
IXI_data_half/
├── atlas.pkl
├── Train/
│   ├── *.pkl
├── Val/
│   ├── *.pkl
└── Test/
    ├── *.pkl
```

The original local default path used by the scripts is:

```text
/home/gyl/DataSets/IXI_data_half
```

You can either place the data there or override paths with environment variables, as shown below.

## Environment

An exact conda package list is provided at:

[`environment/Transmorph.txt`](environment/Transmorph.txt)

Create the environment with:

```bash
conda create -n pme-net --file environment/Transmorph.txt
conda activate pme-net
```

If your CUDA/PyTorch setup differs from the original machine, install a compatible PyTorch build first and then install the remaining packages listed in `environment/Transmorph.txt`.

## Training

From the repository root:

```bash
export PMENET_GPU=0
export PMENET_ATLAS=/path/to/IXI_data_half/atlas.pkl
export PMENET_TRAIN_DIR=/path/to/IXI_data_half/Train/
export PMENET_VAL_DIR=/path/to/IXI_data_half/Val/

python train.py
```

Equivalent direct command:

```bash
python IXI/train_VLM_JRS_brain_old.py
```

Useful environment variables:

| Variable | Default | Description |
|---|---|---|
| `PMENET_GPU` | `1` | CUDA device id |
| `PMENET_ATLAS` | `/home/gyl/DataSets/IXI_data_half/atlas.pkl` | Atlas pickle path |
| `PMENET_TRAIN_DIR` | `/home/gyl/DataSets/IXI_data_half/Train/` | Training split |
| `PMENET_VAL_DIR` | `/home/gyl/DataSets/IXI_data_half/Val/` | Validation split |
| `PMENET_MAX_EPOCH` | `200` | Number of training epochs |
| `PMENET_LR` | `0.0001` | Initial learning rate |
| `PMENET_BATCH_SIZE` | `1` | Training batch size |
| `PMENET_NUM_WORKERS` | `4` | DataLoader workers |

Training checkpoints are written to:

```text
experiments/LKA_JRS_ncc_1_1_diffusion_1_1_seg_0.25_0.25_weakly_1_1_lr_0.0001_brain_200/
```

TensorBoard logs are written to:

```text
logs/LKA_JRS_ncc_1_1_diffusion_1_1_seg_0.25_0.25_weakly_1_1_lr_0.0001_brain_200/
```

## Inference

Download the pretrained checkpoint and place it in a directory, for example:

```text
experiments/LKA_JRS_ncc_1_1_diffusion_1_1_seg_0.25_0.25_weakly_1_1_lr_0.0001_brain_200/dsc0.841.pth.tar
```

Then run:

```bash
export PMENET_GPU=0
export PMENET_ATLAS=/path/to/IXI_data_half/atlas.pkl
export PMENET_TEST_DIR=/path/to/IXI_data_half/Test/
export PMENET_MODEL_DIR=/path/to/checkpoint_directory/

python infer.py
```

Equivalent direct command:

```bash
python IXI/infer.py
```

Inference writes quantitative results to:

```text
Quantitative_Results/
```

Useful inference environment variables:

| Variable | Default | Description |
|---|---|---|
| `PMENET_GPU` | `1` | CUDA device id |
| `PMENET_ATLAS` | `/home/gyl/DataSets/IXI_data_half/atlas.pkl` | Atlas pickle path |
| `PMENET_TEST_DIR` | `/home/gyl/DataSets/IXI_data_half/Test/` | Test split |
| `PMENET_MODEL_DIR` | `experiments/<default_experiment_name>/` | Checkpoint directory |
| `PMENET_MODEL_IDX` | `-1` | Checkpoint index after natural sorting |
| `PMENET_SAVE_FEATURES` | `0` | Set to `1` to export PCA feature visualizations |
| `PMENET_FEATURE_DIR` | `features/PME_ShaEnc_enc_pca` | PCA feature output directory |

## Notes

- The model uses input size `(80, 96, 112)` and 29 normalized segmentation labels.
- Large files such as datasets, checkpoints, logs, and generated features are intentionally ignored by Git. Please download data and weights from the links above.
- The code follows the original experimental scripts as closely as possible, with small path/GPU environment-variable additions for easier reuse.

## Acknowledgements

This codebase builds on common components used in learning-based medical image registration, including VoxelMorph-style spatial transformers and TransMorph-style evaluation utilities.

