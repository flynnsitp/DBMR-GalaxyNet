# DBMR-GalaxyNet

DBMR-GalaxyNet is a framework for fine-grained galaxy morphology classification. It combines multi-scale visual features, rotation-aware feature adaptation, and an optional structural-parameter prediction branch.

## Training

Configure dataset paths and experiment settings in a YAML file, then run:

```bash
python train.py --cfg ./config/config_ten.yaml
```

The dataset root must follow the ImageFolder layout:

```text
dataset_root/
  train/<class_name>/*
  val/<class_name>/*
  test/<class_name>/*
```

## Dataset Split

For a ten-class dataset stored as class subdirectories without train/validation/test splits, create a deterministic per-class 8:1:1 split with:

```bash
python preprocess/split_dataset_ten_class.py \
  --source-root /path/to/unsplit_dataset \
  --output-root /path/to/split_dataset \
  --seed 2026
```

## Structural Parameters

Generate morphology-based structural parameters for a split dataset with:

```bash
python preprocess/gen_morphology_features.py \
  --input_path /path/to/split_dataset
```
