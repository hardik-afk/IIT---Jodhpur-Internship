# Group 4 – P2 Dataset Package

This package contains the paired RGB and thermal datasets prepared for the P2 vision work, along with the `desal` dataset viewer and verification tool.

## Contents

- **M3T2** contains 674 RGB–thermal image pairs with the original YOLO annotations.
- **BFDD** contains 838 RGB–thermal image pairs, the corresponding segmentation masks, and YOLO-format labels derived from those masks.
- The class-count tables show the image and annotation distribution across the dataset splits.
- The pair index links each RGB image to its matching thermal image and annotation.
- The train, validation, and test folders are organised by capture date.

## Using the datasets

Each dataset folder contains a `dataset.yaml` file with the RGB image paths, split locations, and class names. The thermal image paths are also listed there. For paired RGB–thermal experiments, use the `pair_index.csv` file to load both images with the same image ID.

For BFDD, the original segmentation masks are retained in the `masks` folder. The YOLO labels are stored separately in `labels`.

### Dataset splits

| Dataset | Training pairs | Validation pairs | Test pairs |
|---|---:|---:|---:|
| M3T2 | 412 | 136 | 126 |
| BFDD | 357 | 257 | 224 |

The splits keep capture dates within a single partition.

### Project use

These datasets are shortlisted public proxy datasets for Group 4's P2 RGB–Thermal Defect Benchmark and Edge Detector work.

---

# desal: RGB-Thermal Dataset Viewer and Checker

A small Python tool that loads and displays sample RGB-thermal image pairs, with YOLO box overlays where available. A `--verify` mode checks that the pairs and annotations are consistent. It has been run on the M3T Façade and BFDD datasets.

## Setup

```bash
pip install numpy pillow matplotlib
```

Download the datasets yourself (they are not included here):

- M3T Facade: https://github.com/oakleyyy414/M3T-facade
- BFDD: https://data.mendeley.com/datasets/9ych7czvyg/1

## Run

Run the commands from the folder containing `desal.py`, and replace the paths with your own.

**View 3 random pairs with boxes (M3T):**

```bash
python desal.py --images "M3T2/images/train" --thermal "M3T2/ir/train" --labels "M3T2/labels/train"
```

**View pairs without labels (BFDD):**

```bash
python desal.py --images "Dataset_1x/RGB" --thermal "Dataset_1x/IR"
```

**Check a whole dataset** (add `--verify`; use `--masks` for BFDD mask folders):

```bash
python desal.py --verify --images "M3T2/images/train" --thermal "M3T2/ir/train" --labels "M3T2/labels/train"
python desal.py --verify --images "Dataset_1x/RGB" --thermal "Dataset_1x/IR" --masks "Dataset_1x/Label" --save bfdd_report.png
```

## Options

| Option | Meaning |
|---|---|
| `--images` | Folder of RGB images (required) |
| `--thermal` | Folder of thermal images, matched to RGB by filename |
| `--labels` | Folder of YOLO `.txt` label files |
| `--masks` | Folder of mask images (used with `--verify`) |
| `--verify` | Print a pairing and annotation report and save a figure |
| `-n` | Number of pairs to display (default 3) |
| `--save` | Save the figure to this file instead of opening a window |

## What `--verify` reports

- RGB and thermal files without a partner, and image sizes.
- An alignment score: true pairs versus shuffled pairs (a heuristic).
- Missing, malformed, out-of-range or tiny YOLO boxes, and empty label files.
- Masks that are missing or differ in size from their image.

Name matching and file coverage cover every file. Size, alignment, and mask-size checks use a random sample of up to 200 pairs.

## Results

| | M3T (train) | BFDD |
|---|---|---|
| Pairs matched by name | 544 / 544 | 838 / 838 |
| Annotations | 7,205 boxes, none malformed or out of range | 838 masks, sampled sizes all match |

## Note

Run it without arguments (for example, with an editor's Run button) and it checks M3T using the paths set at the top of `desal.py` (`DEFAULT_IMAGES`, `DEFAULT_THERMAL`, `DEFAULT_LABELS`). Edit those paths for your computer.
