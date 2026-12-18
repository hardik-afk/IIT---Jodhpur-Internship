# Group 4 – P2 Dataset Package

This package contains the paired RGB and thermal datasets prepared for the P2 vision work.

## Contents

- **M3T2** contains 674 RGB–thermal image pairs with the original YOLO annotations.
- **BFDD** contains 838 RGB–thermal image pairs, the corresponding segmentation masks and YOLO-format labels derived from those masks.
- The class-count tables show the image and annotation distribution across the dataset splits.
- The pair index links each RGB image to its matching thermal image and annotation.
- The train, validation and test folders are organised by capture date.

## Using the datasets

Each dataset folder contains a `dataset.yaml` file with the RGB image paths, split locations and class names. The thermal image paths are also listed there. For paired RGB–thermal experiments, use the `pair_index.csv` file to load both images with the same image ID.

For BFDD, the original segmentation masks are retained in the `masks` folder. The YOLO labels are stored separately in `labels`.

## Dataset splits

| Dataset | Training pairs | Validation pairs | Test pairs |
|---|---:|---:|---:|
| M3T2 | 412 | 136 | 126 |
| BFDD | 357 | 257 | 224 |

The splits keep capture dates within a single partition.

## Project use

These datasets are shortlisted public proxy datasets for Group 4's P2 RGB–Thermal Defect Benchmark and Edge Detector work.
