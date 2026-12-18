# P2 Datasets

This folder contains the download information for the paired RGB-thermal datasets used in Group 4's P2 project, **RGB-Thermal Defect Benchmark and Edge Detector**.

The image archives are stored separately from this GitHub repository because of their size. Use the shared links below to download the datasets.

## Dataset downloads

| Dataset | Contents | Download |
|---|---|---|
| M3T2 | 674 matched RGB and thermal image pairs, with YOLO annotations | https://drive.google.com/drive/folders/1ral9kYvBIX1rU_7ZrmlORUlMqn1sHbLw?usp=drive_link |
| BFDD working copy | 838 matched RGB and thermal image pairs, with segmentation masks and converted YOLO labels | https://drive.google.com/drive/folders/1wP2aLNcqzzbg-VMiJdaD90PKOW_Vetqd?usp=drive_link |

## Dataset files

The prepared dataset folders use the following layout:

```text
M3T2/
├── images/
│   ├── rgb/
│   └── thermal/
├── labels/
└── dataset.yaml

BFDD_working_copy/
├── images/
│   ├── rgb/
│   └── thermal/
├── masks/
├── labels/
└── dataset.yaml
```

## Supporting files

The `dataset_metadata` folder contains the files used to work with the prepared datasets:

- `class_counts.csv` – image and annotation counts by class.
- `pair_index.csv` – matching RGB and thermal image filenames.
- `split_by_capture_date.csv` – train, validation and test assignments grouped by capture date.
- `START_HERE.txt` – quick notes for using the dataset package.

## Download and extraction

1. Open the shared link for the required dataset.
2. Download all parts of the dataset archive, if it is provided in multiple ZIP files.
3. Extract the files into the project data location, keeping the folder names unchanged.
4. Keep the RGB image, thermal image and corresponding annotation filenames together as provided.
5. Use the relevant `dataset.yaml` file when loading a dataset in the training environment.

The images and annotations are provided for the Group 4 P2 research work. Please retain the dataset source and licence information when using or sharing the data.
