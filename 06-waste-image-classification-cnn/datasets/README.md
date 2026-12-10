# Dataset source

This analysis uses version 1 (2019) of Sashaank Sekar’s *Waste Classification data*. The creator describes collecting the images from the web and attributes the original work to a collaboration with Dhruv Hariharan. Kaggle lists the dataset under the Creative Commons Attribution-ShareAlike 4.0 International licence. [Kaggle dataset](https://www.kaggle.com/datasets/techsash/waste-classification-data) · [Collection notes](https://github.com/techSash/Waste-classification/blob/68339005d1d5f6e769c0ed15f58a9b7cd366edc7/README.md) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

The archive has two copies of the image tree. The notebook uses `DATASET/`, which contains 22,564 training images and 2,513 test images before cleaning. Labels come from the `O` (Organic) and `R` (Recyclable) subfolders. Photographers and individual scenes are unidentified, and local recycling rules may differ from the archive labels.

## Restore the archive

1. Download [version 1 from Kaggle](https://api.kaggle.com/v1/datasets/download/techsash/waste-classification-data?datasetVersionNumber=1).
2. Save the compressed archive as `datasets/raw/techsash_waste/waste-classification-data.zip`, relative to the notebook folder.
3. Verify the size is 447,914,276 bytes and the SHA-256 is `e2916687984e1f88e69fb3c1402d555e0d56b6829fbf397a08616f66eb2fad3c`. The notebook verifies the same hash before processing any images.

[Source manifest](source_manifest.json) · [Cleaning counts](../results/cleaning_counts.csv) · [Final partition counts](../results/partition_counts.csv)
