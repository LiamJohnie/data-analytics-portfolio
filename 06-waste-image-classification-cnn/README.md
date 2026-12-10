# Organic and Recyclable Waste Image Classification

I compared two convolutional neural networks (CNNs) that label waste images as organic or recyclable. The project tests how duplicate screening, image preparation and model selection affect evaluation on a fixed test split.

[Open the notebook](Part3_Waste_CNN.ipynb) · [View the source dataset and instructions](datasets/README.md)

## Approach

- Checked image integrity, conflicting labels, exact duplicates and visually similar images before training. Excluded 376 development images and kept the 2,513 supplied test images in their original split.
- Used a stratified development split with 17,776 training and 4,412 validation images. Preserved aspect ratio while preparing 96 × 96 RGB inputs.
- Trained a baseline CNN and a CNN with stronger pooling. Selected the stronger-pooling checkpoint by validation loss, which fell from 0.3531 to 0.3171. Its parameter count fell from 996,449 to 253,025.

## Results

On the fixed test split, the selected CNN correctly classified 2,260 of 2,513 images. Its **89.93% accuracy** compares with **55.75%** for always predicting organic. Macro F1 was **0.8974**, and ROC AUC for the recyclable class was **0.9559**. At a threshold of 0.5, recyclable recall was **85.97%** (956 of 1,112), and organic recall was **93.08%** (1,304 of 1,401).

![Confusion matrix and ROC curve on the fixed test split](figures/test_confusion_roc.png)

[Model comparison](results/validation_model_comparison.csv) · [Test metrics](results/final_test_metrics.csv) · [Class-level metrics](results/test_classification_report.csv) · [Test predictions](results/test_predictions.csv)

The scores measure agreement with image labels in the source collection. The collection does not group images by photographer or scene, the near-duplicate review covered selected pairs, and the modelling comparison used one random seed. A local sorting pilot would need a new sample labelled under its own recycling rules.

## Reproduce the analysis

1. Use Python 3.13.9 and run `python -m pip install -r requirements.txt` from this folder.
2. Download the [exact Kaggle archive](datasets/README.md#restore-the-archive) and verify its SHA-256. Keep the ZIP compressed at the documented path.
3. Open [the notebook](Part3_Waste_CNN.ipynb) in a Jupyter notebook editor, select the environment as the kernel and run all cells in order. The notebook checks the archive and recreates the preparation, checkpoints, figures and metrics.

The repository includes aggregate charts and verified results. Running the analysis locally recreates the dataset image previews and trained checkpoints.

### Optional duplicate-screening check

Use a separate Python 3.13.9 environment with `Pillow==13.0.0`, `numpy==2.3.5` and `scikit-learn==1.7.2`. Run `python reproduce_duplicate_review.py` from this folder after restoring the ZIP. This recreates the candidate queues and compares their entries and the resulting split with the recorded decisions. [Initial review](initial_duplicate_review.csv) · [Cross-partition review](reviewed_split_pairs.csv) · [Partition counts](results/partition_counts.csv)
