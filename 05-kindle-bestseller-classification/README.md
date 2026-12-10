# Kindle Bestseller Status Classification

[Open the executed notebook](Bestseller_Logistic_Regression.ipynb) · [Dataset and setup](datasets/README.md) · [Test metrics](results/evaluation/test_rule_metrics.csv)

I built logistic regression from scratch in NumPy to test how well recorded book attributes distinguish Kindle listings with a bestseller flag. The historical dataset contains 133,102 listings, of which 2,236 (1.68%) have the flag.

## Key work

- Used PySpark to check the archive, inspect data quality and summarise the listings. Kept listings with the same normalised title and author together across training, validation and test partitions.
- Implemented gradient descent, binary log loss and L2 regularisation in NumPy. Checked gradients numerically and compared predictions against scikit-learn on synthetic data before fitting the Kindle model.
- Fit preprocessing and weights on training data. Used validation data to select the model and its positive-class F1 cutoff, then evaluated the locked rule on a held-out test set.
- Compared the locked cutoff with the 0.50 diagnostic and a training-prior baseline. Inspected false positives and false negatives to evaluate the review workload.

## Held-out results

| Metric | Selected model | Training-prior baseline |
| --- | ---: | ---: |
| ROC AUC | 0.8016 | 0.5000 |
| Average precision | 0.0812 | 0.0167 |
| Recorded positives identified | 91 of 446 | 0 of 446 |
| Positive precision | 10.86% | 0% |
| Positive recall | 20.40% | 0% |
| Positive F1 | 0.1417 | 0.0000 |

The selected cutoff flagged 838 of 26,634 test listings for review (3.15%). Of these, 747 did not have a recorded bestseller flag. The model can surface candidates for review in this sample, with a substantial review burden and limited recall.

[Confusion matrix](figures/10_test_confusion.png) · [ROC and precision–recall curves](figures/11_test_roc_precision_recall.png) · [Validation cutoff trade-off](figures/09_validation_threshold_tradeoff.png)

## Reproduce the analysis

1. Use Python 3.13 and install dependencies with `python -m pip install -r requirements.txt`.
2. Install Java 17 or later for Spark. Set `JAVA_HOME` or make `java` available on `PATH`.
3. Follow the [dataset instructions](datasets/README.md) to restore the exact version 35 archive.
4. Open the notebook with the project folder as its working directory. Select the prepared Python kernel, restart it and run all cells. The run verifies both input checksums and regenerates the evidence.

The analysis measures the dataset's recorded flag in a historical snapshot. The source has no verified label-extraction rule or per-row observation times, and ratings and reviews may be contemporaneous with the flag. Future-sales forecasting would require a time-aware dataset and a different evaluation design.

**Skills demonstrated**

`Python` `PySpark` `NumPy` `pandas` `scikit-learn` `Matplotlib` `Logistic regression` `Gradient descent` `Grouped validation` `Imbalanced classification`

Contains information from [Amazon Kindle Books Dataset 2023 (130K Books)](https://www.kaggle.com/datasets/asaniczka/amazon-kindle-books-dataset-2023-130k-books), made available under the [Open Data Commons Attribution License](https://opendatacommons.org/licenses/by/1-0/).
