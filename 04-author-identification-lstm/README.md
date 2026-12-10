# Author Identification with an LSTM

Can a model identify a novelist from an 80-word passage in a book it never saw during training? This project compares two LSTM configurations with a TF-IDF logistic regression baseline. The closed-set task covers Stephen King, George R. R. Martin, and Rick Riordan.

[Open the notebook](Author_Identification_LSTM.ipynb) · [Data and reproduction instructions](datasets/README.md) · [Saved test metrics](results/test_metrics.csv)

## Approach

- Used PySpark to check source integrity, deduplicate passages, and explore differences across authors.
- Balanced 11,250 non-overlapping passages from 15 books. Whole books were assigned to training, validation, or test. Each author contributed three training books, one validation book, and one test book.
- Learned vocabulary from training data and selected the LSTM by validation macro-F1. Compared it on the held-out test set with majority-class and TF-IDF logistic regression baselines.
- Prototyped a bot that guesses among the three known authors and can abstain on low-scoring or unfamiliar input.

## Results

| Model | Test accuracy | Test macro-F1 |
| --- | ---: | ---: |
| Majority class | 33.33% | 0.1667 |
| TF-IDF logistic regression | 96.27% | 0.9626 |
| Selected LSTM | 92.71% | 0.9272 |

The TF-IDF baseline led on both metrics. Shuffling word order raised LSTM macro-F1 to 0.9352, while removing selected author-associated terms reduced it to 0.9037. These checks suggest vocabulary and recurring terms mattered in this sample. Removing four test passages flagged by the shared-phrase check left macro-F1 at 0.9271.

[Confusion matrix](figures/confusion_matrix.png) · [Accuracy curves](figures/learning_curves.png) · [Loss curves](figures/learning_losses.png)

The test contains one held-out book per author. The results describe these books and three known classes. Bot scores describe the model's preference among those classes.

## Reproduce the analysis

Use Python 3.12 and Java 17 or later. Install the pinned [Python dependencies](requirements.txt), then follow the [data checklist](datasets/README.md) to place exact, lawfully obtained inputs in their expected locations. In a fresh notebook kernel with this directory as the working directory, open the notebook and select **Run All**. It rebuilds the datasets, trains the models, and saves figures, metrics, and local model files. TensorFlow determinism is enabled, though results may vary across environments.

The aggregate results and figures are from the original executed analysis. Notebook outputs are cleared for this portfolio edition. The notebook generates its derived datasets and trained model files locally.
