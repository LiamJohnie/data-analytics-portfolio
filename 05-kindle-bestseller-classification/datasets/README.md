# Dataset and reproduction

The notebook uses version 35 of asaniczka's [Amazon Kindle Books Dataset 2023 (130K Books)](https://www.kaggle.com/datasets/asaniczka/amazon-kindle-books-dataset-2023-130k-books). The creator reports collecting the listings in October 2023. Version 35 was updated in March 2024.

1. Select version 35 on Kaggle or use the [version-specific download](https://api.kaggle.com/v1/datasets/download/asaniczka/amazon-kindle-books-dataset-2023-130k-books?datasetVersionNumber=35).
2. From the project folder, create `datasets/raw/` and save the unmodified archive as `datasets/raw/kindle_v35.zip`. Keep `kindle_data-v2.csv` inside the archive.
3. Run the notebook. It checks the archive and its CSV member against the exact SHA-256 fingerprints in [source_manifest.json](source_manifest.json).

| Input | SHA-256 |
| --- | --- |
| `kindle_v35.zip` | `8f972e18d82615078969e0ba5cb09c493fc8c88c328287d9910aaec23f4692fb` |
| `kindle_data-v2.csv` | `1b0b92793c546c8184cdae035dd3c5ebb0c353ef39bdc4586f8940060ab279a1` |

The notebook extracts a temporary copy into `.cache/` and regenerates the cleaned listings, work-group split and evaluation outputs. The public project includes aggregate outputs.

This project contains information from [Amazon Kindle Books Dataset 2023 (130K Books)](https://www.kaggle.com/datasets/asaniczka/amazon-kindle-books-dataset-2023-130k-books), made available under the [Open Data Commons Attribution License](https://opendatacommons.org/licenses/by/1-0/).
