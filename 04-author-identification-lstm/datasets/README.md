# Data and reproduction

The original analysis compared 15 books across three authors. The [source manifest](source_manifest.json) lists the filenames, author, train/validation/test assignment, text encoding, SHA-256 hash, and verified body offsets for each input. Each book contributed 750 non-overlapping 80-word passages to the modelling sample.

## Restore the inputs locally

1. Obtain lawfully accessible copies of the exact source files recorded in the manifest. The hashes let you verify compatibility with the original experiment.
2. Place the files under `datasets/raw/stephen_king/`, `datasets/raw/game_of_thrones/`, and `datasets/raw/percy_jackson/`. Preserve filenames and encodings. The manifest lists each complete path relative to the project directory.
3. Run the notebook from the project directory. It checks each file hash before applying the saved character offsets. A different edition or any changed source needs a new data audit and evaluation.

## Historical source listings

- Eurus Ajmain, *Stephen King books*, version 1. [Source listing](https://www.kaggle.com/datasets/lujar1762/stephen-king-books)
- Saurabh Badole, *Game of Thrones – book dataset*, version 1. [Source listing](https://www.kaggle.com/datasets/saurabhbadole/game-of-thrones-book-dataset)
- shobhit043, *Percy Jackson book series NLP dataset*, version 1. [Source listing](https://www.kaggle.com/datasets/shobhit043/percy-jackson-first-5-books)

The notebook writes derived text files to `datasets/processed/` and fitted artifacts to `models/`. Git ignores both locations so you can regenerate results locally. The project README links to the recorded aggregate results.
