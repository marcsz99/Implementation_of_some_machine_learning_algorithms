# Implementations of Machine Learning Algorithms

A collection of educational implementations of common machine-learning methods, written from scratch or with basic numerical libraries. This repository is for learning and experimentation, not a maintained machine-learning library.

## Contents

| File | Language | Topic |
|---|---|---|
| [KNN and conformal prediction.ipynb](<KNN and conformal prediction.ipynb>) | Python / Jupyter | Euclidean distance, k-nearest neighbours classification and a nearest-neighbour-based conformal prediction example. Includes an Iris demonstration using scikit-learn. |
| [random forest.py](<random forest.py>) | Python | A tree/ensemble implementation using bootstrap samples and random feature selection, demonstrated as a regression experiment. |
| [dendogram.py](dendogram.py) | Python | Agglomerative hierarchical clustering, including single, complete, average and centroid linkage. |
| [Logistic regression using gradient decent.R](<Logistic regression using gradient decent.R>) | R | Logistic regression with a sigmoid link, an explicitly calculated gradient and gradient-descent experiments. |
| [docdistances.m](docdistances.m) | MATLAB | TF-IDF-style document vectors and pairwise cosine distances across a small text corpus. |

The files are independent experiments; there is no unified package API or common command-line interface.

## Getting started

### Python

Use Python 3.10 or later where possible. Create and activate a virtual environment:

```bash
git clone https://github.com/marcsz99/Implementation_of_some_machine_learning_algorithms.git
cd Implementation_of_some_machine_learning_algorithms
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Open the notebook with Jupyter:

```bash
jupyter lab
```

The notebook uses NumPy and scikit-learn's built-in Iris dataset, so that example does not require a separate data download.

### R

Install R, then open the R script in RStudio or run it with:

```bash
Rscript "Logistic regression using gradient decent.R"
```

The script expects a local `car.txt` data file in its working directory. That dataset is not included. The script otherwise uses base R functionality.

### MATLAB

Open `docdistances.m` in MATLAB. It expects these text files in the current working directory:

- `RedRidingHood.txt`
- `PrincessPea.txt`
- `Cinderella.txt`
- `CAFA1.txt`
- `CAFA2.txt`
- `CAFA3.txt`

These corpus files are not included. The script uses MATLAB string, text and plotting functionality.

## Data requirements and known limitations

Some experiments refer to datasets not included in this repository, including `car.txt`, `boston2.csv`, `ncidata.txt` and the six document text files listed above. Obtain data you are legally entitled to use and place it where the relevant script expects it.

- `random forest.py` contains a machine-specific Windows path to `boston2.csv`; update it to your local dataset path before running the script.
- `dendogram.py` loads `ncidata.txt` for its data example; that file is not included.
- The R and MATLAB examples require their respective external data files.
- The notebook and scripts are exploratory code, not a stable API, and have not been comprehensively tested across environments.
- Randomized procedures may produce different results between runs unless random seeds are controlled.
- Algorithm implementations may make simplifying assumptions. Check them against trusted references before using them in applications.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md). Useful contributions include clearer explanations, reproducible examples, tests, bug fixes and improvements that preserve the educational focus.

## Licence

This project is licensed under the **MIT Licence**. See [LICENSE](LICENSE) for the full terms. The licence applies to original code and documentation in this repository; it does not grant rights to third-party datasets or other external materials referenced by the examples.

## Disclaimer

This repository is provided for educational and research purposes. The implementations are supplied as is, without guarantees of correctness, completeness, performance or fitness for a particular purpose.
