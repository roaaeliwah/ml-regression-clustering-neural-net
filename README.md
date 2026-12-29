# AI Lab 3: Regression, Classification, Clustering and Neural Networks

Lab 3 of the Introduction to AI course, Faculty of Engineering, Alexandria University (Fall 2026).

- **Part A** predicts California house prices with linear regression, and classifies music genres with softmax regression, K-Means and DBSCAN.
- **Part B** classifies the same music clips with a neural network written from scratch in NumPy.

The full analysis, plots and comments are in the notebooks. This page covers the main results and how to run the code.

## Results

All scores are on the held-out test set.

### House prices (regression)

Gradient descent is implemented in NumPy and checked against scikit-learn.

| Model | RMSE | R² |
|---|---:|---:|
| Batch GD | $70,092 | 0.6229 |
| Batch GD + L1 | $70,071 | 0.6231 |
| SGD | $70,427 | 0.6193 |
| SGD + L1 | $70,431 | 0.6192 |

The four models are nearly identical. SGD gets close to the minimum in one epoch, while batch GD needs about 2,000. Validation favoured almost no L1 regularization (λ = 10⁻⁴).

### Music genres (10 classes)

Random guessing gives 10%. All models use the same data split.

| Model | Selected settings | Validation accuracy | Test accuracy |
|---|---|---:|---:|
| Softmax regression | α = 1 | 76.00% | **77.33%** |
| Neural network (NumPy) | 4 hidden layers (256, 256, 256, 64), batch size 32, learning rate 0.1 | 70.67% | 73.33% |
| Neural network (PyTorch, bonus) | same as the NumPy network | 69.33% | 72.00% |
| K-Means | 7 PCA components, k = 50 | 55.33% | 53.33% |
| DBSCAN | 9 PCA components, `min_samples` = 3, `eps` = 1.869 | 44.67% | 40.67% |

Softmax regression scores highest. Its lead over the NumPy network is 6 of the 150 test clips, too small to show that it is better in general.

## Project structure

```
├── data/
│   ├── features_30_sec.csv      GTZAN audio features
│   └── California_Houses.csv    not in the repository, see Setup
├── helpers/
│   └── utils.py                 data loading, 70/15/15 split, metrics
├── partA/
│   ├── regression.ipynb         batch GD and SGD, with and without L1
│   ├── softmax.ipynb            softmax regression
│   └── clustering.ipynb         PCA, K-Means, DBSCAN, comparison with softmax
└── partB/
    ├── neural_network.py        NumpyMLP: forward pass, loss, backpropagation, update
    ├── lab3_partB.ipynb         training, tuning, early stopping, comparisons
    ├── nn_results.csv           results of the 3,060 tuning runs, ranked by validation loss
    └── nn_loss_curves.csv       the same runs with their loss at every epoch
```

## Setup

1. Install the dependencies. The code was run with Python 3.12 and scikit-learn 1.10.

   ```bash
   pip install numpy pandas matplotlib scipy "scikit-learn>=1.10" notebook
   ```

   The notebooks use the `alpha` parameter of `LogisticRegression`, which older scikit-learn versions do not have.

2. For the PyTorch bonus at the end of Part B, also run `pip install torch`. Nothing else needs it.

3. Put `California_Houses.csv` in `data/`. It is only needed for `regression.ipynb`.

## Running

Start Jupyter from the project root, open a notebook and run its cells in order:

```bash
jupyter notebook
```

The notebooks use relative paths such as `../data`, so their working directory must be the folder they are in. Jupyter does this by default.

**The tuning cell in `lab3_partB.ipynb` is slow** because it trains 3,060 networks. To get only the final network, skip that cell and the plotting cell after it. Then, in the "Chosen network" cell, replace the `best = min(...)` line with:

```python
best = {"sizes": [57, 256, 256, 256, 64, 10], "lr": 0.1, "batch_size": 32}
```

## Method

- **Split:** 70% training, 15% validation, 15% test, with seed 42. The genre data is stratified by class.
- **Scaling:** features are standardized with training-set statistics only.
- **Tuning:** hyperparameters are chosen on the validation set. The test set is used only for the final evaluation.
- **Clustering as classification:** each cluster takes the most common genre among its training clips. New clips get the genre of the nearest centroid (K-Means) or nearest core sample (DBSCAN).
- **Neural network:** ReLU hidden layers with He initialization, softmax output, cross-entropy loss and mini-batch gradient descent. Training stops after 20 epochs without a new lowest validation loss, and the best weights are restored.

## Data

- **California Houses:** 20,640 districts from the 1990 census, with 13 features. The target is the median house value, capped at $500,001.
- **GTZAN (`features_30_sec.csv`):** 1,000 music clips of 30 seconds, 100 for each of 10 genres, with 57 audio features.
