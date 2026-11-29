MATLAB implementation for the paper:
> Hongmei Wang, Yitian Xu.
> Sparse elastic net multi-label rank support vector machine with pinball loss and its applications.
> Applied Soft Computing, Volume 104, 2021, Article 107232.

This repository provides the code for the sparse elastic-net multi-label rank SVM using pinball loss.
The solver is implemented via the Stochastic Dual Coordinate Ascent (SDCA) algorithm.
This code can handle both two-class and multi-label problems, where the two-class case corresponds to binary classification.
```
## File structure
```

©À©¤©¤ Demo.m                 % Main demo script: data loading, training, prediction, evaluation
©À©¤©¤ fler_pin_enr.m          % Objective and subproblem auxiliary functions
©À©¤©¤ pin_enr_sdca.m          % Core SDCA training function for the proposed model
©À©¤©¤ predict_pin_enr.m      % Prediction function for multi-label rank output
©À©¤©¤ README.md
©À©¤©¤ X.txt                   % Feature matrix
©¸©¤©¤ Y.txt                   % Multi-label rank label matrix

## Model overview
The proposed model combines:
- **Pinball loss**: robust to label noise and suitable for quantile-oriented ranking tasks
- **Elastic-net regularization**: L1 + L2 penalty, yielding sparse and stable solutions
- **Multi-label ranking SVM**: designed for multi-label ranking learning, not simple binary classification
- **SDCA solver**: stochastic dual coordinate ascent for efficient large-scale training

## Hyperparameters
| Parameter | Description |
|---|---|
| `lambda1` | L1 regularization strength for sparsity |
| `lambda2` | L2 regularization strength for stability |
| `tau` | Pinball loss quantile parameter |
| `max_iter` | Maximum SDCA iterations |
| `tol` | Convergence tolerance |

## Requirements
- MATLAB
- `X.txt`: feature matrix, each row is one sample
- `Y.txt`: multi-label rank label matrix

## How to run
Place all `.m` files and the two data files in the same working directory in MATLAB, then run:
```matlab
Demo