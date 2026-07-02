# ML Foundations

Core machine-learning algorithms implemented **from the math up** — first by hand
with NumPy, then in PyTorch. The goal of this repo is understanding rather than
raw accuracy: deriving the gradients, writing the training loops, and only then
reaching for a framework. Most examples use the classic **MNIST** dataset.

## Contents

| # | Notebook | Topic | Key techniques |
|---|----------|-------|----------------|
| 01 | `01-linear-regression/` | Linear regression from scratch | Feature scaling, bias term, gradient descent, MSE cost |
| 02 | `02-logistic-regression/` | Logistic regression from scratch | Sigmoid & softmax, binary + multinomial, cross-entropy, L2 regularization |
| 03 | `03-pytorch-multinomial-mnist/` | Multinomial classification in PyTorch | `nn.Linear`, `CrossEntropyLoss`, Adam / RMSprop, confusion matrix |
| 04 | `04-mlp-from-scratch/` | Multi-layer perceptron from scratch | Hand-derived backpropagation, tanh + softmax, mini-batch, momentum, early stopping |

## What each part covers

**01 — Linear regression (NumPy).** Column-wise min–max scaling, adding the bias
column, the hypothesis `h(x) = Xθ`, mean-squared-error cost and batch gradient
descent. The groundwork for everything that follows.

**02 — Logistic regression (NumPy).** Binary classification with the sigmoid and
binary cross-entropy, then the multinomial case with softmax and its vectorised
gradient. Includes L2 regularization (the bias term is left unregularised) and a
cost-per-epoch training loop.

**03 — Multinomial logistic regression (PyTorch).** The same model, now expressed
as a single linear layer returning logits, trained with `CrossEntropyLoss` and an
adaptive optimiser. Reports train/test loss and accuracy curves plus a confusion
matrix over the 10 digit classes.

**04 — Multi-layer perceptron (NumPy).** A two-layer fully-connected network with
backpropagation derived by hand (the `softmax + cross-entropy` gradient simplifies
to `softmax(z) − y`). Uses `tanh` hidden activations, mini-batch training, an
optional momentum update and early stopping on a validation split.

## Stack

Python · NumPy · pandas · Matplotlib · PyTorch · scikit-learn (confusion matrix)

## Running the notebooks

```bash
pip install -r requirements.txt
jupyter notebook
```

Each notebook runs top-to-bottom on its own. For a clean result, use
**Kernel → Restart & Run All**.

---

*These are learning implementations written while studying the fundamentals of
machine learning — kept deliberately close to the underlying math.*