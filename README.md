# Project Avalanche

**Project Avalanche** is a small deep learning library built from scratch using **NumPy** — created to demystify what actually happens internally when you call `loss.backward()`.

No black boxes, no PyTorch/TensorFlow/JAX inside the library: just clean, readable Python and NumPy implementing reverse-mode automatic differentiation, computational graphs, neural network layers, numerically stable losses, optimizers, vectorized `im2col` convolutions, and real trained models on **MNIST** and **Fashion-MNIST**.

---

## Table of Contents

- [Project Rules & Dependency Separation](#project-rules--dependency-separation)
- [Checkpoints Roadmap](#checkpoints-roadmap)
- [Getting Started (Clone & Install)](#getting-started-clone--install)
- [How to Use Project Avalanche](#how-to-use-project-avalanche)
- [Running the Training Scripts](#running-the-training-scripts)
- [Running the Test Suite](#running-the-test-suite)
- [Results & Training Curves](#results--training-curves)
- [Repository Structure](#repository-structure)
- [Glossary & Learning Notes](#glossary--learning-notes)

---

## Project Rules & Dependency Separation

To keep the core library completely honest and lightweight, runtime dependencies are strictly separated from development tools:

| Scope | File | Contents | Purpose |
| :--- | :--- | :--- | :--- |
| **Core Library (`src/avalanche/`)** | `requirements.txt` | `numpy` only (+ Python stdlib) | All tensor math, autograd, layers, losses, optimizers, dataset parsing, and training loops |
| **Dev, Testing & Plotting** | `requirements-dev.txt` | `pytest`, `torch`, `matplotlib` | `pytest` runs tests; `torch` is used **only** inside `tests/` to verify gradients; `matplotlib` is used **only** inside `examples/` to save training curve plots |

Nothing inside `src/avalanche/` imports PyTorch, TensorFlow, JAX, or Matplotlib.

---

## Checkpoints Roadmap

Project Avalanche was built incrementally across checkpoints, with each milestone tested, documented, and pushed independently.

| Checkpoint | Milestone | Target | Status |
| :--- | :--- | :--- | :--- |
| **Checkpoint 0** | Repository & Environment Setup | Clean repo, venv & smoke tests | Complete |
| **Checkpoint 1** | Automatic Differentiation Engine (Autograd) | Verified vs. PyTorch & finite differences | Complete |
| **Checkpoint 2** | Neural Network Building Blocks | Layers, stable losses & optimizers | Complete |
| **Checkpoint 3** | First Model — MLP on MNIST | ≥ 97.0% test accuracy | **Complete (97.90%)** |
| **Checkpoint 4** | Going Deeper — CNN on Fashion-MNIST | ≥ 90.0% test accuracy | **Complete (91.31%)** |
| **Checkpoint 5** | Bonus Objectives (CIFAR-10, Self-Attention, CuPy GPU, Benchmarks) | Optional extensions | Pending |

### What Each Checkpoint Builds

- **Checkpoint 0 — Setup & Foundations:**
  Git repository structure (`src/` layout), `.gitignore`, separate `requirements.txt` / `requirements-dev.txt`, editable install, smoke tests (`tests/test_setup.py`), and a beginner-friendly glossary (`docs/glossary.md`).
- **Checkpoint 1 — Autograd Engine (`src/avalanche/tensor.py`):**
  A `Tensor` class wrapping NumPy arrays with dynamic computational graph tracking, DFS topological sort, `backward()`, `zero_grad()`, gradient accumulation, `unbroadcast()` for broadcasted shapes, and `float32`/`float64` preservation.
  Supports: `+`, `-`, unary `-`, `*`, `/`, `**` (including a `0 ** 0` safeguard and non-commutative reflected ops), `@` (1D/2D/3D+ batched & broadcasted), `sum`, `mean`, `exp`, `log`, `relu`, `reshape`, and `transpose` / `.T`. Verified against both PyTorch and an independent central finite-difference checker (`tests/gradcheck.py`).
- **Checkpoint 2 — Building Blocks (`nn.py`, `losses.py`, `optim.py`):**
  - **Layers:** `Module` (recursive `parameters()` and `zero_grad()`), `Linear` (He/Kaiming normal init), `ReLU`, `Softmax`, and `Sequential`.
  - **Losses:** Numerically stable `softmax`, `log_softmax`, `cross_entropy` (using the **Log-Sum-Exp** trick directly on raw logits to avoid `exp(1000)` overflow and `log(0)` underflow), and `CrossEntropyLoss`.
  - **Optimizers:** `SGD` (with optional momentum & L2 weight decay) and `Adam` (bias-corrected 1st & 2nd moments + optional weight decay), verified against PyTorch trajectories (`≤ 2.22e-16`) and an end-to-end 2D XOR task (`100.0%` accuracy).
- **Checkpoint 3 — MLP on MNIST (`data.py`, `models.py`, `training.py`, `examples/train_mnist_mlp.py`):**
  Pure-stdlib/NumPy IDX binary downloader and parser (no external dataset libraries needed), deterministic train/validation split, train-only standardization (no data leakage), flattening, shuffled mini-batch iterator, configurable `MLP`, and reusable `fit()` / `evaluate()` loops. Reached **97.90% test accuracy** on MNIST in `42.70s` on CPU.
- **Checkpoint 4 — CNN on Fashion-MNIST (`conv.py`, `nn.py`, `models.py`, `examples/train_fashion_mnist_cnn.py`):**
  Includes both a textbook nested-loop reference `conv2d_naive` and a vectorized **`im2col` / `col2im`** `Conv2D` (**210.6×–229.9× faster** in our benchmark), `MaxPool2D` (zero-copy strided `2×2` fast path + `-inf`-padded general `im2col` path matching PyTorch tie-breaking), `Flatten`, `load_fashion_mnist()`, `SimpleCNN`, and optional training-time random horizontal flip augmentation. Reached **91.31% test accuracy** (peak validation accuracy `92.00%`) on Fashion-MNIST on CPU.
- **Checkpoint 5 — Bonus Objectives (Planned):**
  Optional future extensions: CIFAR-10 (RGB `32×32`), a self-attention layer, an optional CuPy GPU backend (e.g., on Google Colab), and speed/accuracy write-ups and demo scripts.

---

## Getting Started (Clone & Install)

### Prerequisites

- **Python 3.10+**
- **Git**

### 1. Clone the Repository

```bash
git clone https://github.com/semsem1313/project-avalanche.git
cd project-avalanche
```

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

Choose whichever setup matches what you want to do:

- **Option A — Core library only (NumPy only):**
  ```bash
  pip install -e .
  ```

- **Option B — Full setup (recommended: includes `pytest`, `torch` for gradient checks, and `matplotlib` for plots):**
  ```bash
  pip install -r requirements-dev.txt
  pip install -e .
  ```

---

## How to Use Project Avalanche

### A. Automatic Differentiation (`Tensor` & `backward()`)

```python
from avalanche import Tensor

a = Tensor(2.0, requires_grad=True)
b = Tensor(3.0, requires_grad=True)
c = Tensor(4.0, requires_grad=True)

loss = (a * b) + c
loss.backward()

print("loss:", loss.item())             # 10.0
print("grads:", a.grad, b.grad, c.grad) # 3.0 2.0 1.0
```

### B. Build and Train a Neural Network

```python
import numpy as np
from avalanche import Tensor, nn, losses, optim

model = nn.Sequential(
    nn.Linear(2, 16),
    nn.ReLU(),
    nn.Linear(16, 2),
)
criterion = losses.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.05)

# Example training step
x_batch = np.random.randn(32, 2).astype(np.float32)
y_batch = np.random.randint(0, 2, size=(32,))

optimizer.zero_grad()
logits = model(Tensor(x_batch))
loss = criterion(logits, y_batch)
loss.backward()
optimizer.step()
```

### C. Use Convolutional Layers & `SimpleCNN`

```python
import numpy as np
from avalanche import Tensor, models, nn

# Option 1: Built-in 2-block CNN for 28x28 grayscale images
cnn = models.SimpleCNN(in_channels=1, conv_channels=(12, 24), hidden_dim=96, num_classes=10)
images = Tensor(np.random.randn(8, 1, 28, 28).astype(np.float32))
logits = cnn(images)  # shape: (8, 10)

# Option 2: Assemble layers manually
custom_block = nn.Sequential(
    nn.Conv2D(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1),
    nn.ReLU(),
    nn.MaxPool2D(kernel_size=2, stride=2),
    nn.Flatten(),
)
```

### D. Use Built-in Datasets & Training Loops

```python
from avalanche import data, losses, models, optim, training

ds = data.load_mnist(data_dir="datasets/mnist", flatten=True)  # auto-downloads if missing
model = models.MLP(input_dim=784, hidden_dims=[256, 128], num_classes=10)
criterion = losses.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

history = training.fit(
    model=model,
    x_train=ds.x_train,
    y_train=ds.y_train,
    criterion=criterion,
    optimizer=optimizer,
    epochs=5,
    batch_size=128,
    x_val=ds.x_val,
    y_val=ds.y_val,
)
test_loss, test_acc = training.evaluate(model, ds.x_test, ds.y_test, criterion)
print(f"Test loss={test_loss:.4f}, Test acc={test_acc * 100:.2f}%")
```

---

## Running the Training Scripts

Both scripts automatically download their datasets into `datasets/` (git-ignored) and save loss/accuracy plots and JSON experiment logs under `reports/`. *(Requires Option B dev install for `matplotlib` plotting.)*

### MNIST MLP (Checkpoint 3)

Run with default settings (`MLP([784, 256, 128, 10])`, Adam, 15 epochs, batch size 128, `lr=1e-3` decaying `×0.5` at Epoch 10):

```bash
python examples/train_mnist_mlp.py
```

Example with custom hyperparameters:

```bash
python examples/train_mnist_mlp.py --hidden-dims 512 256 --epochs 20 --batch-size 64 --optimizer sgd --lr 0.01 --momentum 0.9 --weight-decay 1e-4 --seed 42
```

### Fashion-MNIST CNN (Checkpoint 4)

Run with default settings (`SimpleCNN(conv=(12, 24), fc=96)`, Adam, 10 epochs, batch size 128, `lr=2e-3` decaying `×0.3` at Epoch 7, random horizontal flips):

```bash
python -u examples/train_fashion_mnist_cnn.py
```

Example with custom hyperparameters:

```bash
python -u examples/train_fashion_mnist_cnn.py --conv-channels 16 32 --hidden-dim 128 --epochs 12 --lr 1.5e-3 --no-random-hflip
```

---

## Running the Test Suite

Run all **104 unit tests** (requires Option B dev install):

```bash
pytest -v
```

Pass `-s` to see live side-by-side **Avalanche vs. PyTorch** comparisons, **finite-difference gradient checks**, toy XOR training progress, and the real **`im2col` speedup benchmark**:

```bash
pytest -v -s
```

Run a single test file (for example, just the convolution and pooling suite):

```bash
pytest tests/test_conv_pool.py -v -s
```

---

## Results & Training Curves

### Checkpoint 3 — MNIST MLP

| Metric | Value |
| :--- | :--- |
| **Architecture** | `MLP([784, 256, 128, 10])`, `ReLU` (`235,146` params, `float32`) |
| **Seed & Split** | `seed=42` (`55,000` train / `5,000` val / `10,000` test) |
| **Normalization** | Train-only standardization (`mean=0.1307`, `std=0.3081`) |
| **Optimizer & Schedule** | `Adam(lr=1e-3, weight_decay=1e-4)`, `batch_size=128`, `15` epochs, `lr × 0.5` at Epoch `10` |
| **Final Train / Val Acc** | `99.45%` / `97.68%` (peak val acc: `98.28%` at Epoch 12) |
| **Final Test Accuracy** | **97.90%** (target: ≥ 97.0%) |
| **Final Test Loss** | **0.0716** |
| **Total Train Time** | `42.70s` (CPU, pure NumPy) |

Raw log: [reports/mnist_mlp_metrics.json](reports/mnist_mlp_metrics.json)

![MNIST MLP Training Curves](reports/mnist_mlp_curves.png)

### Checkpoint 4 — Fashion-MNIST CNN

| Metric | Value |
| :--- | :--- |
| **Architecture** | `SimpleCNN(conv=(12, 24), fc=96, classes=10)`, `ReLU`, `MaxPool2D(2, 2)` (`116,698` params, `float32`) |
| **Seed & Split** | `seed=42` (`55,000` train / `5,000` val / `10,000` test) |
| **Normalization & Aug** | Train-only standardization (`mean=0.2860`, `std=0.3530`), random horizontal flip (`p=0.5`) |
| **Optimizer & Schedule** | `Adam(lr=2e-3, weight_decay=1e-4)`, `batch_size=128`, `10` epochs, `lr × 0.3` at Epoch `7` |
| **Final Train / Val Acc** | `93.92%` / `91.64%` (peak val acc: `92.00%` at Epoch 9) |
| **Final Test Accuracy** | **91.31%** (target: ≥ 90.0%) |
| **Final Test Loss** | **0.2414** |
| **Total Train Time** | `481.99s` (CPU, pure NumPy) |
| **`im2col` Speedup** | `210.6×–229.9×` faster than naive reference loops (`1.03–1.15ms` vs. `237.9–241.6ms`) |

Raw log: [reports/fashion_mnist_cnn_metrics.json](reports/fashion_mnist_cnn_metrics.json)

![Fashion-MNIST CNN Training Curves](reports/fashion_mnist_cnn_curves.png)

---

## Repository Structure

```text
project-avalanche/
├── .gitignore                        # Excludes venv, caches, secrets, and downloaded datasets
├── README.md                         # Project overview, setup, API guide, and results
├── pyproject.toml                    # Package metadata, src-layout, and pytest config
├── requirements.txt                  # Core runtime dependency (NumPy only)
├── requirements-dev.txt              # Dev/test/plotting tools (pytest, torch, matplotlib)
├── src/
│   └── avalanche/
│       ├── __init__.py               # Public package exports
│       ├── tensor.py                 # NumPy-only Tensor & reverse-mode autograd engine
│       ├── nn.py                     # Module, Linear, ReLU, Softmax, Conv2D, MaxPool2D, Flatten, Sequential
│       ├── conv.py                   # Reference conv2d_naive, vectorized im2col/col2im, max_pool2d
│       ├── losses.py                 # Numerically stable softmax, log_softmax, cross_entropy
│       ├── optim.py                  # Optimizer, SGD (momentum/L2), Adam (bias-corrected)
│       ├── data.py                   # MNIST & Fashion-MNIST IDX downloader/parser, batch_iterator
│       ├── models.py                 # Reusable MLP & SimpleCNN architectures
│       └── training.py               # evaluate(), train_epoch(), and fit() loops
├── tests/
│   ├── __init__.py                   # Makes tests importable as a package
│   ├── gradcheck.py                  # PyTorch-free central finite-difference checker
│   ├── test_setup.py                 # Environment and package smoke tests
│   ├── test_tensor_basic.py          # Core Tensor, graph, +, *, and broadcasting tests
│   ├── test_tensor_arithmetic.py     # Negation, -, /, **, and reflected op tests
│   ├── test_tensor_ops.py            # matmul, sum, mean, exp, log, reshape, transpose tests
│   ├── test_autograd_gradcheck.py    # Finite-difference checks & autograd stress tests
│   ├── test_nn_basic.py              # Module, Linear, ReLU, and Sequential tests
│   ├── test_losses.py                # Softmax, log_softmax, and CrossEntropyLoss tests
│   ├── test_optim.py                 # SGD/Adam trajectory & XOR training tests
│   ├── test_mlp_pipeline.py          # Offline IDX parsing, batching, MLP, and fit() tests
│   └── test_conv_pool.py             # Naive vs im2col benchmark, Conv2D, MaxPool2D, CNN tests
├── examples/
│   ├── train_mnist_mlp.py            # Configurable MNIST MLP training & plotting script
│   └── train_fashion_mnist_cnn.py    # Configurable Fashion-MNIST CNN training & plotting script
├── datasets/                         # Auto-downloaded datasets (contents git-ignored)
├── reports/
│   ├── mnist_mlp_curves.png          # MNIST MLP loss & accuracy curves
│   ├── mnist_mlp_metrics.json        # MNIST MLP seed, config, history, & metrics
│   ├── fashion_mnist_cnn_curves.png  # Fashion-MNIST CNN loss & accuracy curves
│   └── fashion_mnist_cnn_metrics.json # Fashion-MNIST CNN config, history, & metrics
└── docs/
    └── glossary.md                   # Beginner-friendly glossary covering Checkpoints 0–4
```

---

## Glossary & Learning Notes

If you are new to any of the math or ML terminology used here (autograd, computational graphs, broadcasting, Log-Sum-Exp, Adam, `im2col`, etc.), see [docs/glossary.md](docs/glossary.md) for plain-language explanations written alongside every checkpoint.
