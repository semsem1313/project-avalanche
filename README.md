# Project Avalanche

A small deep learning library built from scratch using **NumPy**, created to understand what happens internally when we run `loss.backward()` — from tracking operations and building computational graphs to backpropagation, optimizers, and training neural networks.

---

## Project Objectives & Strict Rules

- **Core Library (`src/avalanche/`)**: Uses **NumPy only** for numerical computations (plus Python's standard library). No PyTorch, TensorFlow, JAX, or external autograd engines are used to implement `avalanche`.
- **Dependency Separation**:
  - `requirements.txt` contains **only** the core library dependency (`numpy`).
  - `requirements-dev.txt` contains development, testing, and verification tools (`pytest`, `torch` strictly for gradient verification in `tests/`, and `matplotlib` strictly for plotting training curves in `examples/` and `reports/`).
  - External libraries may only be used for downloading/loading datasets, visualizing results, testing, and verifying gradients.

---

## Project Structure

```text
winter_proj_scale/ (GitHub: project-avalanche)
├── .gitignore              # Files/folders excluded from Git (venv, caches, datasets, secrets)
├── README.md               # Project overview, setup, and checkpoint tracker
├── pyproject.toml          # Package metadata and src-layout / pytest configuration
├── requirements.txt        # Core runtime dependency (NumPy only)
├── requirements-dev.txt    # Dev & testing dependencies (pytest, etc.)
├── src/
│   └── avalanche/
│       ├── __init__.py          # Core library package root (Tensor, data, losses, models, nn, optim, training)
│       ├── tensor.py            # NumPy-only Tensor & reverse-mode autograd engine
│       ├── nn.py                # Module, Linear, ReLU, Softmax, Sequential
│       ├── losses.py            # Numerically stable softmax, log_softmax, cross_entropy
│       ├── optim.py             # Optimizer, SGD (momentum/L2), Adam (bias-corrected)
│       ├── data.py              # MNIST & Fashion-MNIST IDX downloader/parser, batch_iterator
│       ├── models.py            # Reusable model architectures (MLP, SimpleCNN)
│       ├── conv.py              # Naive conv2d, vectorized im2col/col2im, max_pool2d
│       └── training.py          # Reusable evaluate(), train_epoch(), and fit() loops
├── tests/
│   ├── __init__.py              # Makes tests importable as a package
│   ├── gradcheck.py             # PyTorch-free central finite-difference checker
│   ├── test_setup.py            # Environment and package smoke tests
│   ├── test_tensor_basic.py     # Core Tensor, graph, +, *, and broadcasting tests
│   ├── test_tensor_arithmetic.py # Negation, -, /, **, and reflected op tests
│   ├── test_tensor_ops.py       # matmul, sum, mean, exp, log, reshape, transpose tests
│   ├── test_autograd_gradcheck.py # Finite-difference checks & autograd stress tests
│   ├── test_nn_basic.py         # Module, Linear, ReLU, and Sequential tests
│   ├── test_losses.py           # Softmax, log_softmax, and CrossEntropyLoss tests
│   ├── test_optim.py            # SGD/Adam trajectory & XOR training tests
│   ├── test_mlp_pipeline.py     # Offline IDX parsing, batching, MLP, and fit() tests
│   └── test_conv_pool.py        # Naive vs im2col benchmark, Conv2D, MaxPool2D, CNN tests
├── examples/
│   ├── train_mnist_mlp.py       # Configurable MNIST MLP training & plotting script
│   └── train_fashion_mnist_cnn.py # Configurable Fashion-MNIST CNN training & plotting script
├── datasets/                    # Local dataset storage (contents git-ignored)
├── reports/
│   ├── mnist_mlp_curves.png     # MNIST MLP loss & accuracy curves
│   ├── mnist_mlp_metrics.json   # MNIST MLP seed, config, history, & final metrics
│   ├── fashion_mnist_cnn_curves.png   # Fashion-MNIST CNN loss & accuracy curves
│   └── fashion_mnist_cnn_metrics.json # Fashion-MNIST CNN config, history, & metrics
└── docs/
    └── glossary.md              # Beginner-friendly terminology glossary
```

---

## Installation & Environment Setup

### 1. Local Virtual Environment (Windows PowerShell)

```powershell
# Create the virtual environment inside the project root
python -m venv .venv

# Install development/testing dependencies (includes NumPy and pytest)
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

# Install Project Avalanche in editable mode
.venv\Scripts\python.exe -m pip install -e .
```

### 2. Configure the Python Interpreter in PyCharm

1. Open the project folder (`d:\Projects\winter_proj_scale`) in **PyCharm**.
2. Go to **File → Settings** (or press `Ctrl+Alt+S`).
3. Navigate to **Project: winter_proj_scale → Python Interpreter**.
4. Click **Add Interpreter → Add Local Interpreter...**.
5. Choose **Select existing** (or **Virtualenv Environment → Existing**), and browse to:
   `d:\Projects\winter_proj_scale\.venv\Scripts\python.exe`
6. Click **OK** / **Apply**. PyCharm will now use the project's `.venv` for running scripts, debugging, and `pytest`.

---

## Implemented Features

- **Checkpoint 0**: Git repository initialization, private GitHub repository connection (`project-avalanche`), clean `src/` package layout, strict dependency separation (`requirements.txt` vs `requirements-dev.txt`), local `.venv`, smoke tests, and beginner glossary.
- **Checkpoint 1**: NumPy-only `Tensor` class and reverse-mode automatic differentiation engine in `src/avalanche/tensor.py`:
  - Dynamic computational graph construction, topological sort (DFS), `backward()`, `zero_grad()`, `float32`/`float64` preservation, and gradient accumulation with `unbroadcast`.
  - Operations: `+`, `-`, unary `-`, `*`, `/`, `**` (including `0 ** 0` safeguard and reflected non-commutative ops), `@` (1D/2D/3D+ batched & broadcasted), `sum`, `mean`, `exp`, `log`, `relu`, `reshape`, and `transpose` / `.T`.
  - Verified against both PyTorch (`torch.float64` / `float32`) and an independent central finite-difference checker (`tests/gradcheck.py`).
- **Checkpoint 2**: Neural network building blocks (`src/avalanche/nn.py`, `losses.py`, `optim.py`):
  - Layers: `Module`, `Linear` (He/Kaiming normal init), `ReLU`, `Softmax`, and `Sequential`.
  - Losses & activations: numerically stable `softmax`, `log_softmax`, `cross_entropy`, and `CrossEntropyLoss` using the Log-Sum-Exp trick directly on raw logits (verified on extreme `±1000` logits).
  - Optimizers: `Optimizer`, `SGD` (with momentum & weight decay), and `Adam` (bias-corrected 1st/2nd moments & weight decay), verified against PyTorch trajectories (`≤ 2.22e-16`) and an end-to-end 2D XOR classification training run (100.0% accuracy).
- **Checkpoint 3**: Real-world image pipeline & MNIST MLP (`src/avalanche/data.py`, `models.py`, `training.py`, `examples/train_mnist_mlp.py`):
  - Pure-stdlib/NumPy MNIST IDX downloader & parser, train-only standardization (no leakage), flattening, deterministic `batch_iterator`, configurable `MLP`, and reusable `evaluate()` / `train_epoch()` / `fit()` loops.
  - Trained `MLP([784, 256, 128, 10])` on MNIST to **97.90% test accuracy** (`test_loss=0.0716`) in `42.70s` — beating the 97% target!
- **Checkpoint 4**: CNNs & Fashion-MNIST (`src/avalanche/conv.py`, `nn.py`, `models.py`, `data.py`, `examples/train_fashion_mnist_cnn.py`):
  - Reference `conv2d_naive` plus vectorized `im2col` / `col2im` `Conv2D` (**210×–230× faster** than naive loops in our benchmark!).
  - `MaxPool2D` (zero-copy strided `2×2` fast path + general `-inf`-padded `im2col` path with PyTorch-matching tie-breaking) and `Flatten`.
  - Trained `SimpleCNN(conv=(12, 24), fc=96)` on Fashion-MNIST with random horizontal flips to **91.31% test accuracy** (`test_loss=0.2414`, peak val acc `92.00%`) — beating the 90% target!

### Quick Usage Example

```python
from avalanche import Tensor, nn, losses, optim

model = nn.Sequential(
    nn.Linear(2, 16),
    nn.ReLU(),
    nn.Linear(16, 2),
)
criterion = losses.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.05)

# One training step
optimizer.zero_grad()
logits = model(Tensor(x_batch))
loss = criterion(logits, y_batch)
loss.backward()
optimizer.step()
```

---

## Checkpoint Completion Status

| Checkpoint | Milestone | Status |
| :--- | :--- | :--- |
| **Checkpoint 0** | Repository & Environment Setup | Complete |
| **Checkpoint 1** | Automatic Differentiation Engine (Autograd) | Complete |
| **Checkpoint 2** | Building Blocks (Linear, ReLU, Softmax, Cross-Entropy, SGD, Adam) | Complete |
| **Checkpoint 3** | First Model — MLP on MNIST (Target: ≥ 97% test accuracy) | Complete (97.90%) |
| **Checkpoint 4** | Going Deeper — CNN on Fashion-MNIST (Target: ≥ 90% test accuracy) | Complete (91.31%) |
| **Checkpoint 5** | Bonus Objectives (CIFAR-10, Self-Attention, CuPy GPU, Benchmarks) | Pending |

---

## Running Tests

Run the test suite from the repository root using the project virtual environment:

```powershell
.venv\Scripts\python.exe -m pytest -v
```

To also print live side-by-side Avalanche vs. PyTorch and finite-difference comparisons:

```powershell
.venv\Scripts\python.exe -m pytest -v -s
```

---

## Running Models

### MNIST MLP (Checkpoint 3)

Train with the default configuration (`[784, 256, 128, 10]`, Adam, 15 epochs, batch size 128, `lr=1e-3` decaying to `5e-4` at Epoch 10):

```powershell
.venv\Scripts\python.exe examples\train_mnist_mlp.py
```

All hyperparameters are configurable via CLI flags — for example:

```powershell
.venv\Scripts\python.exe examples\train_mnist_mlp.py --hidden-dims 512 256 --epochs 20 --batch-size 64 --optimizer sgd --lr 0.01 --momentum 0.9
```

Training curves and full JSON experiment logs are saved to `reports/mnist_mlp_curves.png` and `reports/mnist_mlp_metrics.json`.

### Fashion-MNIST CNN (Checkpoint 4)

Train with the default configuration (`SimpleCNN(conv=(12, 24), fc=96)`, Adam, 10 epochs, batch size 128, `lr=2e-3` decaying `×0.3` at Epoch 7, random horizontal flips):

```powershell
.venv\Scripts\python.exe -u examples\train_fashion_mnist_cnn.py
```

All hyperparameters are configurable (e.g., `--conv-channels 16 32 --hidden-dim 128 --epochs 12 --no-random-hflip`). Curves and logs are saved to `reports/fashion_mnist_cnn_curves.png` and `reports/fashion_mnist_cnn_metrics.json`.

---

## Results & Achievements

### Checkpoint 3 — MNIST MLP

| Metric | Value |
| :--- | :--- |
| **Architecture** | `MLP([784, 256, 128, 10])` with `ReLU` (`235,146` trainable params, `float32`) |
| **Seed & Split** | `seed=42`, `55,000` train / `5,000` val / `10,000` test |
| **Normalization** | Train-only standardization (`mean=0.1307`, `std=0.3081`) |
| **Optimizer & Schedule** | `Adam(lr=1e-3, weight_decay=1e-4)`, `batch_size=128`, `15` epochs, `lr × 0.5` at Epoch `10` |
| **Final Train / Val Acc** | `99.45%` / `97.68%` (peak val acc: `98.28%` at Epoch 12) |
| **Final Test Accuracy** | **97.90%** (target: ≥ 97.0%) |
| **Final Test Loss** | **0.0716** |
| **Total Train Time** | `42.70s` (CPU, pure NumPy) |

Plots & raw logs: [reports/mnist_mlp_curves.png](reports/mnist_mlp_curves.png) | [reports/mnist_mlp_metrics.json](reports/mnist_mlp_metrics.json)

### Checkpoint 4 — Fashion-MNIST CNN

| Metric | Value |
| :--- | :--- |
| **Architecture** | `SimpleCNN(conv=(12, 24), fc=96, classes=10)` with `ReLU` + `MaxPool2D(2, 2)` (`116,698` trainable params, `float32`) |
| **Seed & Split** | `seed=42`, `55,000` train / `5,000` val / `10,000` test |
| **Normalization & Aug** | Train-only standardization (`mean=0.2860`, `std=0.3530`), random horizontal flip (`p=0.5`) |
| **Optimizer & Schedule** | `Adam(lr=2e-3, weight_decay=1e-4)`, `batch_size=128`, `10` epochs, `lr × 0.3` at Epoch `7` |
| **Final Train / Val Acc** | `93.92%` / `91.64%` (peak val acc: `92.00%` at Epoch 9) |
| **Final Test Accuracy** | **91.31%** (target: ≥ 90.0%) |
| **Final Test Loss** | **0.2414** |
| **Total Train Time** | `481.99s` (CPU, pure NumPy) |
| **`im2col` Speedup** | `210.6×–229.9×` faster than naive reference loops (`1.03–1.15ms` vs `237.9–241.6ms`) |

Plots & raw logs: [reports/fashion_mnist_cnn_curves.png](reports/fashion_mnist_cnn_curves.png) | [reports/fashion_mnist_cnn_metrics.json](reports/fashion_mnist_cnn_metrics.json)

---

## Glossary

See [docs/glossary.md](docs/glossary.md) for plain-language explanations of all technical terms introduced in this project.
