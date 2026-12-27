# Project Avalanche

A small deep learning library built from scratch using **NumPy**, created to understand what happens internally when we run `loss.backward()` — from tracking operations and building computational graphs to backpropagation, optimizers, and training neural networks.

---

## Project Objectives & Strict Rules

- **Core Library (`src/avalanche/`)**: Uses **NumPy only** for numerical computations (plus Python's standard library). No PyTorch, TensorFlow, JAX, or external autograd engines are used to implement `avalanche`.
- **Dependency Separation**:
  - `requirements.txt` contains **only** the core library dependency (`numpy`).
  - `requirements-dev.txt` contains development, testing, and verification tools (`pytest`, and `torch` strictly for gradient verification in `tests/`; `matplotlib` will be added in Checkpoint 3 for training curves).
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
│       ├── __init__.py          # Core library package root (Tensor, nn, losses, optim)
│       ├── tensor.py            # NumPy-only Tensor & reverse-mode autograd engine
│       ├── nn.py                # Module, Linear, ReLU, Softmax, Sequential
│       ├── losses.py            # Numerically stable softmax, log_softmax, cross_entropy
│       └── optim.py             # Optimizer, SGD (momentum/L2), Adam (bias-corrected)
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
│   └── test_optim.py            # SGD/Adam trajectory & XOR training tests
├── examples/               # Runnable examples and training scripts
├── datasets/               # Local dataset storage (contents git-ignored)
├── reports/                # Saved training curves and experiment logs
└── docs/
    └── glossary.md         # Beginner-friendly terminology glossary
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
| **Checkpoint 3** | First Model — MLP on MNIST (Target: ≥ 97% test accuracy) | Pending |
| **Checkpoint 4** | Going Deeper — CNN on Fashion-MNIST (Target: ≥ 90% test accuracy) | Pending |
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

*Training scripts and model execution commands will be added starting in Checkpoint 3 (MLP on MNIST) and Checkpoint 4 (CNN on Fashion-MNIST).*

---

## Results & Achievements

*Training curves, experiment logs, and final accuracy benchmarks will be recorded here and saved under `reports/` as models are trained.*

---

## Glossary

See [docs/glossary.md](docs/glossary.md) for plain-language explanations of all technical terms introduced in this project.
