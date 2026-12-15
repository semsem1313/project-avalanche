# Project Avalanche

A small deep learning library built from scratch using **NumPy**, created to understand what happens internally when we run `loss.backward()` — from tracking operations and building computational graphs to backpropagation, optimizers, and training neural networks.

> **Why "Avalanche"?** In backpropagation, gradients flow backward from the output loss through the computational graph, one layer triggering the next — like an avalanche.

---

## Project Objectives & Strict Rules

- **Core Library (`src/avalanche/`)**: Uses **NumPy only** for numerical computations (plus Python's standard library). No PyTorch, TensorFlow, JAX, or external autograd engines are used to implement `avalanche`.
- **Dependency Separation**:
  - `requirements.txt` contains **only** the core library dependency (`numpy`).
  - `requirements-dev.txt` contains development, testing, and verification tools (currently `pytest`; later checkpoints will add verification/plotting tools such as `torch` for gradient checking and `matplotlib` for training curves).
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
│       └── __init__.py     # Core library package root
├── tests/
│   └── test_setup.py       # Environment and package smoke tests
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

---

## Checkpoint Completion Status

| Checkpoint | Milestone | Status |
| :--- | :--- | :--- |
| **Checkpoint 0** | Repository & Environment Setup | Complete |
| **Checkpoint 1** | Automatic Differentiation Engine (Autograd) | Pending |
| **Checkpoint 2** | Building Blocks (Linear, ReLU, Softmax, Cross-Entropy, SGD, Adam) | Pending |
| **Checkpoint 3** | First Model — MLP on MNIST (Target: ≥ 97% test accuracy) | Pending |
| **Checkpoint 4** | Going Deeper — CNN on Fashion-MNIST (Target: ≥ 90% test accuracy) | Pending |
| **Checkpoint 5** | Bonus Objectives (CIFAR-10, Self-Attention, CuPy GPU, Benchmarks) | Pending |

---

## Running Tests

Run the test suite from the repository root using the project virtual environment:

```powershell
.venv\Scripts\python.exe -m pytest -v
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
