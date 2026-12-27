# Project Avalanche Glossary

A beginner-friendly glossary of the engineering and Machine Learning terminology introduced as we build Project Avalanche. New ML and deep learning terms will be added at the start of each checkpoint.

---

## Checkpoint 0 — Workflow & Engineering Terms

- **Git**: A distributed version control system that runs on your computer. It takes snapshots ("commits") of your project files over time so you can track every change, undo mistakes, and experiment safely.
- **GitHub**: A cloud hosting service for Git repositories. It stores a remote copy of your Git history so your code is backed up, accessible across devices (such as local PyCharm and Google Colab), and easy to review.
- **Repository (Repo)**: The project folder tracked by Git, containing all your source files, documentation, tests, and the hidden `.git/` folder that stores the full change history.
- **Commit**: A saved snapshot of your staged changes in Git, accompanied by a descriptive message (for example, `chore: initialize Project Avalanche`).
- **Branch**: An independent line of development in Git. Our primary branch is `main`, which holds the clean, working history of Project Avalanche.
- **`.gitignore`**: A special configuration file listing patterns of files and folders (like `.venv/`, `__pycache__/`, `.env`, and downloaded datasets) that Git should intentionally ignore and never upload to GitHub.
- **Virtual Environment (`.venv`)**: An isolated Python installation inside your project folder. Packages installed inside `.venv` belong only to Project Avalanche, preventing version conflicts with other Python projects on your system.
- **Dependency Separation**: Keeping the libraries required to *run* the core library (`requirements.txt`, which uses only `numpy`) strictly separate from libraries used only for *testing, gradient verification, dataset downloading, or plotting* (`requirements-dev.txt`).
- **`src` Layout**: Organizing the importable Python package inside a `src/` folder (`src/avalanche/`) rather than at the repository root. This ensures tests run against the properly installed package rather than accidental local imports.
- **Editable Install (`pip install -e .`)**: Installing the local package in "editable" (development) mode so Python can `import avalanche` from anywhere in the virtual environment while immediately reflecting edits made to files in `src/avalanche/`.
- **`pytest`**: A Python testing framework that discovers and runs automated test functions (such as files matching `tests/test_*.py`) to verify that code behaves as expected.

---

## Checkpoint 1 — Automatic Differentiation (Autograd)

- **Tensor**: A multi-dimensional container of numbers (backed by a NumPy array in Project Avalanche) wrapped with gradient metadata (`requires_grad`, `grad`) and hidden graph links (`_prev`, `_op`, `_backward`).
- **Scalar, Vector, and Matrix**: Everyday names for tensors by number of dimensions (`ndim`) — scalar (0D, shape `()`), vector (1D, shape `(n,)`), and matrix (2D, shape `(m, n)`). Higher-dimensional grids (3D+) represent batches, images, and feature maps.
- **Gradient**: The collection of partial derivatives of a scalar output (like `loss`) with respect to every element of an input tensor. `x.grad` always has the exact same shape as `x.data` and points in the direction that *increases* the output fastest.
- **Chain Rule (and Multivariable Fan-Out)**: The calculus rule for differentiating composed functions by multiplying local derivatives along a chain: $\frac{dz}{dx} = \frac{dz}{dy} \cdot \frac{dy}{dx}$. If a tensor branches out and feeds into multiple paths, its total gradient is the **sum** of the gradients flowing back from every branch.
- **Computational Differentiation**: Methods for computing derivatives in code: *symbolic* (algebraic rewriting, which blows up on large networks), *numerical* (finite differences, accurate for testing but far too slow for training), and *automatic* (exact and fast).
- **Automatic Differentiation (Reverse-Mode Autograd)**: Breaking complex computations into elementary operations (`+`, `*`, `@`, `exp`, `log`, etc.), recording each step during the forward pass, and applying the chain rule in reverse to get gradients for all parameters in a single backward sweep.
- **Computational Graph (DAG)**: A Directed Acyclic Graph formed dynamically during the forward pass, where nodes are `Tensor` objects and edges connect each output to the parent tensors that created it.
- **Leaf Tensor vs. Intermediate Tensor**: A *leaf tensor* is created directly by the user (like model weights or inputs) with no parents (`_prev == ()`). An *intermediate tensor* is produced by an operation on other tensors and carries a `_backward()` rule pointing back to its parents.
- **Backpropagation**: Running reverse-mode autograd backward from the output (`loss`) to the inputs, cascading local derivatives through the computational graph so every `requires_grad=True` tensor receives its gradient.
- **Topological Sort**: Ordering graph nodes (via depth-first search) so every parent appears *before* its children. Reversing that order guarantees a node receives its complete accumulated gradient before passing gradients further back.
- **Broadcasting & Unbroadcasting**: *Broadcasting* is NumPy's rule for aligning smaller shapes with larger ones (e.g., adding a `(3,)` bias to a `(2, 3)` batch) by virtually repeating elements. *Unbroadcasting* reverses this during backpropagation by summing upstream gradients over every prepended or stretched size-1 axis so `grad.shape` matches the original input shape.
- **Central Finite Differences (Numerical Gradient Checking)**: Estimating $\frac{\partial f}{\partial x_i} \approx \frac{f(x + \epsilon e_i) - f(x - \epsilon e_i)}{2\epsilon}$ using pure calculus. Used in `tests/gradcheck.py` to independently verify our analytical gradients without PyTorch.
- **`zero_grad()` & Gradient Accumulation**: Autograd adds (`+=`) incoming gradients instead of overwriting them, which makes multi-path graphs and micro-batch accumulation work automatically. Calling `zero_grad()` resets `tensor.grad = None` before starting a fresh training step.

---

## Checkpoint 2 — Neural Network Building Blocks

- **Weights & Biases**: The learnable parameters (`requires_grad=True`) inside a neural network. Weights ($W$) scale how strongly each input affects each output; biases ($b$) shift outputs up or down independently of the input.
- **Neural Network Layer (`Module`)**: A reusable building block that transforms input tensors using its own learnable parameters. Sharing a base `Module` class lets models collect every trainable parameter automatically with `model.parameters()` and reset them with `model.zero_grad()`.
- **Linear (Fully Connected) Layer & He/Kaiming Initialization**: Computes $Y = XW + b$ using matrix multiplication and broadcasted bias addition. *He/Kaiming initialization* fills $W$ with small random values scaled by $\sqrt{2 / \text{in\_features}}$ (and zeros for $b$) to break symmetry and keep activation magnitudes healthy when paired with ReLU.
- **Activation Function & Non-Linearity**: An element-wise non-linear function placed between Linear layers. Without it, stacking any number of Linear layers collapses mathematically into a single straight-line transformation.
- **ReLU (Rectified Linear Unit)**: Defined as $\text{ReLU}(x) = \max(0, x)$. Keeps positive values unchanged and zeroes out negatives; its gradient is `1` for $x > 0$ and `0` for $x \le 0$.
- **Logits**: The raw, unconstrained output scores produced by a classifier's final Linear layer before converting them into probabilities.
- **Softmax**: Converts a vector of logits into probabilities in $[0, 1]$ that sum to $1$: $\text{Softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$. Always shifts logits by subtracting $\max(z)$ first so `exp()` never overflows.
- **Cross-Entropy Loss**: Measures how poorly predicted probabilities match the true class label $y$: $\mathcal{L} = -\ln(p_y)$. Low when confident and correct; very high when confident and wrong.
- **Log-Sum-Exp (LSE) Trick**: Computing $\ln(\sum_j e^{z_j}) = m + \ln(\sum_j e^{z_j - m})$ where $m = \max_j z_j$. Used inside `log_softmax` and `cross_entropy` directly on raw logits to prevent both `exp(1000) = inf` overflow and `log(0) = -inf` underflow.
- **Optimizer**: Reads gradients computed by `loss.backward()` and updates each parameter's `.data` to reduce the loss. Every training step runs: `zero_grad()` → forward → `backward()` → `step()`.
- **SGD (Stochastic Gradient Descent), Momentum & Weight Decay**: Vanilla SGD steps downhill via $\theta \leftarrow \theta - \eta g$. *Momentum* adds a running velocity $v = \mu v + g$ to smooth out zigzags. *Weight decay* adds an L2 penalty term ($\lambda \theta$) to the gradient to discourage overly large weights.
- **Adam (Adaptive Moment Estimation) & Bias Correction**: Tracks two exponential moving averages per parameter — the 1st moment $m_t$ (smoothed gradient) and 2nd moment $v_t$ (smoothed squared gradient) — corrects their startup bias ($\hat{m}_t = m_t / (1-\beta_1^t)$, $\hat{v}_t = v_t / (1-\beta_2^t)$), and adapts each parameter's step size individually.

---

## Checkpoint 3 — Training an MLP on MNIST

- **MNIST**: A classic handwritten-digit benchmark dataset containing 70,000 grayscale images of digits `0` through `9` (60,000 training images and 10,000 test images), each `28 × 28` pixels.
- **Numerical Image Representation**: Computers store a grayscale image as a 2D matrix of pixel intensities from `0` (black) to `255` (white). A batch of `N` images becomes a 3D tensor of shape `(N, 28, 28)`.
- **Image Flattening**: Reshaping each 2D `28 × 28` image into a 1D vector of length `784` (`28 × 28 = 784`) so it can be fed directly into a `Linear` layer.
- **Multilayer Perceptron (MLP)**: A feedforward neural network built by stacking `Linear` layers with non-linear activations (`ReLU`) between them (e.g., `784 → 256 → 128 → 10`).
- **Forward Propagation**: Passing a batch of inputs layer by layer through the network to compute raw class scores (`logits`) and the resulting loss before backpropagation begins.
- **Training Epoch**: One complete pass over every example in the training set (for our MNIST split, all `55,000` training images).
- **Batch Size (Mini-Batch)**: The number of training examples processed together in a single forward/backward/step update (e.g., `128`). Mini-batches give smoother gradients than single samples while staying much faster and more memory-friendly than using all `55,000` images at once.
- **Learning Rate (and Learning Rate Decay)**: The step size controlling how far the optimizer moves parameters on each update. *Learning rate decay* lowers the learning rate partway through training (e.g., halving `1e-3 → 5e-4` at Epoch 10) so the model can settle cleanly into a sharper minimum instead of bouncing around.
- **Training Loss & Validation Loss**: *Training loss* measures error on the data the model learns from. *Validation loss* measures error on a separate held-out split (`5,000` images here) that the optimizer never trains on, letting us monitor generalization during training.
- **Test Accuracy (and Train/Val/Test Split)**: The fraction of unseen test images (`10,000` images) classified correctly after training finishes. Keeping **train**, **validation**, and **test** strictly separate ensures our final score honestly measures performance on brand-new data.
- **Pixel Normalization / Standardization**: First scaling pixel integers from `[0, 255]` to `[0.0, 1.0]`, then subtracting the training set mean (`μ ≈ 0.1307`) and dividing by the training set standard deviation (`σ ≈ 0.3081`). Centered, unit-variance inputs make gradients much better behaved and speed up convergence. Statistics are always computed strictly from `x_train` to prevent data leakage.
- **Overfitting (and Weight Decay)**: When a model memorizes training examples rather than learning general patterns — visible when training accuracy approaches `100%` while validation loss flattens or creeps upward. Regularization techniques like *weight decay* (L2 penalty) help keep weights controlled.

---

## Checkpoint 4 — Convolutional Neural Networks (CNNs) on Fashion-MNIST

- **Convolutional Neural Network (CNN)**: A neural network tailored for grid-like data (images). It preserves the 2D spatial layout `(C, H, W)` and applies small shared pattern detectors across the image to recognize edges, textures, parts, and objects.
- **Why CNNs Beat MLPs on Images**: Flattening breaks spatial neighborhood relationships and forces an MLP to learn separate weights for every pixel coordinate. CNNs share small filters across all positions, dramatically cutting parameter count and providing translation sensitivity.
- **Convolution (Cross-Correlation)**: Sliding a small weight grid (kernel) across an image, multiplying overlapping values element-wise, summing them up, and adding a bias at each valid position.
- **Filter / Kernel**: A small learnable weight grid (e.g., `3 × 3`) acting as a pattern detector — such as vertical edges, sleeves, or shoe soles.
- **Input Channels & Output Channels**: In NCHW layout `(N, C, H, W)`, `in_channels` is the depth of the incoming tensor (`1` for grayscale, `3` for RGB). `out_channels` is the number of distinct filters learned by the layer; full weight shape is `(out_channels, in_channels, K_h, K_w)`.
- **Stride**: How many pixels the kernel jumps per step (`stride=1` scans densely; `stride=2` skips every other position, roughly halving spatial dimensions).
- **Padding**: Adding a border of `0`s (or `-inf` for max pooling!) around an input's height and width so output spatial sizes stay controlled (e.g., `padding=1` with a `3 × 3` kernel and `stride=1` preserves `28 × 28`).
- **Feature Map**: The 2D activation grid produced by one filter sliding across an image — a spatial heatmap showing where that pattern appeared strongly.
- **Max Pooling (`MaxPool2D`)**: Downsampling each feature map by keeping only the maximum value inside each window (e.g., `2 × 2`, `stride=2` halves `28×28 → 14×14 → 7×7`). During backpropagation, gradients flow **only** to the winning maximum index inside each window.
- **`im2col` / `col2im`**: Rearranging every sliding image patch into rows of a 2D matrix so the entire batch convolution becomes one fast BLAS matrix multiplication (`cols @ W_col`). `col2im` reverses the mapping during backprop by accumulating overlapping patch gradients back into image coordinates.
- **Why Plain Python Loops Are Slow**: Computing millions of output pixels inside nested Python `for` loops incurs massive interpreter overhead per iteration. Vectorized `im2col` + NumPy `@` delegates the arithmetic to compiled C/BLAS routines (over **200× faster** in our benchmark!).
- **Fashion-MNIST**: A drop-in replacement for MNIST featuring 70,000 `28 × 28` grayscale clothing images across 10 classes (T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot) — noticeably harder than handwritten digits.
- **Data Augmentation (Random Horizontal Flip)**: Randomly flipping training images left-to-right (50% chance per image) during training only. This synthetically increases visual variety without touching validation/test sets, helping reduce overfitting.
