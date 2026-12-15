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
