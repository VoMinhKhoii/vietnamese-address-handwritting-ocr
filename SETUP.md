# Setup Guide for Vietnamese OCR Project

This project now uses **`uv`** for modern, high-performance Python package and project management.

## Installation

If you haven't already, install `uv` on your system:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Quick Start (Modern `uv` Workflow)

The project is now a standard `uv` project with a `pyproject.toml`.

### 1. Sync Dependencies
To ensure your environment is up-to-date with all required packages:
```bash
uv sync
```
This will automatically create a `.venv` (if it doesn't exist) and install all dependencies from `pyproject.toml`.

### 2. Run Notebooks (VS Code)
1. Open any notebook (`.ipynb` file).
2. Click the **Kernel Selector** in the top right.
3. Choose the interpreter from the project's `.venv`:
   - It should appear as **"Python 3.12.x (.venv)"**.
   - If you don't see it, select **"Select Another Kernel..."** -> **"Python Environments"** and browse to `.venv/bin/python`.
4. Run your cells!

### 3. Run Commands via `uv`
You don't need to manually activate the virtual environment. Use `uv run`:
```bash
# Start Jupyter Lab
uv run jupyter lab

# Run a Python script
uv run verify_ctc.py
```

## Key Dependencies
The project is optimized for **Apple Silicon (M2 Max)**:
- `tensorflow-macos` & `tensorflow-metal`: For GPU-accelerated training.
- `opencv-python`: Image processing.
- `ipykernel` & `jupyter`: For notebook support.
- `editdistance`: For CER/WER metrics.

## Project Structure
- `pyproject.toml`: Modern dependency management.
- `uv.lock`: Locked versions for reproducibility.
- `.venv/`: The managed virtual environment.

## Troubleshooting

**Kernel not showing in VS Code?**
1. Reload VS Code (`Cmd+Shift+P` -> "Developer: Reload Window").
2. Ensure you have the **Python** and **Jupyter** extensions installed.
3. Check that the `.venv` directory contains a valid Python interpreter.

**Adding new packages:**
```bash
uv add <package-name>
```

**Removing packages:**
```bash
uv remove <package-name>
```

---
Happy coding! 🚀

