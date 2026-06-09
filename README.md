# PyTorch Computer Vision Practice

PyTorch computer vision project using FashionMNIST: data loading, visualization, DataLoader pipelines, baseline linear model, MLP, and CNN (TinyVGG-style), with training/testing loops, CPU vs MPS timing, and model comparison by loss, accuracy, and runtime in Jupyter notebooks.

## Project Structure

- `helper_functions.py` - Reusable utility functions (accuracy, plotting, timing, etc.).
- `Fundamental/00_pytorch_fundamentals.ipynb` - Core PyTorch tensor basics.
- `Fundamental/01_pytorch_workflow.ipynb` - End-to-end workflow for a simple model.
- `Fundamental/02_pytorch_cllassification.ipynb` - Classification fundamentals.
- `Fundamental/03_pytorch_computervision.ipynb` - FashionMNIST computer vision experiments.
- `Fundamental/data/` - Downloaded dataset files (ignored by git).
- `Fundamental/models/` - Saved model weights (ignored by git).

## Quick Start

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install torch torchvision matplotlib pandas tqdm
```

3. Open and run notebooks in order from `Fundamental/`.

## Notes

- Device selection supports Apple Silicon via MPS when available.
- Keep large dataset/model artifacts out of version control via `.gitignore`.
