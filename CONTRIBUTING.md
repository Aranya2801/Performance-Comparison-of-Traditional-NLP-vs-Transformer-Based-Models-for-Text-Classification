# Contributing to NLP Benchmark Suite

Thank you for your interest in contributing! This document provides guidelines and best practices.

## Table of Contents
- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Pull Request Process](#pull-request-process)
- [Coding Standards](#coding-standards)
- [Adding New Models](#adding-new-models)
- [Adding New Datasets](#adding-new-datasets)

---

## Code of Conduct

This project follows our [Code of Conduct](CODE_OF_CONDUCT.md). Please read it before contributing.

---

## Getting Started

1. **Fork** the repository on GitHub
2. **Clone** your fork locally:
   ```bash
   git clone https://github.com/YOUR-USERNAME/nlp-benchmark-suite.git
   cd nlp-benchmark-suite
   ```
3. **Create a branch** for your feature:
   ```bash
   git checkout -b feature/your-feature-name
   ```

---

## Development Setup

```bash
# Install in editable mode with dev dependencies
pip install -e ".[dev]"

# Install pre-commit hooks (REQUIRED)
pre-commit install

# Download NLTK resources
python -c "import nltk; [nltk.download(r) for r in ['punkt','stopwords','wordnet','omw-1.4','punkt_tab']]"

# Run tests to verify setup
pytest tests/ -m "not slow" -v
```

---

## Pull Request Process

1. Ensure all tests pass: `pytest tests/ -v`
2. Ensure code quality: `pre-commit run --all-files`
3. Add tests for new functionality (minimum 80% coverage on new code)
4. Update relevant documentation
5. Update `CHANGELOG.md` with a brief description of changes
6. Submit PR against the `develop` branch (not `main`)

### PR Title Format
```
[type]: brief description

Types: feat, fix, docs, test, refactor, perf, ci, chore
Examples:
  feat: add ELECTRA-large model support
  fix: resolve SHAP memory leak on large batches
  docs: update API reference for /predict endpoint
```

---

## Coding Standards

This project uses:
- **Black** for formatting (`line-length=100`)
- **Ruff** for linting
- **MyPy** for type checking
- **Google-style docstrings**

### Docstring Example
```python
def train_model(
    X_train: list[str],
    y_train: np.ndarray,
    model_name: str = "logistic_regression",
) -> TrainingResult:
    """Train a single classifier and return metrics.

    Args:
        X_train: List of preprocessed training texts.
        y_train: Integer label array of shape (n_samples,).
        model_name: Classifier key from CLASSIFIERS registry.

    Returns:
        TrainingResult with metrics, timing, and fitted pipeline.

    Raises:
        ValueError: If model_name is not in the CLASSIFIERS registry.

    Example:
        >>> result = train_model(texts, labels, "svm")
        >>> print(f"F1: {result.metrics['f1']:.4f}")
    """
```

---

## Adding New Models

### Adding a Traditional Classifier

Edit `models/traditional/trainer.py`:

```python
# 1. Add to CLASSIFIERS dict
CLASSIFIERS: dict[str, Any] = {
    ...
    "your_model": YourClassifier(param1=value1, random_state=42),
}
```

Then add tests in `tests/test_suite.py`:
```python
def test_your_model(self, sample_texts, sample_labels):
    results = self.trainer.train_all(
        X_train, X_test, y_train, y_test,
        models=["your_model"], extractors=["tfidf"],
    )
    assert results[0].metrics["f1"] >= 0.0
```

### Adding a Transformer Model

Edit `models/transformers/trainer.py`:
```python
MODEL_REGISTRY: dict[str, str] = {
    ...
    "your_model_key": "org/model-name-on-huggingface",
}
```

Add the model config to `configs/config.yaml` under `transformer_models:`.

---

## Adding New Datasets

1. Add dataset config to `scripts/download_datasets.py`:
```python
DATASETS["your_dataset"] = {
    "hf_name": "huggingface/dataset-name",
    "text_col": "text",
    "label_col": "label",
    "label_names": ["class_0", "class_1"],
    "description": "Brief description (N classes, K samples)",
}
```

2. Add to `configs/config.yaml` under `datasets:`:
```yaml
your_dataset:
  name: "Your Dataset"
  source: "huggingface"
  hf_name: "huggingface/dataset-name"
  num_classes: 2
  task: "sentiment_analysis"
```

3. Add to the `SUPPORTED_DATASETS` dict in `backend/core/data_processor.py`.

---

## Reporting Bugs

When filing a bug report, include:
- Python and OS version
- Full error traceback
- Minimal reproducible example
- Expected vs actual behavior

Use the [bug report template](.github/ISSUE_TEMPLATE/bug_report.md).

---

## Questions?

Open a [Discussion](https://github.com/nlp-benchmark-suite/nlp-benchmark/discussions) for questions, ideas, or general feedback.
