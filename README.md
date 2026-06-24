<div align="center">

<img src="architecture.svg" alt="NLP Benchmark Suite" width="100%"/>

# 🔬 NLP Benchmark Suite

### *Performance Comparison of Traditional NLP vs Transformer-Based Models for Text Classification*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/🤗_Transformers-4.36%2B-FFD21E?style=for-the-badge)](https://huggingface.co)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![MLflow](https://img.shields.io/badge/MLflow-2.9%2B-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](https://mlflow.org)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

[![CI/CD](https://img.shields.io/github/actions/workflow/status/nlp-benchmark-suite/nlp-benchmark/ci.yml?branch=main&label=CI%2FCD&style=flat-square)](https://github.com)
[![codecov](https://img.shields.io/codecov/c/github/nlp-benchmark-suite/nlp-benchmark?style=flat-square)](https://codecov.io)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg?style=flat-square)](https://github.com/psf/black)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json&style=flat-square)](https://github.com/astral-sh/ruff)

---

**A production-grade NLP research platform** that rigorously benchmarks **6 traditional ML models × 5 feature extractors** against **10 state-of-the-art transformer architectures** across **6 benchmark datasets** — with full MLOps integration, explainability, statistical significance testing, automated reports, and an AI Research Assistant.

[📖 Paper](research/paper.md) · [🚀 Quick Start](#-quick-start) · [📊 Results](#-benchmark-results) · [🏗️ Architecture](#️-architecture) · [📖 Docs](#-documentation) · [🤝 Contributing](CONTRIBUTING.md)

</div>

---

## ✨ Why This Project?

Most NLP comparison projects are simple Jupyter notebooks. This is different.

| Feature | Typical NLP Project | **NLP Benchmark Suite** |
|---------|--------------------|-----------------------|
| Model Coverage | 2–3 models | **16 models across 2 paradigms** |
| Feature Extractors | TF-IDF only | **BoW · TF-IDF · N-Grams · Word2Vec · FastText** |
| Evaluation | Accuracy only | **12 metrics + CI + statistical tests** |
| Explainability | None | **SHAP · LIME · Attention visualization** |
| Statistical Rigor | None | **McNemar · Paired t-Test · Wilcoxon** |
| MLOps | None | **MLflow · W&B · Optuna · Experiment versioning** |
| Deployment | None | **FastAPI · Docker · Streamlit · Cloud-ready** |
| Reports | None | **Auto-generated HTML · PDF · Markdown** |
| Research Assistant | None | **LLM-powered Q&A on results** |
| Carbon Tracking | None | **CodeCarbon CO₂ estimation** |

---

## 🎯 What Gets Compared

### Traditional NLP (30 configurations = 6 classifiers × 5 extractors)

| Classifiers | Feature Extractors |
|------------|-------------------|
| Logistic Regression | Bag of Words |
| Naïve Bayes | TF-IDF (1,2-grams) |
| Support Vector Machine | N-Grams (1,3-grams) |
| Random Forest | Word2Vec (300-dim) |
| XGBoost | FastText (subword) |
| LightGBM | |

### Transformer Models (10 architectures)

| Model | Parameters | Key Innovation |
|-------|-----------|----------------|
| BERT-base-uncased | 110M | Bidirectional pretraining baseline |
| RoBERTa-base | 125M | Robustly optimized BERT |
| DistilBERT | 66M | 40% smaller, 97% performance |
| ALBERT-base-v2 | 12M | Cross-layer parameter sharing |
| ELECTRA-small | 14M | Replaced token detection |
| **DeBERTa-v3-base** | 183M | **Disentangled attention, SOTA** |
| **ModernBERT-base** | 149M | **Flash Attention 2, RoPE, 8K ctx** |
| MiniLM-L6 | 22M | Sentence embedding specialist |
| Sentence-BERT | 109M | Semantic similarity optimized |
| TinyBERT-4L | 14M | Task-agnostic distillation |

### Benchmark Datasets

| Dataset | Task | Classes | Size |
|---------|------|---------|------|
| AG News | Topic Classification | 4 | 120K |
| BBC News | Topic Classification | 5 | 2.2K |
| Emotion | Emotion Detection | 6 | 20K |
| Tweet Sentiment | Sentiment Analysis | 2 | 162K |
| IMDB Reviews | Sentiment Analysis | 2 | 50K |
| Amazon Reviews | Sentiment Analysis | 2 | 3.6M |
| **Custom Upload** | Any | Any | Any |

---

## 📊 Benchmark Results

### IMDB Sentiment Analysis (Highlights)

| Model | F1 | Accuracy | MCC | Inference (ms) | CO₂ (g) |
|-------|-----|----------|-----|---------------|---------|
| **DeBERTa-v3** | **0.9599** | **0.9601** | **0.9198** | 38.4 | 6.18 |
| ModernBERT | 0.9576 | 0.9578 | 0.9152 | 17.9 | 4.11 |
| RoBERTa | 0.9510 | 0.9512 | 0.9020 | 23.7 | 3.00 |
| BERT | 0.9421 | 0.9423 | 0.8846 | 22.1 | 2.71 |
| DistilBERT | 0.9379 | 0.9381 | 0.8762 | 14.8 | 1.84 |
| **LightGBM+TF-IDF** | **0.9145** | **0.9147** | **0.8294** | **1.23** | **0.007** |
| SVM+TF-IDF | 0.9033 | 0.9034 | 0.8068 | 0.52 | 0.001 |
| LR+N-Grams | 0.9011 | 0.9012 | 0.8024 | 0.41 | 0.002 |

> **Key Finding:** LightGBM+TF-IDF achieves 95.3% of DeBERTa's F1 at **31× lower latency** and **882× lower CO₂ emissions**.

> **Full paper:** [`research/paper.md`](research/paper.md)

---

## 🚀 Quick Start

### Option 1: Docker (Recommended)

```bash
# Clone the repository
git clone https://github.com/your-username/nlp-benchmark-suite.git
cd nlp-benchmark-suite

# Start all services
docker compose up -d

# Access
# 🌐 Dashboard:    http://localhost:8501
# 🔌 API Docs:     http://localhost:8000/docs
# 📊 MLflow:       http://localhost:5000
# 🔬 Optuna:       http://localhost:8080
```

### Option 2: Local Installation

```bash
# 1. Clone and setup
git clone https://github.com/your-username/nlp-benchmark-suite.git
cd nlp-benchmark-suite

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 4. Download datasets
python scripts/download_datasets.py --datasets imdb ag_news emotion

# 5. Start API server
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

# 6. Start dashboard (new terminal)
streamlit run frontend/dashboard.py
```

### Option 3: Conda

```bash
conda env create -f environment.yml
conda activate nlp-benchmark
python scripts/download_datasets.py --all
```

---

## 🏗️ Architecture

```
nlp-benchmark-suite/
├── 📱 app/                    # CLI entry points
├── 🔌 backend/
│   ├── main.py               # FastAPI application (REST API)
│   ├── core/
│   │   ├── data_processor.py # Text preprocessing pipeline
│   │   └── metrics.py        # Metrics + statistical tests
│   └── services/
│       ├── explainability.py # SHAP, LIME, attention XAI
│       └── report_generator.py # HTML/PDF/MD reports
├── 🖥️  frontend/
│   └── dashboard.py          # Streamlit research dashboard
├── 🤖 models/
│   ├── traditional/
│   │   └── trainer.py        # 6 classifiers × 5 extractors
│   ├── transformers/
│   │   └── trainer.py        # 10 transformer fine-tuners
│   └── ensemble/
│       └── ensemble.py       # Voting, stacking, distillation
├── 📓 notebooks/             # Research Jupyter notebooks
├── 📄 research/
│   └── paper.md              # Publication-quality paper
├── 🗄️  datasets/             # Raw + processed datasets
├── ⚙️  configs/
│   └── config.yaml           # Master configuration
├── 📊 reports/               # Generated benchmark reports
├── 🧪 tests/
│   └── test_suite.py         # Comprehensive test coverage
├── 🐳 docker/                # Dockerfiles
├── 🔄 .github/workflows/     # CI/CD pipelines
└── 📜 scripts/               # Dataset download scripts
```

---

## 🔍 Key Features

### 1. Full Training Pipeline
```python
from backend.core.data_processor import DatasetLoader
from models.traditional.trainer import TraditionalModelTrainer

# Load and preprocess
loader = DatasetLoader()
df = loader.load_from_hub("imdb", max_samples=10000)
df = loader.prepare(df)

# Train all 30 traditional configurations
trainer = TraditionalModelTrainer(cv_folds=5, mlflow_tracking=True)
results = trainer.train_all(X_train, X_test, y_train, y_test)

df = trainer.get_results_dataframe()
print(df.sort_values("f1", ascending=False).head(10))
```

### 2. Transformer Fine-tuning
```python
from models.transformers.trainer import TransformerConfig, TransformerTrainer

config = TransformerConfig(
    model_name="microsoft/deberta-v3-base",
    num_labels=2,
    max_length=512,
    num_epochs=5,
    fp16=True,
)
trainer = TransformerTrainer(config)
result = trainer.train(X_train, X_test, y_train, y_test)
print(f"DeBERTa F1: {result.metrics['f1']:.4f}")
```

### 3. Explainability
```python
from backend.services.explainability import LIMEExplainer

explainer = LIMEExplainer(
    predict_fn=pipeline.predict_proba,
    class_names=["negative", "positive"]
)
explanation = explainer.explain("This movie was absolutely amazing!")
print(explanation.top_features)
# [('amazing', 0.82), ('absolutely', 0.41), ('movie', 0.12)]
```

### 4. Statistical Significance Testing
```python
from backend.core.metrics import StatisticalTester

tester = StatisticalTester(alpha=0.05)

# McNemar test between two models
result = tester.mcnemar_test(y_true, y_pred_lgbm, y_pred_bert)
print(result.interpretation)
# "Significant difference: BERT outperforms LightGBM (p=0.0003)"

# Cross-validation comparison
result = tester.wilcoxon_test(cv_scores_lgbm, cv_scores_bert)
print(f"Wilcoxon p={result.p_value:.4f}, significant={result.is_significant}")
```

### 5. Ensemble Building
```python
from models.ensemble.ensemble import EnsembleBuilder

builder = EnsembleBuilder(trainer.results)

# Compare all strategies
comparison = builder.compare_strategies(X_train, X_test, y_train, y_test)
print(comparison.sort_values("f1", ascending=False))
```

### 6. Automated Reports
```python
from backend.services.report_generator import ReportGenerator, ReportData

generator = ReportGenerator(output_dir="./reports/generated")
report_path = generator.generate(
    ReportData(
        experiment_id="exp_001",
        dataset_name="imdb",
        traditional_results=trad_df,
        transformer_results=trans_df,
        statistical_tests=stat_df,
        ...
    ),
    fmt="html",  # or "pdf" or "markdown"
)
```

---

## 🌐 API Reference

The FastAPI backend provides a full REST API:

```bash
# Health check
GET  /health

# Dataset management
POST /api/v1/datasets/upload    # Upload CSV/Excel/JSON/TXT
GET  /api/v1/datasets           # List all datasets

# Training
POST /api/v1/train              # Start benchmark experiment
GET  /api/v1/experiments        # List experiments
GET  /api/v1/experiments/{id}   # Get experiment status + results

# Inference
POST /api/v1/predict            # Single prediction + explanation
POST /api/v1/predict/batch      # Batch prediction (up to 500)

# Reports
POST /api/v1/reports/generate   # Generate HTML/PDF/MD report

# AI Assistant
POST /api/v1/assistant          # Ask research questions

# Models
GET  /api/v1/models             # List all available models
```

> Full interactive docs at: `http://localhost:8000/docs`

---

## 📊 Evaluation Metrics

| Metric | Description | Use When |
|--------|-------------|----------|
| **Accuracy** | Overall correct predictions | Balanced classes |
| **Weighted F1** | Harmonic mean of P&R (weighted) | Imbalanced classes |
| **Macro F1** | Unweighted per-class F1 | Equal class importance |
| **MCC** | Matthews Correlation Coefficient | Binary/imbalanced |
| **ROC-AUC** | Area under ROC curve | Ranking quality |
| **PR-AUC** | Area under Precision-Recall curve | Imbalanced positives |
| **McNemar** | Pairwise significance test | Prediction-level |
| **Wilcoxon** | Non-parametric CV comparison | Non-normal distributions |
| **Cohen's d** | Effect size for t-test | Practical significance |
| **Training time** | Wall-clock seconds | Compute budget |
| **Inference latency** | ms per sample | Production SLA |
| **CO₂ emissions** | grams CO₂-equivalent | Sustainability |

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v --cov=backend --cov=models --cov-report=html

# Unit tests only (fast, no GPU required)
pytest tests/ -m "not slow" -v

# API integration tests
pytest tests/test_suite.py::TestFastAPIEndpoints -v

# Generate coverage report
open htmlcov/index.html
```

**Test coverage targets:**
- Unit tests: 85%+
- Integration tests: 70%+
- API tests: 90%+

---

## 📖 Documentation

| Document | Description |
|----------|-------------|
| [Installation Guide](docs/installation.md) | Step-by-step setup for all platforms |
| [User Guide](docs/user_guide.md) | How to run experiments and interpret results |
| [Developer Guide](docs/developer_guide.md) | Architecture, contributing, extending |
| [API Documentation](docs/api.md) | Full REST API reference |
| [Deployment Guide](docs/deployment.md) | Docker, cloud, production deployment |
| [Research Paper](research/paper.md) | Full academic paper (IEEE/ACL quality) |

---

## 🚀 Deployment Options

### Streamlit Cloud
```bash
# Push to GitHub, then connect at share.streamlit.io
# Set secrets: ANTHROPIC_API_KEY
```

### HuggingFace Spaces
```bash
# Create a Space and upload the frontend/
# Set space SDK to "streamlit"
```

### Render / Railway
```bash
# Connect GitHub repo
# Build command: pip install -r requirements.txt
# Start command: uvicorn backend.main:app --host 0.0.0.0 --port $PORT
```

### Self-hosted with Docker
```bash
docker compose -f docker-compose.yml up -d --build
```

---

## 🔮 Future Work

- [ ] **Few-shot evaluation** — GPT-4, Claude Sonnet, LLaMA-3 comparison
- [ ] **Multilingual benchmark** — mBERT, XLM-R across 10+ languages
- [ ] **Adversarial robustness** — TextFooler, BERT-Attack evaluation
- [ ] **Continual learning** — Catastrophic forgetting analysis
- [ ] **Quantization** — INT8/INT4 via ONNX Runtime
- [ ] **Active learning** — Reduce labeling cost by 60%
- [ ] **Federated learning** — Privacy-preserving fine-tuning
- [ ] **LLM prompting** — Zero-shot vs few-shot vs fine-tuning comparison

---

## 🤝 Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

```bash
# Setup development environment
git clone https://github.com/your-username/nlp-benchmark-suite.git
cd nlp-benchmark-suite
pip install -e ".[dev]"
pre-commit install

# Run pre-commit hooks
pre-commit run --all-files
```

**Types of contributions:**
- 🐛 Bug reports and fixes
- 📊 New model integrations
- 📈 New benchmark datasets
- 📖 Documentation improvements
- 🧪 Additional test coverage

---

## 📜 Citation

If you use this work in your research, please cite:

```bibtex
@software{nlp_benchmark_suite_2025,
  title     = {NLP Benchmark Suite: Performance Comparison of Traditional NLP vs 
               Transformer-Based Models for Text Classification},
  author    = {NLP Research Team},
  year      = {2025},
  url       = {https://github.com/nlp-benchmark-suite},
  license   = {MIT},
  version   = {2.0.0}
}
```

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built with ❤️ for the NLP research community**

[⭐ Star this repo](https://github.com) · [🐛 Report Bug](https://github.com) · [💡 Request Feature](https://github.com)

*If this project helped your research, consider giving it a ⭐ on GitHub!*

</div>
