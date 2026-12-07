# Hybrid Lexical–Neural Retrieval with Reciprocal Rank Fusion

A systematic comparison of **Reciprocal Rank Fusion (RRF)** and **Convex Combination (CC)** for hybrid lexical and dense retrieval using the BEIR benchmark datasets.

## 1. Project Overview

This project investigates whether combining BM25 lexical retrieval with dense neural retrieval improves search effectiveness.

It compares:
- BM25 (lexical retrieval)
- Dense retrieval (sentence-transformer embeddings)
- Reciprocal Rank Fusion (RRF)
- Convex Combination (CC) with Min-Max and Z-score normalization

The experiments evaluate different fusion parameters across four BEIR datasets and three embedding models.

## 2. Repository Structure

```text
hybrid-rrf-cc-beir/
│
├── hybrid_rrf_cc_beir.ipynb
├── results_summary.csv
├── figures/
│   ├── fig_overview.png
│   ├── fig_pipeline.png
│   ├── fig_rrf_curves.png
│   ├── fig_cc_curves.png
│   └── ...
│
└── notebook figures/
    └── Parameter sensitivity plots
```

The Jupyter notebook contains the implementation, experiments, evaluation, and visualisations.

## 3. Datasets

Experiments use four datasets from the BEIR benchmark:

- SciFact
- NFCorpus
- FiQA
- ArguAna

Dataset source: [BEIR on Hugging Face](https://huggingface.co/datasets/BeIR)

Corpora and queries are downloaded in Parquet format, while relevance judgements (qrels) are downloaded as TSV files.

The notebook automatically downloads the required datasets during execution.

## 4. Models and Configuration

Three pre-trained sentence-transformer models are evaluated:

| Model | Hugging Face checkpoint |
|---|---|
| MiniLM | sentence-transformers/all-MiniLM-L6-v2 |
| Multi-QA MiniLM | sentence-transformers/multi-qa-MiniLM-L6-cos-v1 |
| BGE | BAAI/bge-base-en-v1.5 |

Main experimental settings:

- Random seed: 42
- Retrieval depth: Top 1000
- CC alpha: 0.0–1.0 (step 0.1)
- CC normalisation: Min-Max and Z-score
- RRF k: 1, 5, 10, 20, 40, 60, 80, 100
- Embedding batch size: 64

No model fine-tuning is performed.

## 5. Dependencies and Environment

Python and Jupyter Notebook are required.

Install the project dependencies:

```bash
pip install numpy pandas torch bm25s PyStemmer faiss-cpu ir-measures pytrec-eval-terrier sentence-transformers matplotlib pyarrow
```

The notebook automatically selects CUDA when available; otherwise, it uses CPU.

## 6. Execution Instructions

1. Clone the repository:

```bash
git clone [link](https://github.com/prasadmlv/Hybrid-Lexical-Neural-Retrieval)
cd hybrid-rrf-cc-beir
```

2. Install the dependencies listed above.

3. Open Jupyter Notebook:

```bash
jupyter notebook hybrid_rrf_cc_beir.ipynb
```

4. Run all notebook cells in order.

The notebook automatically downloads datasets and embedding models, builds the BM25 and FAISS retrieval indexes, executes fusion experiments, and evaluates the results.

Corpus embeddings and retrieval runs are cached to reduce repeated computation.

## 7. Evaluation

The project uses the following evaluation metrics:

- nDCG@10
- Recall@100
- Recall@1000
- MRR@10

It also measures indexing time and average per-query retrieval latency.

The experiments compare baseline retrieval performance against RRF and CC configurations and analyse parameter sensitivity through visualisations.

### Included Results

- `results_summary.csv` – summary of baseline and selected fusion results.
- `figures/` – project overview, pipeline, and result visualisations.
- `notebook figures/` – parameter sensitivity plots for different datasets and models.

Running the complete notebook generates `results_all.csv`, containing the full experimental results.

## 8. Reproducibility

The notebook is the main entry point for reproducing the experiments. Dataset downloads, model loading, retrieval, fusion, and evaluation are implemented in the notebook.

A GPU is optional. Experiments can run on CPU, although execution time may vary depending on available hardware.
