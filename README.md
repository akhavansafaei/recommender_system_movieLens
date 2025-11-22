# MovieLens Recommender System

A comprehensive movie recommendation system built on the MovieLens 1M dataset, implementing and comparing multiple state-of-the-art recommendation approaches including Neural Collaborative Filtering, Sequential Recommendation, and Information Retrieval methods.

## Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Implemented Models](#implemented-models)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Key Findings](#key-findings)

## Overview

This project implements and evaluates multiple recommendation strategies for movie recommendations:
- **Collaborative Filtering**: Neural Collaborative Filtering (NCF/NeuMF)
- **Sequential Models**: SASRec and SSEPT with self-attention mechanisms
- **Information Retrieval**: Hybrid approaches combining BM25, FAISS, and neural reranking
- **Cold-Start Solutions**: Content-based recommendations using movie metadata

The system uses the MovieLens 1M dataset enriched with OMDB metadata, including movie summaries, critic scores, and ratings from multiple sources.

## Dataset

### MovieLens 1M
- **Source**: [Kaggle - MovieLens 1M Dataset](https://www.kaggle.com/datasets/odedgolden/movielens-1m-dataset)
- **Size**: 1,000,209 ratings from 6,040 users on 3,952 movies
- **Rating Scale**: 1-5 stars
- **Timestamp**: All ratings include timestamps

### Data Components
1. **Ratings**: User-item interactions with timestamps
2. **Movies**: Title, genres, release year
3. **Users**: Demographics (gender, age, occupation, zip code)
4. **Enrichments**: OMDB data with summaries, IMDb ratings, Metacritic scores, Rotten Tomatoes ratings

### Data Preprocessing
- Filter movies with fewer than 5 ratings
- Filter users with fewer than 5 ratings
- Multiple splitting strategies:
  - **Leave-One-Out**: Last rating = test, second-to-last = validation
  - **80-20 Split**: Random stratified split per user
  - **Sequential Split**: Temporal-aware splitting

## Implemented Models

### 1. Neural Collaborative Filtering (NCF)
**Notebook**: `rec_sys_ph1.ipynb`

Neural Matrix Factorization combining GMF and MLP pathways.

**Architecture**:
```
- Embedding factors: 4
- MLP layers: [64, 32, 16]
- Learning rate: 1e-3
- Epochs: 100
- Batch size: 64
```

**Results**:
- 80-20 Split: `NDCG@10 = 0.4135`, `HR@10 = 0.9616`
- Leave-One-Out: `NDCG = 0.5376`, `HR = 0.6366`

### 2. Sequential Recommendation (SASRec/SSEPT)
**Notebook**: `rec_sys_ph1_sas.ipynb`

Self-Attentive Sequential Recommendation using Transformer architecture.

**Architecture**:
```
- Max sequence length: 200
- Transformer blocks: 2
- Hidden units: 100
- Attention heads: 2
- Dropout: 0.1
- L2 regularization: 0.0
```

**Features**:
- Captures temporal dynamics in user preferences
- Positional encoding for sequence order
- Multi-head self-attention mechanism

### 3. Hybrid Information Retrieval (IR) Model
**Notebook**: `1st_ir_model.ipynb`

Multi-stage retrieval and ranking pipeline.

**Pipeline**:
1. **BM25**: Sparse keyword-based retrieval
2. **FAISS**: Dense vector retrieval using sentence embeddings
3. **CrossEncoder**: Neural reranking of top candidates

**Components**:
- SentenceTransformer for semantic embeddings
- User profile generation from rating history
- Dynamic preference modeling

### 4. Advanced Embedding-Based Recommender
**Notebook**: `2nd_ir_model.ipynb`

Pure embedding-based approach using advanced language models.

**Embedding Models**:
- all-mpnet-base-v2
- Stella models with task-specific prompts
- BGE (Baize General Embeddings)

**Features**:
- Movie embeddings from plot summaries
- User embeddings from preference descriptions
- Scalable to new movies without retraining

### 5. Cold-Start Recommender
**Notebook**: `coldbox_rs.ipynb`

Content-based recommendations for new users or scenarios.

**Strategies**:
1. **Critic Scores**: Top-rated by Metacritic, IMDb, Rotten Tomatoes
2. **User Ratings**: Highest-rated movies by community
3. **Trending**: Most frequently rated in last 90 days

**Results**: `HR@30 = 0.0338` (3.38%)

### 6. Data Enrichment Pipeline
**Notebook**: `crawler.ipynb`

Web scraping and API integration for movie metadata.

**Sources**:
- OMDB API for movie metadata
- IMDb ratings and reviews
- Metacritic and Rotten Tomatoes scores
- LLM-generated movie summaries

## Evaluation Metrics

### NDCG@K (Normalized Discounted Cumulative Gain)
Measures ranking quality with position-aware relevance:
```
NDCG@K = DCG@K / IDCG@K
DCG = Σ (relevance_i / log₂(i + 1))
```

### HR@K (Hit Rate)
Percentage of users with at least one relevant item in top-K:
```
HR@K = (# users with hits) / (total users)
```

### Additional Metrics
- **Precision@K**: Proportion of relevant items in top-K
- **Recall@K**: Proportion of relevant items retrieved
- **MAP**: Mean Average Precision across all users

## Results

| Model | Evaluation | NDCG@10 | HR@10 | Training Time |
|-------|-----------|---------|-------|---------------|
| NCF (80-20) | Random Split | 0.4135 | 0.9616 | ~5.5 hours |
| NCF (LOO) | Leave-One-Out | 0.5376 | 0.6366 | ~5.5 hours |
| SASRec | Sequential | - | - | ~5 hours |
| IR Hybrid | Leave-One-Out | - | - | ~1 hour |
| Cold-Start | Date-based | - | 0.0338@30 | Minutes |

## Project Structure

```
recommender_system_movieLens/
│
├── rec_sys_ph1.ipynb              # NCF implementation and evaluation
├── rec_sys_ph1_sas.ipynb          # SASRec/SSEPT sequential models
├── 1st_ir_model.ipynb             # BM25 + FAISS + Reranker
├── 2nd_ir_model.ipynb             # Advanced embedding models
├── analysis_results.ipynb          # Performance comparison and analysis
├── coldbox_rs.ipynb               # Cold-start recommendations
├── crawler.ipynb                  # Data enrichment pipeline
├── embedign_movies_users.ipynb    # Embedding generation
│
└── README.md                      # This file
```

### Workflow

```
crawler.ipynb
    ↓ (Enrich with OMDB data & summaries)
embedign_movies_users.ipynb
    ↓ (Generate embeddings)
    ├→ 1st_ir_model.ipynb (Hybrid retrieval)
    └→ 2nd_ir_model.ipynb (Pure embeddings)

rec_sys_ph1.ipynb (NCF)
rec_sys_ph1_sas.ipynb (Sequential)
coldbox_rs.ipynb (Cold-start)
    ↓
analysis_results.ipynb (Compare all approaches)
```

## Installation

### Requirements
```bash
pip install pandas numpy scipy
pip install tensorflow torch
pip install scikit-learn
pip install recommenders
pip install sentence-transformers
pip install faiss-cpu  # or faiss-gpu for GPU support
pip install transformers
pip install rank-bm25
pip install kaggle
```

### Dataset Setup
1. Set up Kaggle API credentials:
```bash
mkdir ~/.kaggle
mv kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

2. Download dataset (automated in notebooks):
```python
!kaggle datasets download -d odedgolden/movielens-1m-dataset
```

## Usage

### 1. Data Preparation
Start with data enrichment and preprocessing:
```bash
# Run crawler to enrich movie metadata
jupyter notebook crawler.ipynb

# Generate embeddings
jupyter notebook embedign_movies_users.ipynb
```

### 2. Train Models

**NCF Model**:
```bash
jupyter notebook rec_sys_ph1.ipynb
```

**Sequential Models**:
```bash
jupyter notebook rec_sys_ph1_sas.ipynb
```

**IR Models**:
```bash
jupyter notebook 1st_ir_model.ipynb
jupyter notebook 2nd_ir_model.ipynb
```

### 3. Evaluate and Compare
```bash
jupyter notebook analysis_results.ipynb
```

### Example: Making Predictions
```python
# Load trained NCF model
from recommenders.models.ncf.ncf_singlenode import NCF

model = NCF.load(dir_name="NeuMF")

# Predict rating for user-item pair
user_id = 1
item_id = 260
prediction = model.predict(user_id, item_id)

# Get top-K recommendations for a user
top_k = model.recommend_k_items(user_id, k=10)
```

## Key Findings

### 1. Model Performance
- **NCF excels** on random splits (HR@10 = 96%) but shows more realistic performance on leave-one-out evaluation
- **Sequential models** better capture temporal user preferences and evolving tastes
- **IR approaches** offer flexibility for new items without model retraining

### 2. Evaluation Strategy Matters
- Random split evaluation shows inflated metrics
- Leave-one-out provides more realistic assessment
- Sequential splitting preserves temporal dynamics

### 3. Data Quality Impact
- Movie summaries and metadata significantly enhance recommendation quality
- Multi-source critic scores provide robust content signals
- User demographics improve cold-start performance

### 4. Cold-Start Challenge
- Content-based approaches show limited effectiveness (HR@30 = 3.38%)
- Temporal filtering reduces candidate pool significantly
- Hybrid methods combining multiple signals show promise

### 5. Scalability
- FAISS enables efficient dense retrieval for large item catalogs
- BM25 provides fast sparse retrieval baseline
- Embedding-based methods scale better to new items

## Future Work

- [ ] Implement graph-based recommendations (GCN, LightGCN)
- [ ] Add multi-modal features (movie posters, trailers)
- [ ] Explore context-aware recommendations (time, location)
- [ ] Implement online learning for dynamic user preferences
- [ ] A/B testing framework for production deployment
- [ ] Add explanation generation for recommendations

## References

1. He, X., et al. (2017). Neural Collaborative Filtering. WWW.
2. Kang, W., & McAuley, J. (2018). Self-Attentive Sequential Recommendation. ICDM.
3. Harper, F. M., & Konstan, J. A. (2015). The MovieLens Datasets. ACM TIST.
4. Reimers, N., & Gurevych, I. (2019). Sentence-BERT. EMNLP.

## License

This project is for educational and research purposes. The MovieLens dataset is provided by GroupLens Research and should be cited appropriately.

## Contact

For questions or collaborations, please open an issue in this repository.
