# Predicting Apartment Rental Prices in Riyadh, KSA
### CS/ML Final Project — The University of Texas at Austin

A machine learning pipeline that predicts annual apartment rental prices in Riyadh using
data scraped from the Saudi real estate platform [sa.aqar.fm](https://sa.aqar.fm). The
project includes a novel two-pass LLM pipeline that extracts latent amenity features from
unstructured Arabic listing descriptions, augmenting the structured dataset with information
not available in the platform's structured fields.

---

## Results Summary

| Model | Test R² | Test MAE | Test MAPE |
|---|---|---|---|
| Ridge Regression (baseline) | 0.636 | 12,458 SAR | 21.0% |
| Random Forest | **0.735** | **9,492 SAR** | **15.9%** |
| XGBoost | 0.729 | 9,996 SAR | 16.6% |

Top SHAP features (XGBoost): `beds` → `direction_id_4` → `furnished` → `area` → `private_parking` *(NLP-extracted)*

---

## Repository Structure

```
csml-final-project/
│
├── README.md
├── notebook_0_raw_eda.ipynb             # Raw data exploration and quality audit
├── notebook_1_preprocessing.ipynb       # Data cleaning and feature engineering
├── notebook_2a_nlp_crosscheck.ipynb     # NLP discovery + cross-check (Qwen3-4B)
├── notebook_2b_nlp_extraction.ipynb     # NLP feature extraction (Qwen3)
├── notebook_2c_nlp_verification.ipynb   # NLP verification (ALLaM-7B Arabic specialist)
├── notebook_3_assembly.ipynb            # Dataset assembly, encoding, train/val/test split
├── notebook_4_viz.ipynb                 # Visualisation and EDA (all paper figures)
└── notebook_5_modeling.ipynb            # Model training, evaluation, and SHAP analysis
```

---

## Notebook Pipeline

The notebooks are designed to be run sequentially. Each notebook reads from `data/` and
writes its outputs back to `data/` or `figures/`, so the pipeline is fully reproducible
from the raw JSON file.

```
NB0 (EDA) ──► NB1 (Preprocessing) ──► NB2a/2b/2c (NLP) ──► NB3 (Assembly)
                                                                    │
                                                          ┌─────────┴─────────┐
                                                          ▼                   ▼
                                                    NB4 (Viz)         NB5 (Modeling)
```

### Notebook Descriptions

| Notebook | Purpose | Key Outputs |
|---|---|---|
| `notebook_0_raw_eda.ipynb` | Exploratory analysis of raw scraped data. Examines distributions, null rates, price outliers, and district-level patterns. | EDA charts, quality audit |
| `notebook_1_preprocessing.ipynb` | Cleans raw JSON: removes duplicates, clips outliers, annualises rent periods, imputes missing values, engineers features (amenity score, beds_per_area, city zones, distance to centre). | `listings_clean.csv` |
| `notebook_2a_nlp_crosscheck.ipynb` | Discovers extractable features in Arabic text using Qwen3-4B-Instruct. Cross-checks structured fields against text descriptions to identify hidden features. | `nlp_crosscheck.csv` |
| `notebook_2b_nlp_extraction.ipynb` | Extracts 6 binary features from all 8,252 Arabic descriptions using an LLM: `private_parking`, `swim_pool`, `gym`, `maid_room`, `smart_home`, `srlvnc_cameras`. | `nlp_features.csv` |
| `notebook_2c_nlp_verification.ipynb` | Independently verifies NB2b extractions using ALLaM-7B-Instruct (Arabic-specialist model). Achieves >94% agreement across all features. | `nlp_verification.csv` |
| `notebook_3_assembly.ipynb` | Merges structured and NLP features. Applies OHE (tree models) and smoothed target encoding (linear models) for district. Performs stratified 80/10/10 split. | `train/val/test.csv`, `feature_columns.json` |
| `notebook_4_viz.ipynb` | Generates all paper figures: price distributions, physical feature analysis, amenity analysis, NLP feature analysis, geographic maps with basemap overlays, correlation analysis, policy context. | All `figures/fig*.png` |
| `notebook_5_modeling.ipynb` | Trains Ridge, Random Forest, and XGBoost. Hyperparameter search via RandomizedSearchCV. XGBoost uses two-stage approach: clean search then early stopping retrain. SHAP analysis for interpretability. | `model_results.json`, model figures |

---

## Setup and Installation

### Requirements

- Python 3.10+
- Jupyter Notebook or JupyterLab

### Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn xgboost shap
pip install contextily pyproj arabic-reshaper python-bidi
```

### NLP notebooks (NB2a, NB2b, NB2c)

The NLP notebooks require a running vLLM server. They were developed and tested on a
GPU-enabled machine. To run them:

```bash
pip install vllm

# Start the vLLM server with the extraction model (NB2b)
vllm serve Qwen/Qwen3-4B-Instruct --port 8000

# Or for the verification model (NB2c)
vllm serve humain-ai/ALLaM-7B-Instruct-preview --port 8000
```

The NLP notebooks can be skipped entirely if the NLP outputs are already available,
as NB3 through NB5 only require `nlp_features.csv` to be present in `data/processed/`.

### Compile the paper (LaTeX)

```bash
cd latex/
# Copy figures into the latex directory (or adjust the path in the .tex file)
cp -r ../figures ./

pdflatex riyadh_rental_paper.tex
bibtex riyadh_rental_paper
pdflatex riyadh_rental_paper.tex
pdflatex riyadh_rental_paper.tex
```

---

## Dataset

The dataset was scraped from [sa.aqar.fm](https://sa.aqar.fm), the largest residential
real estate platform in Saudi Arabia, in late 2025.

> **Note:** Raw and processed data files are not included in this repository. The dataset
> contains listing information scraped from a third-party platform and is not redistributed.
> The pipeline notebooks document all preprocessing and feature engineering steps required
> to reproduce the data from a fresh scrape.

| Attribute | Value |
|---|---|
| Raw listings | 13,634 |
| After cleaning | 8,252 |
| Districts covered | 108 |
| Price range | 10,000 – 330,000 SAR/year |
| Median price | 55,000 SAR/year (~4,583 SAR/month) |
| Features (tree models) | 154 |
| Features (linear models) | 49 |
| NLP-extracted features | 6 |

### Feature Categories

- **Physical:** area (m²), beds, bathrooms, living rooms, floor, building age
- **Amenities (structured):** furnished, AC, elevator, kitchen, car entrance, private roof, etc.
- **Amenities (NLP-extracted):** private parking, gym, swimming pool, maid's room, smart home, surveillance cameras
- **Geographic:** latitude, longitude, district ID, city zone, direction, distance to centre
- **Listing metadata:** image count, video presence, listing age, agency flag, user review score
- **Composite:** amenity score, beds-per-area ratio

---

## Key Design Decisions

**Log-price target.** The raw price distribution is strongly right-skewed (skewness ≈ 1.82).
Training on `log(1 + price)` normalises the distribution and prevents large luxury listings
from dominating the loss. Predictions are inverse-transformed back to SAR for evaluation.

**Two encoding strategies.** Tree models use one-hot encoding for all categoricals including
108 district dummies (154 total features). Linear models use smoothed target encoding for
district (smoothing factor k=10) to avoid dummy proliferation — 49 total features.

**Stratified split.** The 80/10/10 train/val/test split is stratified on price quartile to
ensure comparable price distributions across all three sets. Zero train/test overlap was
verified.

**Two-stage XGBoost.** Hyperparameter search (RandomizedSearchCV, 25 candidates, 3-fold
CV) runs on training data only — the validation set is never seen during search. The best
hyperparameters are then used to retrain with `early_stopping_rounds=30`, legitimately
using the validation set to find the optimal number of trees (265 in the final model).

**SHAP over gain importance.** Built-in XGBoost gain importance is biased toward
high-cardinality features (e.g., district dummies). SHAP values provide theoretically
grounded, consistent attributions and are used as the primary interpretability tool.

---

## Policy Context

In September 2025, a royal decree froze residential rent increases in Riyadh for five
years. This project was motivated in part by the need to understand the quantitative
drivers of rental price formation before and during this policy intervention. The geographic
analysis reveals a strong North-South price gradient (North Riyadh median ≈ 60,000 SAR
vs. South ≈ 36,000 SAR), and the model results provide a baseline for monitoring how the
market evolves during the freeze period.

---

## Academic Integrity Note

This project was completed as an individual assignment for the UT Austin CS/ML course.
The code, analysis, and paper are original work. AI tool usage is disclosed in Appendix A
of the paper in accordance with course policy.
