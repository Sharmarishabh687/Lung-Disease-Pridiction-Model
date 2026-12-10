# Early Lung Disease Prediction Model

A machine learning framework utilizing ensemble learning (Hard Voting Classifier combining Logistic Regression, K-Nearest Neighbors, and Random Forest) to detect early-stage lung disease risk from clinical and lifestyle indicators.

- **Research Paper:** Published in the Elsevier SSRN series ([Abstract ID: 6903658](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6903658))

## Project Structure
- `lung_disease_prediction.ipynb` — Data preprocessing, EDA, ADASYN oversampling, model benchmarking, cross-validation, and ensemble training.
- `input.py` — Interactive command-line interface for running real-time risk predictions.
- `lung_cancer_model.pkl` — Serialized Voting Classifier model.
- `surveylungcancer.csv` — Clinical symptom dataset used for training and evaluation.

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt