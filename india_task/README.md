# LMML Master Repository: Black Box Recovery & Image Similarity Matching

A comprehensive multi-component machine learning and system identification toolkit featuring two primary subsystems:
1. **Recover the Black Box**: A budget-constrained black-box optimization, polynomial curve-fitting, and system identification framework.
2. **Visual Duplicate / Image Similarity Matcher**: A SIFT-based computer vision pipeline for identifying duplicate and near-duplicate images from archives with transitive group closure and RANSAC geometric verification.

---

## Repository Structure

### 1. Black Box Recovery & Evaluation Suite
* **`evaluation_script.py`**: The core grading engine. Interrogates participant solutions against target functions, monitors query budgets, computes score breakdowns (variables, interactions, discontinuities, and predictive RMSE), and manages release flags.
* **`harness.py`**: Manages the isolated subprocess execution environment, enforces query budgeting and timeouts, and provides the `Oracle` interface wrapper.
* **`main_2.py`**: An advanced participant solution implementing joint polynomial fitting, RANSAC-style outlier filtering, bisection-based boundary probing, and max-margin hyperplane separation.
* **`practice_function.py`**: A public practice black box with known structure (linear terms, centered pairwise interaction, and a discontinuous gate step) for local testing and debugging.
* **`submission.example.json`**: Template illustrating the required format and schema for dictionaries returned by `solve()`.
* **`challenge/`**: Contains evaluation point sets (`challenge_set.json`, `challenge_set_2.json`) for black-box testing.

### 2. Computer Vision Image Matching Pipeline
* **`main_3.py`**: A high-performance SIFT feature extraction, visual vocabulary k-means clustering, TF-IDF candidate ranking, and RANSAC affine verification script designed to process image zip archives.
* **`eval.py`**: A precision-recall evaluation script that compares generated output predictions against ground truth CSV files.

---

## Scoring & Evaluation (Black Box Recovery)

Submissions are scored out of **100 points** across strict validation criteria:
1. **Budget Compliance (Gate):** Exceeding 150 queries results in an immediate failure (`score: 0`).
2. **Variable Identification (20 pts):** Correctly classifying relevant vs. inert variables.
3. **Interaction Analysis (20 pts):** Identifying interaction variables and estimating their polynomial coefficients.
4. **Discontinuity Detection (30 pts):** Detecting switching gate variables, boundary orientation/offset, and jump magnitude.
5. **Predictive Accuracy (30 pts):** Achieving low RMSE across 300 held-out challenge points.

---

## Getting Started & Usage

### Running the Black Box Practice Evaluator
Test solver implementations locally against the public practice function:
```bash
python3 evaluation_script.py main_2.py --eval-type train --reveal
```

### Running the Image Similarity Matcher & Evaluator
Execute the vision pipeline and compute evaluation metrics:
```bash
python3 main_3.py
python3 eval.py
```