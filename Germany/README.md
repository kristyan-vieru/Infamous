# LMML: Recover the Black Box

A black-box optimization, system identification, and curve fitting challenge harness. The goal is to interrogate an unknown oracle function across a 5-dimensional input space $[0, 1]^5$ under a strict query budget, recover its underlying mathematical structure (variables, interactions, discontinuities, and coefficients), and accurately predict held-out evaluation points.

---

## Repository Structure

* **`evaluation_script.py`**: The core grading engine. Evaluates participant submissions against a target function, checks budget constraints, computes detailed score breakdowns (variables, interactions, discontinuities, and predictive RMSE), and manages flags.
* **`harness.py`**: Manages the subprocess execution environment, enforces query budgeting and timeouts, and provides the `Oracle` interface wrapper for querying the black box.
* **`main_2.py`**: An advanced participant solution implementing joint polynomial fitting, RANSAC-style outlier filtering, bisection-based boundary probing, and max-margin hyperplane separation.
* **`practice_function.py`**: A public practice black box with known structure (linear terms, centered pairwise interaction, and a discontinuous gate step) for local testing and iteration.
* **`submission.example.json`**: A template illustrating the required format and schema for the dictionary returned by `solve()`.

---

## Scoring & Evaluation Rubric

Submissions are scored out of **100 points** across four key criteria (plus strict budget enforcement):

1. **Budget Compliance (Gate):** Exceeding 150 queries results in an immediate failure (`score: 0`).
2. **Variable Identification (20 pts):** Correctly classifying which variables are relevant vs. inert.
3. **Interaction Analysis (20 pts):** Identifying the correct interaction variables and estimating their polynomial coefficient.
4. **Discontinuity Detection (30 pts):** Detecting the switching gate variables, boundary orientation/offset, and jump magnitude.
5. **Predictive Accuracy (30 pts):** Achieving low RMSE on 300 held-out challenge points (split between general region accuracy and sharp boundary region handling).

---

## Getting Started & Usage

### Running a Practice Evaluation

You can test your solver implementation locally against the public practice function using `evaluation_script.py`:

```bash
python3 evaluation_script.py main_2.py --eval-type train --reveal
```

### Command-Line Arguments

* `--eval-type {train, test}`: Choose between the public practice function (`train`) or the hidden evaluation function (`test`).
* `--no-expr`: Skip evaluating string-based `model_expression` formulas.
* `--reveal`: Display detailed diagnostic breakdowns and ground truth information (automatically enabled for train runs).
* `--json`: Output results in JSON format instead of Markdown.