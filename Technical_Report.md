# CogTutor: Cognitive Intelligent Tutoring System ? Technical Report

**Course:** AI311 (Computational Cognitive Sciences)  
**Team:** MindWeaver  
**Members:** Abdelrahman Sameh (24030187), Mennatallah Mohamed (24030258), Sarah Mohamed Ayman (24030300)

---

## 1. Executive Summary
CogTutor is an intelligent tutoring and cognitive diagnostics platform built from scratch using NumPy, Pandas, and Streamlit. The system combines sequential mastery tracking via Bayesian Knowledge Tracing (BKT), supervised prediction models (Logistic Regression, Multi-Layer Perceptron Neural Network, and K-Nearest Neighbors with k=21), prerequisite knowledge graph traversal using Breadth-First Search (BFS) and A* search, temporal concept attention, and Kullback-Leibler (KL) divergence for cognitive dissonance detection (guessing and slipping).

---

## 2. Dataset & Preprocessing
The system uses the **ASSISTments 2009-2010** educational interaction dataset (`features_assistments.csv`), split at the student level (`user_id`) to prevent data leakage between training and evaluation sets.

| Dataset Metric | Count |
| --- | --- |
| Total Interactions | 454,305 |
| Students | 4,150 |
| Skills / Concepts | 113 |
| Training Samples | 371,961 |
| Testing Samples | 82,344 |

The student state representation consists of 7 numerical features with zero missing values after preprocessing, standardized using training set mean and standard deviation.

---

## 3. Knowledge Graph & Search Algorithms
`knowledge_base.json` stores the prerequisite skill graph (`forward_graph` and `backward_graph`), skill names, and skill statistics synchronized across all **113** skills present in `features_assistments.csv`.

* **Prerequisite & Weak Skill Identification:** Traverses prerequisite links to detect missing or low-mastery foundational skills before advancing to a target concept.
* **BFS Pathfinding:** Finds the shortest hop sequence between a starting skill and a target skill.
* **A* Pathfinding:** Evaluates candidate transitions using mastery-aware step costs and heuristic estimates toward the target skill to prioritize conceptual readiness.

---

## 4. Models & From-Scratch Training
All predictive models are implemented with NumPy and support explicit training pipelines as well as loading serialized parameters from `models_artifacts.npz`:

* **Bayesian Knowledge Tracing (BKT):** Tracks per-skill mastery probability sequentially across each student's ordered interaction history using prior mastery, learning transition, guess, and slip parameters.
* **Logistic Regression:** Trained with binary cross-entropy loss and gradient descent for linear probability estimation.
* **Neural Network (MLP):** Multi-layer perceptron trained with backpropagation and binary cross-entropy loss to capture non-linear feature interactions.
* **K-Nearest Neighbors (KNN, k=21):** Standardizes k=21 across Euclidean, Manhattan, and Cosine distance metrics for peer trajectory lookup and correctness prediction.

---

## 5. Attention & Cognitive Dissonance (KL Divergence)
* **Concept Attention:** Computes temporal attention weights across recent student interaction steps to highlight the most relevant historical steps for the current state.
* **KL Divergence Dissonance Detection:** Measures divergence between expected performance and observed outcomes to flag anomalies such as lucky guesses or unexpected slips and generate human-readable pedagogical explanations.

---

## 6. Evaluation & Testing Results
Evaluation metrics on the held-out test set (82,344 interactions):

| Model | Accuracy | F1 | ROC-AUC |
| --- | --- | --- | --- |
| BKT | 78.67% | 86.53% | 74.18% |
| Logistic Regression | 79.80% | 86.45% | 83.70% |
| KNN Euclidean (k=21) | 79.82% | 86.58% | 82.87% |
| KNN Manhattan (k=21) | 80.06% | 86.78% | 83.31% |
| KNN Cosine (k=21) | 78.47% | 85.31% | 82.35% |
| Neural Network | 80.30% | 87.02% | 84.83% |

* **ROC-AUC Tied Ranks:** Implemented using average ranks for tied prediction scores so equal probabilities are handled accurately.
* **Sequential BKT Evaluation:** Evaluates each student's interactions in chronological order while updating skill mastery step by step.
* **Unit Test Suite:** Verified across 10 unit test cases (`test_suite.py` and `test_results.json`), passing 10/10 checks.

---

## 7. Interactive Application & Deliverables
The Streamlit dashboard (`app.py`) provides five tabs:
1. **BKT Mastery & KL Traces**
2. **Knowledge Graph & A* Search**
3. **KNN Peer Trajectories**
4. **Model Benchmark & Tests**
5. **Full-System Live Simulator**

Deliverables include `app.py`, `models.py`, `graph_logic.py`, `attention.py`, `evaluation.py`, `test_suite.py`, `test_results.json`, `features_assistments.csv`, `knowledge_base.json`, `evaluation_report.json`, `Architecture_Diagram.png`, `Technical_Report.md`, and `README.md`.

---

## 8. Team Contributions (MindWeaver)
* **Abdelrahman Sameh (24030187):** System architecture, Streamlit dashboard integration, knowledge graph search logic, and evaluation/testing pipeline.
* **Mennatallah Mohamed (24030258):** From-scratch model implementations, training pipelines, and benchmark analysis.
* **Sarah Mohamed Ayman (24030300):** Attention mechanism, KL divergence cognitive dissonance logic, pedagogical explanations, and documentation.
---

## 9. Mathematical Derivations & Training Pipeline
* **Training & Standardization Pipeline:** All models are trained from scratch in NumPy on the student-level split (`user_id`), standardizing the 7 numerical state features using training-set mean $\mu$ and standard deviation $\sigma$ so test features never leak into training.
* **BKT Posterior & Transition:** After observing correctness $y_t \in \{0, 1\}$, posterior mastery is updated via Bayes' rule before applying learning transition probability $p_T$:
  $$P(L_t \mid y_t = 1) = \frac{P(L_{t-1})(1 - p_S)}{P(L_{t-1})(1 - p_S) + (1 - P(L_{t-1}))p_G}, \quad P(L_t \mid y_t = 0) = \frac{P(L_{t-1})p_S}{P(L_{t-1})p_S + (1 - P(L_{t-1}))(1 - p_G)}$$
  $$P(L_{t+1}) = P(L_t \mid y_t) + (1 - P(L_t \mid y_t))p_T$$
* **Logistic Regression & MLP Loss:** Both models optimize binary cross-entropy loss $\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N}\left[y_i\log(\hat{y}_i) + (1 - y_i)\log(1 - \hat{y}_i)\right]$ using gradient descent and backpropagation in NumPy.
* **KL Divergence Dissonance:** Compares expected correctness probability against observed outcomes to flag anomalous behaviors such as lucky guesses or unexpected slips.

---

## 10. BKT Parameter Analysis
* **Initial Mastery ($p_{L0}$):** Sets the starting baseline before any observations on a skill; higher $p_{L0}$ raises early mastery trajectories.
* **Learning Transition ($p_T$):** Controls how fast a student acquires a skill across consecutive practice steps; larger $p_T$ accelerates mastery growth.
* **Guess ($p_G$) & Slip ($p_S$):** High $p_G$ reduces mastery gain on lucky correct answers, while high $p_S$ cushions mastery drops on occasional mistakes by an otherwise proficient student.

---

## 11. Test Cases Documentation (`test_suite.py` & `test_results.json`)
The verification suite covers 10 test cases across models, graph search, attention, dissonance detection, and evaluation metrics, passing **10 / 10**:

| # | Test Case | Expected Behavior | Status |
| --- | --- | --- | --- |
| 1 | BKT Posterior & Mastery Bounds | Mastery stays within $[0, 1]$ and updates sequentially | Pass |
| 2 | Logistic Regression Gradient & Loss | Loss decreases smoothly and probabilities stay bounded | Pass |
| 3 | MLP Backpropagation & He Init | Forward/backward shapes match and weights update cleanly | Pass |
| 4 | Vectorized KNN Distance Metrics | Euclidean, Manhattan, and Cosine distances compute accurately | Pass |
| 5 | Knowledge Graph Integrity | Forward/backward structures cover all 113 skills | Pass |
| 6 | BFS Shortest Hop Pathfinding | Returns shortest prerequisite hop path between skills | Pass |
| 7 | A* Cognitive Cost Pathfinding | Combines step cost and heuristic toward target skill | Pass |
| 8 | Concept Attention Mechanism | Attention weights sum to 1.0 and remain finite | Pass |
| 9 | KL Divergence Dissonance Detection | Flags guess/slip divergence around the 0.45 threshold | Pass |
| 10 | Evaluation Tied-Ranks ROC-AUC | Computes average ranks for tied scores accurately | Pass |
