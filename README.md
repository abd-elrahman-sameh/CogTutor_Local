# CogTutor — Cognitive Intelligent Tutoring System

**Course:** AI311 (Computational Cognitive Sciences)  
**Team:** MindWeaver  
**Members:** Abdelrahman Sameh (24030187), Mennatallah Mohamed (24030258), Sarah Mohamed Ayman (24030300)

---

## Project Overview
CogTutor is an interactive cognitive tutoring and learning analytics platform built from scratch using NumPy, Pandas, and Streamlit. It tracks student skill mastery over time, predicts answer correctness across multiple models, traverses prerequisite knowledge graphs, highlights relevant historical steps via attention weights, and detects cognitive dissonance (guessing and slipping) using KL divergence.

---

## Features
* **Sequential Mastery & Dissonance Traces:** Tracks BKT mastery and KL divergence across student interaction trajectories.
* **Prerequisite Knowledge Graph & Pathfinding:** Explores 113 concepts using Breadth-First Search (BFS) and A* search to identify prerequisite gaps and learning paths.
* **Peer Trajectory Retrieval:** Finds similar historical student states using K-Nearest Neighbors (KNN, k=21) across Euclidean, Manhattan, and Cosine metrics.
* **Model Benchmarking & Unit Testing:** Compares BKT, Logistic Regression, KNN, and Neural Network models alongside unit test results.
* **Live Dynamic Simulator:** Allows real-time experimentation with student state features, attention weights, and pedagogical explanations.

---

## Project Structure
* `app.py` — Multi-tab Streamlit web application and live simulator.
* `models.py` — From-scratch BKT, Logistic Regression, MLP Neural Network, and KNN implementations.
* `graph_logic.py` — Knowledge graph engine, BFS, and A* search algorithms.
* `attention.py` — Temporal concept attention mechanism.
* `evaluation.py` — Classification metrics, tied-ranks ROC-AUC, and sequential BKT evaluation.
* `test_suite.py` & `test_results.json` — Automated unit tests and test execution results.
* `features_assistments.csv` & `knowledge_base.json` — ASSISTments 2009-2010 dataset features and 113-skill knowledge base.
* `models_artifacts.npz` & `evaluation_report.json` — Serialized model parameters and test set evaluation metrics.
* `Technical_Report.md` & `Architecture_Diagram.png` — Technical report and system architecture diagram.
* `presentation.html` & `CogTutor_MindWeaver.pptx` — Web presentation and PowerPoint presentation deck.

---

## Installation
1. Ensure Python 3.10+ is installed along with `numpy`, `pandas`, `streamlit`, and `matplotlib`.
2. Navigate to the project directory (`CogTutor_Local`) in PowerShell or your terminal.

---

## How to Run

### 1. Run Unit Tests (`test_suite.py`)
```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" test_suite.py