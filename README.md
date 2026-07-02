# ai-intern-week06-mlops
Sixth week of the AI Engineering internship learning plan

# AI Intern - Week 06: MLOps, Experiment Tracking & Production Pipelines

[![CI Quality and Testing Pipeline](https://github.com/ShahJahan-del/ai-intern-week06-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/ShahJahan-del/ai-intern-week06-mlops/actions)

This repository contains the deliverables for Week 6 of the AI Internship, focusing on core MLOps practices: experiment tracking, model registries, publishing to public hubs, and setting up continuous integration (CI/CD).

## Public Model Delivery
The fine-tuned IMDb Sentiment Analysis model (from Week 3) has been successfully deployed to the Hugging Face Hub.

* **Hugging Face Model Card URL:** [https://huggingface.co/ShahJahan-del/imdb-sentiment-analysis/](https://huggingface.co/ShahJahan-del/imdb-sentiment-analysis/)

---

## System Architecture & Deliverables

This week's assignment combines two distinct models to demonstrate different stages of the ML lifecycle:

### 1. Instrumented Classifier (`train.py`)
* **What it does:** This script trains a Red Wine Quality classifier using Scikit-Learn. It has been fully **instrumented** with MLflow tracking.
* **Experiment Tracking:** Running the script automatically logs hyperparameter combinations, performance metrics (Accuracy, F1-Score, AUC), and generates ROC curves across 5 different runs into a local SQLite database (`mlflow.db`).
* **Model Registry:** The top-performing run has been promoted and registered inside the MLflow Model Registry under the logical production name `wine_classifier_prod` (Version 1).

### 2. IMDb Sentiment Analysis (Hugging Face)
* **What it does:** Serves as our public-facing model delivery. The weights, tokenizer configurations, and a comprehensive Model Card detailing its performance (74.50% validation accuracy) are hosted directly on the Hugging Face Hub.

---

## Repository Structure

```text
ai-intern-week06-mlops/
├── .github/
│   └── workflows/
│       └── ci.yml           # GitHub Actions continuous integration pipeline
├── mlruns/                  # MLflow tracking backend directory
├── test_train.py            # Pytest unit tests for dataset splitting and binarization
├── train.py                 # The instrumented ML classifier script with MLflow tracking
├── mlflow.db                # SQLite database storing tracking metrics and parameters
├── requirements.txt         # Project dependencies for reproducible environments
└── README.md                # This comprehensive documentation file