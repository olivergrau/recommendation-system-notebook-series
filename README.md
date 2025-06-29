# 🎯 AI Template Kit: Recommendation Systems – From Fundamentals to Deployment

Welcome to the **AI Template Kit for Recommendation Systems**, a complete, production-style implementation of a modular recommender pipeline using deep learning, collaborative filtering, and real-world deployment practices.

This kit is designed for practitioners, learners, and product teams who want to understand and build real recommendation systems—not toy demos.  
It provides a ready-to-run architecture based on the **MovieLens 32M** dataset, with services for **retrieval**, **reranking**, and **recommendation orchestration**.

---

## 🧰 What’s Inside

This project delivers a complete end-to-end system:

- ✅ Real models: Matrix Factorization, Two-Tower, SASRec (Transformer)
- ✅ Modular services for Retrieval, Reranking, and Recommending (FastAPI-based)
- ✅ Scalable serving architecture via Docker Compose
- ✅ MLOps foundations: inference pipeline, model artifacts, service orchestration
- ✅ Structured learning through curated notebooks and reusable code modules

> Although built around movie recommendations, the architecture can be adapted to other domains such as e-commerce, news, or music platforms.

---

## 🗃 Dataset

We use the full **MovieLens 32M** dataset for most parts of the system:

- 👥 200,000+ users
- 🎞 87,000+ movies
- ⭐ 32 million explicit ratings
- 🏷 Metadata including genres, tags, and timestamps

Only specific model stages (e.g., SASRec pretraining) may temporarily use a reduced subset to optimize compute usage.

---

## 🧭 Project Structure

| Folder           | Description                                                  |
| ---------------- | ------------------------------------------------------------ |
| `notebooks/`     | Interactive tracks: modeling, feature engineering, deployment|
| `inference/`     | All FastAPI services for retrieval, reranking, and recommend |
| `codebase/`      | Core logic for training and preprocessing                    |
| `artifacts/`     | Saved models, embeddings, and index files                    |
| `data/`          | Dataset sources and intermediate outputs                     |
| `docker/`        | Dockerfiles for containerized services                       |
| `.github/`       | GitHub Actions for CI (optional)                             |

---

## 🚀 Quickstart

To get started:

1. Install dependencies and set up your Python environment
2. Start with the notebooks to understand the modeling stages
3. Use Docker Compose to run the full inference stack locally
4. Test the `/recommend` endpoint of the Recommending service

---

## 📘 Full Onboarding: Setup & Usage Guide

To understand the full setup process, dataset handling, project philosophy, and how to use the notebooks, **please start with the onboarding notebook:**

👉 [`notebooks/Kit Introduction and Setup Guide.ipynb`](notebooks/Kit%20Introduction%20and%20Setup%20Guide.ipynb)

This guide walks you through:

- Environment setup (incl. GPU support)
- VS Code configuration
- Folder responsibilities
- Notebook learning tracks
- Debugging tips and best practices

---

## 🤝 Licensing and Usage

This kit is intended for educational and professional development purposes. Please see `LICENSE.md` for usage details.

---

## ✨ Credits

Created and maintained by **Oliver Grau**  
Version: **1.0** | Release Date: **08.07.2025**

---

Let’s build recommender systems that actually work — and scale. 🚀
