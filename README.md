
# AI Brand Health Tracker

An AI-powered customer experience and competitive intelligence
platform for the Quick Commerce industry.

## Project Overview

The AI Brand Health Tracker analyses customer reviews to understand
brand perception, detect customer pain points and compare competing
brands using Natural Language Processing and Machine Learning.

The project currently focuses on:

- Blinkit
- Zepto
- Swiggy Instamart

## Problem Statement

Quick Commerce platforms receive large volumes of customer feedback.
Manually analysing these reviews makes it difficult to identify
recurring problems, understand customer sentiment and compare
competitor performance.

This project aims to automate that process using AI and NLP.

## Objectives

1. Analyse customer sentiment from reviews.
2. Compare VADER and Transformer-based sentiment models.
3. Identify customer experience aspects.
4. Perform multilingual aspect-level sentiment analysis.
5. Identify recurring customer pain points.
6. Generate actionable business recommendations.
7. Present insights through interactive dashboards.

## Technology Stack

- Python
- Pandas and NumPy
- NLTK and VADER
- Hugging Face Transformers
- Sentence Transformers
- Scikit-learn
- Streamlit
- Plotly

## Project Architecture

Raw Customer Reviews
        |
        v
Data Cleaning and EDA
        |
        v
Sentiment Analysis
(VADER + Transformer)
        |
        v
Human-Assisted Validation
        |
        v
Aspect-Based Sentiment Analysis
        |
        v
Semantic Aspect Detection
        |
        v
Multilingual Sentiment Classification
        |
        v
Customer Pain Point Mining
        |
        v
Strategic Recommendations
        |
        v
Interactive Dashboard

## Key Features

### 1. Exploratory Data Analysis
Analyses review quality, text characteristics and rating distributions.

### 2. Sentiment Analysis
Uses VADER and Transformer-based models to classify customer reviews
as positive, neutral or negative.

### 3. Human-Assisted Annotation
Supports manual verification of AI-generated sentiment predictions.

### 4. Aspect-Based Sentiment Analysis
Studies customer sentiment across aspects such as:

- Delivery
- Pricing and Offers
- Product Quality
- Customer Support
- Refunds
- Order Accuracy
- App Experience
- Availability

### 5. Advanced NLP
Uses multilingual sentence embeddings for semantic aspect detection
and Transformer models for sentiment classification.

### 6. Customer Pain Point Mining
Identifies recurring customer complaints.

### 7. Strategic Recommendations
Maps identified customer problems to suggested business actions.

### 8. Interactive Dashboards
Provides visual comparisons of brand sentiment, customer experience
and pain points.

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AI-Brand-Health-Tracker
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Dashboard

```bash
streamlit run src/advanced_intelligence_dashboard.py
```

## Current Project Status

- Phase 1: Project Setup and Exploratory Data Analysis
- Phase 2: Data Preparation and Baseline Analysis
- Phase 3: Sentiment Analysis and Evaluation
- Phase 4: Aspect-Based Sentiment and Competitive Intelligence
- Phase 5: Advanced NLP and Strategic Recommendations

## Future Scope

- Automated review ingestion
- Incremental sentiment analysis
- Real-time brand monitoring
- Automated alerts for negative sentiment spikes
- More advanced aspect-conditioned sentiment models

## Disclaimer

This project is an academic prototype. Model-generated sentiment
and pain-point predictions may contain errors and require validation.

## Author

Soham Lunagariya
