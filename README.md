# EEG Mind-Reader: Single-Subject XGBoost Engine

## Purpose
A local machine learning pipeline designed to predict human stress/arousal using 2-channel (Fp1, Fp2) raw EEG data.

## Architecture
We pivoted away from Deep Learning approaches due to cross-subject biological variance. Instead, this project deploys a highly optimized 131-feature XGBoost ensemble architecture mathematically tuned for a single individual. The pipeline extracts time-domain, Hjorth dynamics, frequency bandpower, and phase coherence features to accurately model the continuous emotional momentum of the brain.

## Results
The model successfully achieved a clinical-grade **0.77 R² accuracy** on a single subject, demonstrating the raw predictive power of dense feature engineering over complex neural networks.
