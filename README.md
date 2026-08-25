# MindAdapt-XAI

A domain-adaptive multi-task NLP framework for mental health analysis.

## Objectives

The system performs three tasks:

1. Depression Detection
2. Depression Severity Prediction
3. DSM-5 Symptom Detection

The project also incorporates Explainable AI (XAI) to provide explanations for model predictions.

## Overall Architecture

MentalReddit
→ Data Preprocessing
→ Domain-Adaptive Pretraining
→ MentalBERT / MentalRoBERTa
→ Encoder Selection
→ Shared Encoder
→ Multi-Task Heads
→ Final Predictions
→ XAI
→ Interpretable Results

## Tasks

### Depression Detection
Binary classification:
- 0 = No depression
- 1 = Depression

### Severity Prediction
Three-class classification:
- Mild
- Moderate
- Severe

### DSM-5 Symptom Detection
Multi-label classification involving 9 symptoms.

## XAI

Explainable AI will be used to identify important words/phrases contributing to model predictions.

## Dataset USed

1.  thePixel42/depression-detection
2.  hugginglearners/reddit-depression-cleaned 
3.  joshyii/suicide_depression_detection 
4.  jordanfan/suicide_depression
5.  Jillian/Depression_Detection_Reddit_train

https://github.com/eduagarcia/depsign-2023-ranlp

hf download Lucifer454545/MindAdapt-XAI-MentalReddit `
    --repo-type dataset `
    --include "models/downstream/depression_severity/modernbert/dapt_1000000_seed42/**" `
    --local-dir "C:\Users\Shreyas\Desktop\MindAdapt-XAI"

(Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned) ; (& d:\Shreyas\MindAdapt-XAI\dapt_env\Scripts\Activate.ps1)