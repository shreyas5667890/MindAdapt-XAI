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

## FOR DOWNLOADING TOKENIZED DATA 
hf download Lucifer454545/MindAdapt-XAI-MentalReddit `
"tokenized/modernbert" `
--repo-type=dataset `
--local-dir "D:\Shreyas\MindAdapt-XAI\data\processed\tokenized\modernbert"

## SETUP
1. Run setup_modernbert.ps1
             ↓
2. Open NEW PowerShell
             ↓
3. Verify Python 3.11
             ↓
4. Verify CUDA / RTX 4090
             ↓
5. Copy ModernBERT tokenized dataset
             ↓
6. Run check_modernbert.py
             ↓
7. Only if ALL CHECKS PASS
             ↓
8. Start 1M ModernBERT DAPT

## EXECUTION POLICY BYPASS COMMAND
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

## TRAIN MODERNBERT 1M
python training\dapt\train_dapt_1m.py --model modernbert --max_train_samples 1000000 --max_validation_samples 1000 --bf16 --learning_rate 1e-5