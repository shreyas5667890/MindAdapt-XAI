# MindAdapt-XAI

**A Comparative Domain-Adaptive Pretraining and Explainable Multi-Task Architecture for Mental Health NLP**

## Project Overview

MindAdapt-XAI is a research framework for mental-health language analysis on social-media discourse. General-purpose Transformer encoders generalize poorly to the noisy, informal language of Reddit-style posts, so the project first adapts encoders to a large in-domain corpus through Domain-Adaptive Pretraining (DAPT), then compares encoder families and fine-tunes a single shared encoder on three clinically motivated tasks.

The research objectives are to: (1) quantify the effect of DAPT on masked-language-model loss and perplexity; (2) compare RoBERTa, DeBERTa-v3, and ModernBERT under identical data and hyperparameters; (3) study single-task versus joint multi-task learning for the three tasks; and (4) provide token-level explanations using Integrated Gradients.

The three downstream tasks are depression detection (binary), depression severity (multi-class), and DSM-5 symptom detection (nine-label multi-label), each drawn from public Reddit-based mental-health datasets. The repository contains the full, reproducible pipeline — preprocessing, tokenization, DAPT, single-task fine-tuning, joint multi-task training, XAI, and an interactive demo — together with the resulting JSON/CSV metrics and figures.

## Key Features

- **Domain-Adaptive Pretraining (DAPT):** continued masked-language-model pretraining on a cleaned MentalReddit corpus (6.5M+ comments), using 512-token sequences and 15% masking.
- **Comparative encoder analysis:** RoBERTa-base, DeBERTa-v3-base, and ModernBERT-base trained on identical splits.
- **Multi-task learning:** one shared encoder with three heads — depression detection (binary), depression severity (multi-class), and DSM-5 symptom detection (9-label multi-label).
- **Explainability:** Integrated Gradients attributions computed over input tokens for each prediction head.
- **Interactive demo:** a Flask application that serves the trained multi-task model.
- **Reproducibility:** a fixed seed (42) and deterministic data splits are used across all experiments.

## Architecture

```mermaid
flowchart LR
    A[MentalReddit] --> B[Preprocessing & Deduplication]
    B --> C[Tokenization 512 tokens]
    C --> D[Domain-Adaptive Pretraining]
    D --> E[Shared Transformer Encoder]
    E --> F1[Depression Detection Head]
    E --> F2[Depression Severity Head]
    E --> F3[DSM-5 Symptom Head]
    F1 --> G[Integrated Gradients Explanations]
    F2 --> G
    F3 --> G
```

A single shared encoder represents the input once; three lightweight linear heads then produce task-specific outputs, and Integrated Gradients attribute each prediction back to input tokens. The shared representation is formed by masked mean pooling over the encoder's final hidden state, so no encoder-specific classification token is required.

## Experimental Results

### Dataset Processing and Tokenization

Raw MentalReddit data contained 7,314,363 initial records; after cleaning, filtering, and hash-based deduplication, 6,536,924 comments were retained across 108 subreddit communities. Preprocessing throughput was approximately 1,504 records/second. For DAPT, this corpus was split deterministically into 6,471,580 training and 65,344 validation records. A 100,000-comment sample was used for token-length analysis; at a 512-token sequence length, coverage of the corpus was:

| Encoder | Coverage @ 512 tokens |
|---|---:|
| RoBERTa | 99.63% |
| DeBERTa-v3 | 99.64% |
| ModernBERT | 99.64% |

### Domain-Adaptive Pretraining

DAPT reduced validation loss for all three encoders. ModernBERT reached a reported post-DAPT validation loss of 3.8006 and a perplexity of 44.73 after 10,000 optimization steps.

| Model | Baseline Loss | Post-DAPT Loss | Post-DAPT Perplexity |
|---|---:|---:|---:|
| RoBERTa-base | 4.4463 | 3.9869 | 53.88 |
| ModernBERT-base | 4.2619 | 3.8006 | 44.73 |
| DeBERTa | 4.5585 | 4.3255 | 55.69 |

### Single-Task Evaluation

| Task | Best Reported Model | Metric |
|---|---|---|
| Depression detection | ModernBERT | F1: 0.9892 |
| Depression severity | RoBERTa | Macro-F1: 0.8023 |
| DSM-5 symptom detection | ModernBERT | Macro-F1: 0.7536 |

### Joint Multi-Task Evaluation

With one shared encoder and all three heads trained jointly, performance is reported per task and averaged:

| Model | Depression F1 | Severity Macro-F1 | DSM-5 Macro-F1 | Mean Multi-Task F1 |
|---|---:|---:|---:|---:|
| RoBERTa | 98.57% | 78.89% | 71.93% | 83.13% |
| ModernBERT | 97.76% | 79.96% | 70.63% | 82.12% |
| DeBERTa-v3 | 95.68% | 75.45% | 68.79% | 80.00% |

Single-task numbers reflect individually fine-tuned models, whereas the joint table reflects a shared encoder trained on all three tasks simultaneously; the two settings are not directly interchangeable. Note also that the paper reports a ModernBERT severity value of 0.7996 in its summary table, which differs from the 0.7898 single-task comparison value — this discrepancy is preserved here for verification.

### DSM-5 Symptom Detection (Standalone)

ModernBERT's standalone DSM-5 head reported a Macro-F1 of 0.7536, Micro-F1 of 0.7594, Weighted-F1 of 0.7617, Hamming loss of 0.0497, and exact-match accuracy of 61.19%. Exact-match accuracy is the most demanding of these, since it requires all nine symptom labels in a sample to be correct.

## Results and Visualizations

![End-to-end pipeline](results/Flowchart_19.08.png)
*End-to-end architecture: corpus ingestion through DAPT, the shared encoder, task heads, and XAI.*

![Preprocessing completion](results/Pre_processing_completion.png)
*Preprocessing and deduplication completion over the MentalReddit corpus.*

![Token-length analysis](results/Transformer%20token%20length%20analysis%20result%20.png)
*Token-length coverage analysis at 512 tokens across the three encoders.*

![Corpus statistics](results/Corpus%20Analysis%20Result%201.png)
*Cleaned-corpus statistics: record counts, length distribution, and subreddit diversity.*

![Train/validation split](results/Train%20Validation%20Split%20result.png)
*Deterministic DAPT train/validation split of the cleaned corpus.*

## Technology Stack

Python 3.11, PyTorch, Hugging Face Transformers, Datasets, Tokenizers, and Accelerate; scikit-learn, pandas, and NumPy for evaluation; Matplotlib and Seaborn for figures; Flask for the demo web interface; tqdm and PyYAML for tooling. Explainability is implemented with a custom Integrated Gradients routine; `shap` is listed as a dependency but the shipped XAI module uses Integrated Gradients.

## Project Structure

```
MindAdapt-XAI/
├── app/                  # Flask inference demo (app.py, templates/, static/)
├── config/               # config.yaml, ModernBERT setup/check scripts
├── preprocessing/        # corpus cleaning, tokenization, dataset preparation
├── training/
│   ├── dapt/             # DAPT tokenization and training scripts
│   ├── downstream/       # single-task fine-tuning scripts
│   └── multitask/        # shared-encoder model + multi-task training
├── evaluation/           # result aggregation (build_master_results.py)
├── xai/                  # Integrated Gradients + prediction validation
├── results/              # metrics (JSON/CSV) and figures (PNG)
├── checkpoints/          # placeholder (models are not tracked)
├── main.py               # environment sanity check
└── requirements.txt
```

## Installation and Usage

Create an environment and install dependencies:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Project-specific paths, Hugging Face cache locations, and CPU thread limits are configured by `config/setup_modernbert.ps1` (Windows), which also verifies the PyTorch/CUDA installation. The pipeline targets Python 3.11 and runs on CPU or CUDA devices; training used mixed precision (bf16) on a single GPU. Run `python main.py` to confirm that the environment is set up correctly.

Run the pipeline components (from the repository root unless noted):

```powershell
# Domain-Adaptive Pretraining (argparse-driven)
python training/dapt/train_mordernbert_dapt_1m.py --model modernbert --max_train_samples 1000000 --learning_rate 1e-5 --bf16

# Joint multi-task training (imports local modules; run from its folder)
cd training/multitask
python train_multitask_roberta.py

# Integrated Gradients explanations
python xai/integrated_gradients.py

# Interactive Flask demo
python app/app.py
```

The source dataset is `dlb/mentalreddit`. **Processed datasets and trained checkpoints are not included in this repository** (`checkpoints/` is a placeholder); they must be produced by the preprocessing and training scripts, or obtained separately. The Flask demo and the XAI script both require a trained checkpoint at `models/multitask/roberta/final/multitask_training_state.pt` and will raise an error if it is missing. Default training settings are defined in `config/config.yaml`.

## Limitations and Responsible Use

- Predictions are made on social-media text and are **not clinical diagnoses**; they must not be used as a substitute for professional mental-health assessment.
- Integrated Gradients provides token-level feature attribution, not causal proof of model reasoning.
- Clinical validation and comprehensive explanation-faithfulness evaluation remain future work, as stated in the paper.
- Results are reported on specific datasets and splits and should not be assumed to generalize to other populations or platforms.

## Citation

Kudu, N., Kharat, S., Varadkar, R., Nandkar, P., & Naikdhure, S. *MindAdapt-XAI: A Comparative Domain-Adaptive Pretraining and Explainable Multi-Task Architecture for Mental Health NLP.* Manuscript (in preparation), Vidyalankar Institute of Technology, Mumbai, India.
