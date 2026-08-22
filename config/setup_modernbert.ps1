# ============================================================
# MindAdapt-XAI
# ModernBERT DAPT Machine Setup
#
# Hardware target:
#   RTX 4090 24GB
#   Intel i9-13900K
#
# Python:
#   3.11
#
# Cache:
#   D:\HF_CACHE
#
# Project:
#   D:\Shreyas\MindAdapt-XAI
# ============================================================

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "============================================================"
Write-Host " MindAdapt-XAI - ModernBERT DAPT SETUP"
Write-Host "============================================================"
Write-Host ""


# ============================================================
# PATHS
# ============================================================

$PROJECT = "D:\Shreyas\MindAdapt-XAI"

$VENV = "$PROJECT\dapt_env"

$HF_HOME = "D:\HF_CACHE"

$HF_HUB_CACHE = "$HF_HOME\hub"

$HF_DATASETS_CACHE = "$HF_HOME\datasets"

$TRANSFORMERS_CACHE = "$HF_HOME\transformers"

$HF_ASSETS_CACHE = "$HF_HOME\assets"


# ============================================================
# CREATE DIRECTORIES
# ============================================================

Write-Host "[1/12] Creating directories..."

New-Item -ItemType Directory -Force -Path $PROJECT | Out-Null

New-Item -ItemType Directory -Force -Path $HF_HOME | Out-Null

New-Item -ItemType Directory -Force -Path $HF_HUB_CACHE | Out-Null

New-Item -ItemType Directory -Force -Path $HF_DATASETS_CACHE | Out-Null

New-Item -ItemType Directory -Force -Path $TRANSFORMERS_CACHE | Out-Null

New-Item -ItemType Directory -Force -Path $HF_ASSETS_CACHE | Out-Null


# ============================================================
# PYTHON 3.11 CHECK
# ============================================================

Write-Host ""
Write-Host "[2/12] Checking Python 3.11..."

$python311 = py -3.11 --version

Write-Host "Detected:"
Write-Host $python311

if (-not $python311.Contains("3.11")) {

    Write-Host ""
    Write-Host "ERROR: Python 3.11 was not found."
    Write-Host ""
    Write-Host "Install Python 3.11 first."
    exit 1
}


# ============================================================
# CREATE VIRTUAL ENVIRONMENT
# ============================================================

Write-Host ""
Write-Host "[3/12] Creating virtual environment..."

Set-Location $PROJECT

if (Test-Path $VENV) {

    Write-Host "Virtual environment already exists."

}
else {

    py -3.11 -m venv $VENV

    Write-Host "Virtual environment created."

}


# ============================================================
# USE VENV PYTHON DIRECTLY
#
# This avoids PowerShell execution-policy problems.
# ============================================================

$PYTHON = "$VENV\Scripts\python.exe"

$PIP = "$VENV\Scripts\pip.exe"


Write-Host ""
Write-Host "Python:"
& $PYTHON --version

Write-Host ""
Write-Host "Python executable:"
& $PYTHON -c "import sys; print(sys.executable)"


# ============================================================
# HUGGING FACE CACHE VARIABLES
# ============================================================

Write-Host ""
Write-Host "[4/12] Configuring Hugging Face cache..."

[Environment]::SetEnvironmentVariable(
    "HF_HOME",
    $HF_HOME,
    "User"
)

[Environment]::SetEnvironmentVariable(
    "HF_HUB_CACHE",
    $HF_HUB_CACHE,
    "User"
)

[Environment]::SetEnvironmentVariable(
    "HF_DATASETS_CACHE",
    $HF_DATASETS_CACHE,
    "User"
)

[Environment]::SetEnvironmentVariable(
    "TRANSFORMERS_CACHE",
    $TRANSFORMERS_CACHE,
    "User"
)

[Environment]::SetEnvironmentVariable(
    "HF_ASSETS_CACHE",
    $HF_ASSETS_CACHE,
    "User"
)

# Apply immediately to current PowerShell session
$env:HF_HOME = $HF_HOME
$env:HF_HUB_CACHE = $HF_HUB_CACHE
$env:HF_DATASETS_CACHE = $HF_DATASETS_CACHE
$env:TRANSFORMERS_CACHE = $TRANSFORMERS_CACHE
$env:HF_ASSETS_CACHE = $HF_ASSETS_CACHE


Write-Host "HF_HOME:"
Write-Host $env:HF_HOME

Write-Host "HF_HUB_CACHE:"
Write-Host $env:HF_HUB_CACHE

Write-Host "HF_DATASETS_CACHE:"
Write-Host $env:HF_DATASETS_CACHE


# ============================================================
# PYTHON / BLAS THREAD CONTROL
#
# Prevents the OpenBLAS memory allocation problem you
# previously encountered.
# ============================================================

Write-Host ""
Write-Host "[5/12] Configuring CPU thread limits..."

[Environment]::SetEnvironmentVariable(
    "OMP_NUM_THREADS",
    "4",
    "User"
)

[Environment]::SetEnvironmentVariable(
    "OPENBLAS_NUM_THREADS",
    "4",
    "User"
)

[Environment]::SetEnvironmentVariable(
    "MKL_NUM_THREADS",
    "4",
    "User"
)

[Environment]::SetEnvironmentVariable(
    "NUMEXPR_NUM_THREADS",
    "4",
    "User"
)

$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:NUMEXPR_NUM_THREADS = "4"


# ============================================================
# UPGRADE PIP
# ============================================================

Write-Host ""
Write-Host "[6/12] Upgrading pip..."

& $PYTHON -m pip install --upgrade pip setuptools wheel


# ============================================================
# PYTORCH
# ============================================================

Write-Host ""
Write-Host "[7/12] Installing PyTorch..."

& $PIP install torch torchvision


# ============================================================
# DAPT LIBRARIES
# ============================================================

Write-Host ""
Write-Host "[8/12] Installing DAPT libraries..."

& $PIP install `
    transformers `
    datasets `
    accelerate `
    tokenizers `
    safetensors `
    sentencepiece `
    protobuf `
    evaluate `
    huggingface_hub `
    numpy


# ============================================================
# OPTIONAL PERFORMANCE LIBRARIES
# ============================================================

Write-Host ""
Write-Host "[9/12] Installing useful performance libraries..."

& $PIP install `
    psutil `
    tqdm


# ============================================================
# HARDWARE CHECK
# ============================================================

Write-Host ""
Write-Host "[10/12] Checking NVIDIA GPU..."

nvidia-smi


# ============================================================
# PYTORCH CUDA CHECK
# ============================================================

Write-Host ""
Write-Host "[11/12] Running PyTorch CUDA test..."

& $PYTHON -c @"
import torch

print("=" * 60)
print("PYTORCH / CUDA CHECK")
print("=" * 60)

print("PyTorch version :", torch.__version__)
print("CUDA available  :", torch.cuda.is_available())
print("CUDA runtime    :", torch.version.cuda)

if torch.cuda.is_available():

    print("GPU             :", torch.cuda.get_device_name(0))

    props = torch.cuda.get_device_properties(0)

    print(
        "VRAM            :",
        round(props.total_memory / 1024**3, 2),
        "GB"
    )

    print(
        "BF16 supported  :",
        torch.cuda.is_bf16_supported()
    )

    print(
        "GPU count       :",
        torch.cuda.device_count()
    )

else:

    print("ERROR: CUDA unavailable.")

print("=" * 60)
"@


# ============================================================
# LIBRARY VERSION CHECK
# ============================================================

Write-Host ""
Write-Host "[12/12] Checking DAPT libraries..."

& $PYTHON -c @"
import torch
import transformers
import datasets
import accelerate
import tokenizers
import safetensors
import sentencepiece
import google.protobuf

print("=" * 60)
print("DAPT LIBRARIES")
print("=" * 60)

print("PyTorch       :", torch.__version__)
print("Transformers  :", transformers.__version__)
print("Datasets      :", datasets.__version__)
print("Accelerate    :", accelerate.__version__)
print("Tokenizers    :", tokenizers.__version__)
print("Safetensors   :", safetensors.__version__)
print("SentencePiece : OK")
print("Protobuf      : OK")

print("=" * 60)
"@


# ============================================================
# DISK SPACE
# ============================================================

Write-Host ""
Write-Host "============================================================"
Write-Host " DISK SPACE"
Write-Host "============================================================"

Get-PSDrive C,D |
    Select-Object Name,
    @{Name="FreeGB";Expression={[math]::Round($_.Free / 1GB,2)}},
    @{Name="UsedGB";Expression={[math]::Round($_.Used / 1GB,2)}}


# ============================================================
# FINAL
# ============================================================

Write-Host ""
Write-Host "============================================================"
Write-Host " BASIC SETUP COMPLETED"
Write-Host "============================================================"

Write-Host ""
Write-Host "Project:"
Write-Host $PROJECT

Write-Host ""
Write-Host "Virtual environment:"
Write-Host $VENV

Write-Host ""
Write-Host "Hugging Face cache:"
Write-Host $HF_HOME

Write-Host ""
Write-Host "IMPORTANT:"
Write-Host "Close this PowerShell window and open a NEW one"
Write-Host "before starting the ModernBERT checks."
Write-Host ""

Write-Host "Then run:"
Write-Host ""
Write-Host "cd D:\Shreyas\MindAdapt-XAI"
Write-Host ".\dapt_env\Scripts\python.exe --version"
Write-Host ""

Write-Host "============================================================"