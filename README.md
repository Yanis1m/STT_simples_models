# Speech-to-Text (STT) Pipeline

This project implements a Speech-to-Text pipeline from scratch using PyTorch. It explores various neural network architectures, evolving from a simple MLP to advanced RNNs and Transformers, all trained with CTC (Connectionist Temporal Classification) loss.

## Project Structure
- `dataset.py`: Handles audio loading (Librosa), feature extraction (MelSpectrogram), and text processing.
- `model.py`: Contains the model architectures:
  - `SimpleMLP`: Baseline MLP.
  - `CNNModel`: Convolutional Neural Network.
  - `RNNModel`: Supports LSTM, GRU, and BiLSTM.
  - `TransformerModel`: Encoder-only Transformer with Positional Encoding.
- `train.py`: Main training script with support for MPS (Apple Silicon) and CUDA.

## Installation

1. **Clone the repository**:
   ```bash
   git clone git@github.com:Yanis1m/STT_simples_models.git
   cd STT_simples_models
   ```
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: Ensure you have `ffmpeg` installed for audio processing if needed by `torchaudio`/`librosa`.*

## Usage

The `train.py` script is the entry point for training all models.

### Common Arguments
- `--epochs`: Number of training epochs (default: 25).
- `--lr`: Learning rate (default: 1e-3).
- `--limit_samples`: Train on a subset (e.g., 500) for quick verification.
- `--output_dir`: Directory to save checkpoints.

### 1. Train MLP (Baseline)
Train the simple MLP baseline:
```bash
python3 train.py --model_type mlp --epochs 25 --output_dir checkpoints/mlp
```

### 2. Train RNNs (LSTM / GRU / BiLSTM)
**BiLSTM** (Recommended for best accuracy):
```bash
python3 train.py --model_type bilstm --epochs 25 --output_dir checkpoints/bilstm
```

**LSTM**:
```bash
python3 train.py --model_type lstm --epochs 25 --output_dir checkpoints/lstm
```

**GRU**:
```bash
python3 train.py --model_type gru --epochs 25 --output_dir checkpoints/gru
```

### 3. Train Transformer
Uses Positional Encoding and Self-Attention. Optimized for MPS with a learning rate scheduler.
```bash
python3 train.py --model_type transformer --epochs 50 --lr 5e-4 --output_dir checkpoints/transformer
```

## Results
See `report.md` for a detailed comparative analysis of the architectures.
