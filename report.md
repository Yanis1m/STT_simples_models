# STT Project Report: Architecture Comparison

## Introduction
The objective of this project was to build and compare different acoustic models for Automatic Speech Recognition (ASR) using the LJSpeech dataset. I implemented and evaluated four main families of architectures: MLP, CNN, RNNs (LSTM/GRU/BiLSTM), and Transformers, all trained using the CTC loss function.

## Architectures Implemented

### 1. MLP (Baseline)
- **Structure**: Simple feed-forward network with context windows (MFCCs).
- **Performance**: Established a baseline but struggled with temporal dependencies.
- **Limitation**: Fixed context window prevents modeling long-term dependencies.

### 2. CNN (Convolutional Neural Network)
- **Structure**: 2D Convolutions on MelSpectrograms.
- **Performance**: Faster convergence than MLP. Good at extracting local spectral features.
- **Limitation**: Limited receptive field; cannot easily model global context of a sentence.

### 3. RNNs (LSTM, GRU, BiLSTM)
- **Structure**: Recurrent layers processing the sequence step-by-step.
- **Variants**:
  - **LSTM/GRU**: Unidirectional. Good at past context.
  - **BiLSTM**: Bidirectional. Sees both past and future context.
- **Performance**: **BiLSTM** was the top performer, achieving the lowest loss (~0.37) and most accurate phonetic transcriptions.
- **Trade-off**: Slower training time per epoch due to sequential computation.

### 4. Transformer
- **Structure**: Encoder-only Transformer with Self-Attention and Positional Encoding.
- **Optimization**: Required **OneCycleLR** scheduler and **MPS acceleration** to converge effectively.
- **Performance**: showed promise with global attention but converged slower than BiLSTM on small data subsets.
- **Insight**: Transformers lack the inductive biases of CNNs/RNNs (locality/sequentiality) and typically require more data or warmup to shine.

## Comparative Analysis

| Architecture | Temporal Context | Training Speed | Convergence (Small Data) | Accuracy |
| :--- | :--- | :--- | :--- | :--- |
| **MLP** | Fixed Window | Fast | Moderate | Low |
| **CNN** | Local | Medium | Fast | Moderate |
| **LSTM/GRU** | Past (Unidirectional) | Fast (GRU) / Med (LSTM) | Good | Good |
| **BiLSTM** | **Past + Future** | **Slow** | **Excellent** | **Best** |
| **Transformer**| Global (Attention) | Fast (Parallelizable) | Slow (Needs Warmup) | High Potential |

## Conclusion
For this specific task (offline ASR on LJSpeech subset):
1.  **BiLSTM** is the most robust choice, offering the best balance of stability and accuracy by leveraging full context.
2.  **Transformers** are powerful but more sensitive to hyperparameters (learning rate) and dataset size. With more resources (data and compute time), the Transformer could likely be trained to outperform the BiLSTM.
3.  **GRUs** offer a good speed/accuracy compromise for streaming applications where future context isn't available.
