# Parkinson's Disease Detection from Speech (PC-GITA)

This project explores detecting Parkinson's disease from sustained vowel recordings using **self-supervised speech embeddings** (Wav2Vec2 / WavLM) combined with different classifier heads (SVM, k-NN, GRU, LSTM, GRU+Attention).

The dataset used is **PC-GITA**, which contains vowel recordings (`A`, `E`, `I`, `O`, `U`) from two speaker groups:
- **Control** — healthy speakers (label `0`)
- **Patologicas** — speakers with Parkinson's disease (label `1`)

## Notebooks

| Notebook | Feature Extractor | Classifier | Description |
|---|---|---|---|
| [`wave2vec2_basic_working_using_dummy_dataset.ipynb`](./wave2vec2_basic_working_using_dummy_dataset.ipynb) | Wav2Vec2 (mean-pooled) | SVM + k-NN | Baseline/exploratory notebook. Includes EDA, PCA visualization of embeddings, confusion matrices, and stratified k-fold cross-validation. |
| [`Wavelm_svm.ipynb`](./Wavelm_svm.ipynb) | WavLM (sequence) | GRU with Attention → SVM | Most advanced pipeline; uses an attention mechanism to pool temporal features before classification. |
| [`GRU.ipynb`](./GRU.ipynb) | Wav2Vec2 (sequence) | GRU (mean-pooled) → SVM | Trains a GRU as a learned feature extractor, then classifies pooled features with an SVM. |
| [`lstm_svm.ipynb`](./lstm_svm.ipynb) | Wav2Vec2 (sequence) | LSTM (last timestep) → SVM | Similar to the GRU notebook but uses an LSTM and the final timestep's hidden state as the feature. Includes before/after waveform and embedding visualizations. |

Each notebook follows roughly the same two-stage pipeline:
1. **Feature extraction** — load audio, pass it through a frozen pretrained speech model (Wav2Vec2 or WavLM), and cache the resulting embeddings to `.npy` files.
2. **Classification** — load the cached embeddings, optionally refine them with a GRU/LSTM, and train a classical classifier (SVM / k-NN) on top.

## Dataset

The notebooks expect a `PCGITA.zip` archive containing a `Vowels` folder structured as:

```
PCGITA/
└── Vowels/
    ├── Control/
    │   ├── A/
    │   ├── E/
    │   ├── I/
    │   ├── O/
    │   └── U/
    └── Patologicas/
        ├── A/
        ├── E/
        ├── I/
        ├── O/
        └── U/
```

Each subfolder contains `.wav` recordings of speakers sustaining that vowel.

> **Note:** The PC-GITA dataset is not publicly redistributable and requires requesting access from its creators. It is not included in this repository.

## Setup

These notebooks were developed on **Google Colab** and currently mount Google Drive to load the dataset:

```python
from google.colab import drive
drive.mount('/content/drive')
!unzip -q -o "/content/drive/MyDrive/PCGITA.zip" -d "/content/"
```

To run them elsewhere, replace this with a local path to your extracted `PCGITA/Vowels` directory.

### Dependencies

```bash
pip install transformers torchaudio scikit-learn matplotlib seaborn pandas umap-learn
```

Core libraries used across notebooks:
- `torch`, `torchaudio` — audio loading and modeling
- `transformers` — pretrained Wav2Vec2 / WavLM models
- `scikit-learn` — SVM, k-NN, scaling, cross-validation, metrics
- `matplotlib`, `seaborn` — visualization

## Results

| Approach | Reported Accuracy |
|---|---|
| Wav2Vec2 (mean-pooled) + SVM / k-NN | *see notebook output* |
| WavLM + GRU-Attention + SVM | *see notebook output* |
| Wav2Vec2 + GRU + SVM | *see notebook output* |
| Wav2Vec2 + LSTM + SVM | *see notebook output* |

*(Fill in final accuracy numbers from each notebook's last cell once you've re-run them, or let me know the numbers and I'll update this table.)*

## Repository Structure

```
.
├── README.md
├── wave2vec2_basic_working_using_dummy_dataset.ipynb
├── Wavelm_svm.ipynb
├── GRU.ipynb
└── lstm_svm.ipynb
```

## Future Work
- Standardize feature extraction across notebooks into a shared script/module
- Add a proper train/val/test split with speaker-independent partitioning (avoid speaker leakage)
- Report precision, recall, and F1 alongside accuracy given potential class imbalance
- Experiment with fine-tuning the speech encoder instead of using it frozen
