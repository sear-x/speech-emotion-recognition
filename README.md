# Speech Emotion Recognition

Multi-class speech emotion classification on the [RAVDESS](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio) dataset using time-averaged Librosa acoustic features and a 4-block 1-D convolutional neural network in Keras/TensorFlow.

<img src="docs/confusion-matrix.png" width="520" alt="Confusion matrix across seven emotion classes showing highest recall on neutral and lowest on happy">

## Results and Evaluation Caveat

| Metric / Dataset | Value |
|---|---|
| Overall Test Accuracy | **58.1%** across 7 classes (`1,080` test examples; random baseline ~14.3%) |
| Source Recordings | 1,440 RAVDESS speech clips from 24 actors |
| Classes | `angry`, `disgust`, `fear`, `happy`, `neutral` (`calm` merged into `neutral`), `sad`, `surprise` |

### Per-Class Test Metrics

| Emotion | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| `neutral` | 0.64 | 0.93 | 0.76 | 212 |
| `surprise` | 0.60 | 0.70 | 0.65 | 131 |
| `angry` | 0.59 | 0.60 | 0.59 | 141 |
| `disgust` | 0.53 | 0.65 | 0.58 | 145 |
| `fear` | 0.54 | 0.53 | 0.54 | 161 |
| `sad` | 0.47 | 0.34 | 0.39 | 142 |
| `happy` | 0.66 | 0.17 | 0.27 | 148 |

**Data-Leakage Caveat:** Audio augmentation (producing 3 samples per clip: original, Gaussian noise, and time-stretch + pitch-shift, totalling 4,320 rows) runs *before* the random `train_test_split` (75% train / 25% test). Variants of the same utterance can therefore appear in both splits, making 58.1% an optimistic estimate. Rigorous evaluation requires speaker-disjoint splitting before augmentation.

## Feature Extraction and Model Architecture

1. **Windowing:** Each clip is loaded with `duration=2.5` seconds and `offset=0.6` seconds to skip leading silence.
2. **Acoustic Feature Vector (`extract_features`):** Horizontal concatenation of clip-averaged zero-crossing rate (ZCR), Chroma STFT, MFCCs, RMS energy, and Mel spectrogram.
3. **1-D CNN Classifier:** Four `Conv1D` + `MaxPooling1D` stages (`256 -> 128 -> 64 -> 32` filters, kernel size `5`, `relu`, `Dropout(0.2)` after stage 3), followed by `Flatten`, `Dense(16, relu)`, `Dropout(0.3)`, and `Dense(7, softmax)`.
4. **Training:** Adam optimizer, categorical cross-entropy loss, batch size `64`, `50` epochs, with `ReduceLROnPlateau(monitor='loss', factor=0.4, patience=4)`.

## Run Locally

```bash
pip install librosa tensorflow scikit-learn seaborn pandas matplotlib numpy
```

Open `Speech Emotion Recognition.ipynb`. It was executed in a Kaggle notebook with the RAVDESS dataset attached; to run locally, download RAVDESS and update the `RAV` directory path in Cell 6.
