# 🎙️ Deep Learning Based Arabic Audio Understanding and Retrieval System

> Fine-tuned Whisper ASR + Emotion Detection + Speaker Gender Classification + Keyword Spotting + Summarization

[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-whisper--small--arabic--egyptian-FFD21E)](https://huggingface.co/NasserHossam/whisper-small-arabic-egyptian)

---

## 📋 Project Overview

This project builds an end-to-end deep learning pipeline for Arabic speech understanding. It converts Arabic audio to text using a fine-tuned Whisper model, then analyzes the transcript and audio for emotion, speaker gender, keywords, and generates summaries.

### System Pipeline

```
Arabic Audio Input
       │
       ▼
┌─────────────────────┐
│   Whisper Small     │  Fine-tuned on FLEURS ar_eg
│   Speech-to-Text    │  WER: 24.6%
└─────────────────────┘
       │
       ▼
  Arabic Transcript
       │
  ┌────┴─────┬──────────────┬─────────────────┐
  ▼          ▼              ▼                 ▼
Emotion   Speaker      Keyword            Summary
Detection  Gender       Spotting          (mT5)
CNN-BiLSTM  x-vector   Rule-based +    XLSum Multi-
RAVDESS     CNN        Semantic Search  lingual
```

---

## 🗂️ Repository Structure

```
Arabic-Speech-Recognition-ASR/
│
├── notebooks/
│   ├── 01_whisper_finetune_fleurs.ipynb        # ASR fine-tuning on Kaggle
│   ├── 02-emotion-detection-cnn-lstm.ipynb     # Emotion detection
│   ├── 03-speaker-identification.ipynb         # Speaker gender classification
│   ├── 04-keyword-spotting-summarization.ipynb # Keywords + Summary
│   └── 05-gradio-demo.ipynb                    # Interactive demo
│
├── models/
│   ├── best_emotion_model.pth                  # Trained CNN-BiLSTM weights
│   ├── best_speaker_model.pth                  # Trained x-vector CNN weights
│   └── whisper-arabic-fleurs-final/            # Fine-tuned Whisper config files
│       ├── config.json
│       ├── generation_config.json
│       ├── tokenizer.json
│       ├── tokenizer_config.json
│       └── processor_config.json
│
├── requirements.txt
└── README.md
```

> **Whisper weights:** `model.safetensors` (~970 MB) is too large for GitHub, so the fine-tuned model is published on Hugging Face: **[NasserHossam/whisper-small-arabic-egyptian](https://huggingface.co/NasserHossam/whisper-small-arabic-egyptian)** (test WER **24.6%** on FLEURS ar_eg).
> Download it into `models/` with:
> ```bash
> hf download NasserHossam/whisper-small-arabic-egyptian --local-dir models/whisper-arabic-fleurs-final
> ```

---

## 🧠 Models & Architecture

### 1. Speech-to-Text — Whisper Small (Fine-tuned)

| Property | Value |
|---|---|
| Base model | `openai/whisper-small` |
| Parameters | 244M |
| Dataset | FLEURS ar_eg (Egyptian Arabic) |
| Train samples | 2,104 |
| Training steps | 1,600 (early stopping; best checkpoint at step 600) |
| Learning rate | 5e-6 |
| WER before fine-tuning | ~45–55% |
| WER after fine-tuning | **24.6%** (test) |

**Fine-tuning details:**
- Data augmentation: Gaussian noise, time stretch, pitch shift, volume scaling, silence padding
- Optimizer: AdamW with cosine LR scheduler
- Mixed precision: fp16
- Early stopping: patience=5 evaluations

### 2. Emotion Detection — CNN-BiLSTM

| Property | Value |
|---|---|
| Architecture | CNN (3 blocks) + BiLSTM (2 layers, bidirectional) |
| Input features | MFCC + Δ + ΔΔ → shape (120, 200) |
| Dataset | RAVDESS (1,440 samples, 24 actors) |
| Classes | neutral, happy, sad, angry |
| Parameters | ~2.5M |
| Sample rate | 22,050 Hz |

### 3. Speaker Gender Classification — x-vector CNN

| Property | Value |
|---|---|
| Architecture | CNN (3 blocks) + Statistics Pooling + FC layers |
| Input features | Mel Filterbank → shape (80, 300) |
| Task | Gender classification (not individual speaker identity) |
| Dataset | FLEURS ar_eg with gender metadata |
| Classes | male, female |
| Embedding dim | 256-dimensional d-vector |
| Sample rate | 16,000 Hz |

### 4. Keyword Spotting

| Method | How |
|---|---|
| Rule-based | Arabic normalization (diacritics, alef variants) + substring matching |
| Semantic | `paraphrase-multilingual-MiniLM-L12-v2` embeddings + cosine similarity |
| Categories | Emergency 🔴, Deadline 🟡, Exam 🟠, Meeting 🔵, Important 🟣 |

### 5. Summarization — mT5 XLSum

| Property | Value |
|---|---|
| Model | `csebuetnlp/mT5_multilingual_XLSum` |
| Trained on | 1M+ news articles, 44 languages including Arabic |
| Decoding | Beam search (beams=4, max 80 new tokens) |

---

## 📊 Datasets

| Dataset | Used for | Size | Link |
|---|---|---|---|
| FLEURS ar_eg | ASR fine-tuning + Speaker ID | ~10h, 2,827 samples | [HuggingFace](https://huggingface.co/datasets/google/fleurs) |
| RAVDESS | Emotion Detection | 1,440 samples, 24 actors | [HuggingFace](https://huggingface.co/datasets/narad/ravdess) |

---

## 📈 Evaluation Results

### Speech Recognition (WER — lower is better)

| Model | WER |
|---|---|
| Whisper-small zero-shot (no fine-tuning) | ~45–55% (estimate, not benchmarked in this repo) |
| Whisper-small fine-tuned on FLEURS ar_eg ([weights](https://huggingface.co/NasserHossam/whisper-small-arabic-egyptian)) | **24.6%** |

### Training Progress

WER below is validation WER during training of the published model. The headline 24.6% is the test-set WER of the best checkpoint (load_best_model_at_end with metric_for_best_model=wer), on 428 FLEURS ar_eg test samples. WER is computed after Arabic normalization (diacritics removed, letter variants unified, punctuation removed).

| Step | Val Loss | Val WER |
|---|---|---|
| 200 | 0.655 | 24.9% |
| 400 | 0.374 | 23.4% |
| 600 | 0.381 | 23.0% ← best |
| 800 | 0.401 | 23.7% |
| 1000 | 0.430 | 23.8% |
| 1200 | 0.452 | 23.3% |
| 1400 | 0.465 | 23.4% |
| 1600 | 0.472 | 23.5% ← early stop |

An earlier run of the same notebook reported 21.8% test WER, but its weights were not kept. The published model was retrained with identical settings (Kaggle T4, transformers 4.57, datasets 3.6); the gap is run-to-run variance from random augmentation and data order. The notebook pins `datasets==3.6.0`, because FLEURS uses a loading script that datasets 4.x no longer runs.

### Emotion Detection

| Metric | Value |
|---|---|
| Architecture | CNN-BiLSTM |
| Dataset | RAVDESS → 4 classes |
| Classes | neutral, happy, sad, angry |
| Best validation accuracy | 63.9% |
| Test accuracy | 61% (216 RAVDESS test samples) |
| Test macro F1 | 0.56 |

### Speaker gender classification

| Metric | Value |
|---|---|
| Architecture | x-vector CNN |
| Task | Gender classification |
| Classes | male, female |
| Test accuracy | 100% (427 FLEURS ar_eg test samples) |
| Note | Training data is imbalanced: 80% female, 20% male |

---

## 🚀 Quick Start

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Gradio Demo Locally

1. Clone the repository:
```bash
git clone https://github.com/NasserHossam/Arabic-Speech-Recognition-ASR
cd Arabic-Speech-Recognition-ASR
```

2. Download the Whisper weights from Hugging Face (the emotion and speaker models are already in `models/`):
```bash
pip install -U huggingface_hub
hf download NasserHossam/whisper-small-arabic-egyptian --local-dir models/whisper-arabic-fleurs-final
```

3. Open `notebooks/05-gradio-demo.ipynb` in VS Code.

4. Update paths in **Cell 10**:
```python
WHISPER_PATH = './models/whisper-arabic-fleurs-final'
# or load straight from the Hub, no download step needed:
# WHISPER_PATH = 'NasserHossam/whisper-small-arabic-egyptian'
```

5. Update paths in **Cell 14**:
```python
EMOTION_PATH = './models/best_emotion_model.pth'
SPEAKER_PATH = './models/best_speaker_model.pth'
```

6. Update **Cell 18** last line:
```python
demo.launch(share=False, server_name='0.0.0.0', server_port=7860)
```

7. Run all cells → open `http://localhost:7860`

### Run on Kaggle (Recommended)

Each notebook is self-contained and designed for Kaggle T4 GPU:

| Notebook | Task | Kaggle Time |
|---|---|---|
| 01_whisper_finetune_fleurs | ASR fine-tuning | ~5.5 hours |
| 02-emotion-detection-cnn-lstm | Emotion Detection | ~28 min |
| 03-speaker-identification | Speaker Gender | ~30 min |
| 04-keyword-spotting-summarization | Keywords + Summary | ~15 min |
| 05-gradio-demo | Interactive Demo | ~12 min |

---

## 🎛️ Demo Interface

The Gradio demo provides a web interface with:

- **Microphone recording** or **file upload** (.wav / .mp3)
- **5 analysis modules** (individually toggleable):
  - 🎙️ Speech-to-Text — Arabic transcript
  - 😊 Emotion Detection — probability bars for 4 emotions
  - 👤 Speaker Gender — male/female with confidence
  - 🔍 Keyword Spotting — exact + semantic matching
  - 📝 Summarization — compressed Arabic summary

---

## 📁 Data Augmentation

Applied to training set only — validation and test kept clean:

| Augmentation | Probability | Simulates |
|---|---|---|
| Gaussian noise | 80% | Microphone background noise |
| Time stretch ±10% | 56% | Fast or slow speakers |
| Pitch shift ±1.5 semitones | 40% | Different voice tones |
| Volume scaling 0.7–1.3x | 80% | Loud or quiet recordings |
| Silence padding up to 0.25s | 24% | Different recording start times |

---

## ⚠️ Limitations

- The emotion model is trained on RAVDESS, an English acted-speech dataset. Its accuracy on natural Egyptian Arabic speech is expected to be lower than the reported RAVDESS test results.
- The speaker module classifies gender (male/female). It does not identify individual speakers.
- The zero-shot Whisper WER range (~45–55%) is an estimate and was not measured in this project.

## 📄 License

This project is for academic purposes only.

---

## 👥 Credits

- The Whisper fine-tuning notebook (`notebooks/01_whisper_finetune_fleurs.ipynb`) was developed by a teammate.

## 🙏 Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) — base ASR model
- [Google FLEURS](https://huggingface.co/datasets/google/fleurs) — Arabic speech dataset
- [RAVDESS](https://zenodo.org/record/1188976) — emotion speech dataset
- [mT5 XLSum](https://huggingface.co/csebuetnlp/mT5_multilingual_XLSum) — Arabic summarization model
- [HuggingFace Transformers](https://huggingface.co/transformers) — model training framework
- [Gradio](https://gradio.app) — demo interface
