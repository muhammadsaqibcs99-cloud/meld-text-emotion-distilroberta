# MELD Text Emotion Classifier (DistilRoBERTa)

A one-day baseline for emotion recognition in conversation, fine-tuning DistilRoBERTa on the text of the MELD dataset. This is the text branch of my MSCS thesis work on multimodal emotion classification (text, audio, image), and the first step towards a full multimodal version.

## Problem

Classify each utterance from the TV series *Friends* into one of seven emotions: anger, disgust, fear, joy, neutral, sadness, surprise.

## Dataset

MELD (Multimodal EmotionLines Dataset), text files only: `train_sent_emo.csv`, `dev_sent_emo.csv`, `test_sent_emo.csv`. Official source: https://github.com/declare-lab/MELD

Because this was built on a free CPU runtime within one day, I used stratified random subsets (seed 42):

| Split | Utterances |
|---|---|
| Train | 2,000 |
| Validation | 500 |
| Test | 500 |

The data itself is not included in this repository. Download it from the official source.

## Method

- Model: `distilroberta-base` with a sequence classification head
- Max sequence length: 64 tokens
- Epochs: 3, batch size 16, learning rate 2e-5, weight decay 0.01, 38 warmup steps
- Loss: standard cross-entropy
- Hardware: CPU (Google Colab), about 37 minutes of training

A first attempt with full inverse-frequency class weights collapsed onto one class (8% accuracy), so I removed the weights and lowered the learning rate. Gentler class weighting is planned for version two.

## Results (test set, 500 utterances)

| Metric | Score |
|---|---|
| Accuracy | 0.63 |
| Weighted F1 | 0.60 |
| Macro F1 | 0.36 |

Per-class results:

| Emotion | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| anger | 0.52 | 0.26 | 0.34 | 66 |
| disgust | 0.00 | 0.00 | 0.00 | 13 |
| fear | 0.00 | 0.00 | 0.00 | 9 |
| joy | 0.56 | 0.64 | 0.59 | 77 |
| neutral | 0.74 | 0.86 | 0.80 | 241 |
| sadness | 0.38 | 0.20 | 0.26 | 40 |
| surprise | 0.42 | 0.61 | 0.50 | 54 |

![Confusion matrix](confusion_matrix.png)

## Limitations

- The model is trained on only 2,000 utterances, about a fifth of the MELD training set.
- MELD is heavily imbalanced (neutral is roughly 47% of the data). The model is strong on neutral, and it never correctly predicts disgust or fear.
- It often defaults to neutral on short, out-of-domain sentences, because MELD is sitcom dialogue.
- Each utterance is classified alone, without the surrounding conversation, and without audio or visual cues.
- Test results come from a single run on a small test subset, so differences of a few points are not reliable.

## Demo app

A small Gradio app is included in `app.py`. The trained weights (about 330 MB) are not stored in this repo. To run it, re-run the notebook to produce the model folder `distilroberta_meld`, then:

```bash
pip install -r requirements.txt
python app.py
```

## Future work

1. Train on the full MELD training set (GPU).
2. Add the previous one or two utterances as dialogue context.
3. Use mild class weighting or oversampling for rare emotions.
4. Add audio features and fuse them with the text model, extending my thesis on multimodal emotion classification.

## Files

- `meld_text_emotion.ipynb`: full notebook (data loading, training, evaluation)
- `app.py`: Gradio demo
- `confusion_matrix.png`: test-set confusion matrix
- `requirements.txt`: dependencies
