"""Gradio demo for the MELD text emotion classifier (DistilRoBERTa).

Run the training notebook first so that the model folder below exists,
or point MODEL_DIR to your saved model.
"""
import gradio as gr
from transformers import pipeline

MODEL_DIR = "distilroberta_meld"

clf = pipeline(
    "text-classification",
    model=MODEL_DIR,
    tokenizer=MODEL_DIR,
    top_k=None,
    device=-1,
)


def predict(text):
    res = clf(text)
    if isinstance(res[0], list):
        res = res[0]
    return {r["label"]: float(r["score"]) for r in res}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=2, placeholder="Type a sentence..."),
    outputs=gr.Label(num_top_classes=7),
    title="MELD Text Emotion Classifier",
    description=(
        "DistilRoBERTa fine-tuned on a MELD subset (text only). "
        "Baseline test results: 63% accuracy, 0.60 weighted F1. "
        "The model often defaults to neutral on short, out-of-domain sentences."
    ),
    examples=[
        "I can't believe you did that to me!",
        "That's wonderful news!",
        "Okay, fine.",
    ],
)

if __name__ == "__main__":
    demo.launch()
