# Fine-Tuning GPT-2 with LoRA for Bengali Empathetic Conversations

## Overview
This project fine-tunes a GPT-2 language model on a Bengali Empathetic Conversations dataset using parameter-efficient fine-tuning (LoRA).  
The goal is to generate empathetic and context-aware responses in Bengali while operating under limited GPU resources.

## Dataset
- Bengali Empathetic Conversations Corpus
- Columns:
  - Questions: User input
  - Answers: Empathetic responses
- 8,000 samples used after cleaning and shuffling

## Model & Method
- Base Model: GPT-2
- Fine-Tuning Strategy: LoRA (Low-Rank Adaptation)
- Target Modules: Attention projection layers (`c_attn`)
- Trainable Parameters: <1% of total parameters

## Training Configuration
- Batch Size: 2
- Gradient Accumulation: 8
- Epochs: 3
- Learning Rate: 2e-4
- Mixed Precision (FP16): Enabled
- Environment: Kaggle / Colab Free GPU (T4)

## Evaluation
- Training loss steadily decreased to ~1.15
- Qualitative human evaluation performed on generated Bengali responses
- Responses demonstrate improved empathy and coherence

## Files
- train.py: End-to-end training pipeline
- requirements.txt: Dependencies
- demo.ipynb: Experimentation notebook
- gpt2-lora-finetuned/: Saved fine-tuned model

## How to Run
```bash
pip install -r requirements.txt
python train.py
