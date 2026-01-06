import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model


def main():
    # -----------------------------
    # Load Dataset
    # -----------------------------
    df = pd.read_csv("BengaliEmpatheticConversationsCorpus.csv")

    df = df[["Questions", "Answers"]].dropna()
    df.rename(
        columns={"Questions": "input_text", "Answers": "response_text"},
        inplace=True
    )

    hf_dataset = Dataset.from_pandas(df)
    hf_dataset = hf_dataset.shuffle(seed=42).select(range(8000))

    # -----------------------------
    # Tokenizer
    # -----------------------------
    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    def tokenize_function(example):
        text = example["input_text"] + " " + example["response_text"]
        return tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=128
        )

    tokenized_dataset = hf_dataset.map(tokenize_function)
    tokenized_dataset = tokenized_dataset.remove_columns(
        ["input_text", "response_text"]
    )

    def add_labels(batch):
        batch["labels"] = batch["input_ids"].copy()
        return batch

    tokenized_dataset = tokenized_dataset.map(add_labels)
    tokenized_dataset.set_format(type="torch")

    # -----------------------------
    # Model
    # -----------------------------
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto"
    )
    model.resize_token_embeddings(len(tokenizer))

    # -----------------------------
    # LoRA Configuration
    # -----------------------------
    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["c_attn"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # -----------------------------
    # Training Setup
    # -----------------------------
    training_args = TrainingArguments(
        output_dir="./empathetic-gpt2-lora",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        num_train_epochs=3,
        logging_steps=50,
        save_steps=500,
        save_total_limit=2,
        fp16=True,
        report_to="none"
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator
    )

    # -----------------------------
    # Train
    # -----------------------------
    trainer.train()

    # -----------------------------
    # Save Model
    # -----------------------------
    trainer.save_model("gpt2-lora-finetuned")
    tokenizer.save_pretrained("gpt2-lora-finetuned")


if __name__ == "__main__":
    main()
