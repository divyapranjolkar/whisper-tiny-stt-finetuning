import sys
import torch

from datasets import load_from_disk
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from peft import (
    LoraConfig,
    IA3Config,
    PrefixTuningConfig,
    get_peft_model,
)

from eval import evaluate


# Usage: python src\train.py <method>
# Methods: fft | lora | ia3 | bitfit | prefix
if len(sys.argv) != 2:
    raise SystemExit(
        "Usage: python src\\train.py <fft|lora|ia3|bitfit|prefix>"
    )

method = sys.argv[1].lower()

valid_methods = {"fft", "lora", "ia3", "bitfit", "prefix"}
if method not in valid_methods:
    raise SystemExit(f"Unknown method: {method}")


BASE_MODEL = "openai/whisper-tiny"
TRAIN_DATA_PATH = "data/train"
OUTPUT_PATH = f"outputs/{method}/final"

processor = WhisperProcessor.from_pretrained(
    BASE_MODEL,
    language="english",
    task="transcribe",
)

model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL)

model.config.forced_decoder_ids = None
model.generation_config.forced_decoder_ids = None


# Apply the selected fine-tuning method
if method == "lora":
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
        ),
    )

elif method == "ia3":
    model = get_peft_model(
        model,
        IA3Config(
            target_modules=["k_proj", "v_proj", "fc2"],
            feedforward_modules=["fc2"],
        ),
    )

elif method == "bitfit":
    # Freeze every parameter, then train only bias parameters.
    for param in model.parameters():
        param.requires_grad = False

    for name, param in model.named_parameters():
        if name.endswith(".bias"):
            param.requires_grad = True

elif method == "prefix":
    # Short Prefix Tuning compatibility test.
    model = get_peft_model(
        model,
        PrefixTuningConfig(
            task_type="SEQ_2_SEQ_LM",
            num_virtual_tokens=10,
        ),
    )

elif method == "fft":
    # Full fine-tuning: all model parameters remain trainable.
    pass


trainable = sum(
    param.numel()
    for param in model.parameters()
    if param.requires_grad
)

total = sum(param.numel() for param in model.parameters())

print(f"Method: {method}")
print(f"Trainable parameters: {trainable:,}")
print(f"Total parameters: {total:,}")
print(f"Trainable percentage: {100 * trainable / total:.4f}%")


class Collator:
    def __call__(self, batch):
        features = processor.feature_extractor(
            [item["audio"] for item in batch],
            sampling_rate=16000,
            return_tensors="pt",
        ).input_features

        labels_batch = processor.tokenizer(
            [item["text"] for item in batch],
            padding=True,
            return_tensors="pt",
        )

        labels = labels_batch.input_ids.masked_fill(
            labels_batch.attention_mask == 0,
            -100,
        )

        # Remove the decoder-start token if present in every label.
        if (labels[:, 0] == model.config.decoder_start_token_id).all():
            labels = labels[:, 1:]

        return {
            "input_features": features,
            "labels": labels,
        }


learning_rates = {
    "fft": 1e-5,
    "lora": 1e-3,
    "ia3": 3e-3,
    "bitfit": 1e-4,
    "prefix": 1e-3,
}

# FFT: 20 steps; Prefix: 20-step compatibility test;
# existing methods: 30 steps.
max_steps = 20 if method in {"fft", "prefix"} else 30

# Lower memory use for FFT and Prefix Tuning.
if method in {"fft", "prefix"}:
    batch_size = 1
    gradient_accumulation = 16
else:
    batch_size = 4
    gradient_accumulation = 4


args = Seq2SeqTrainingArguments(
    output_dir=f"outputs/{method}",
    per_device_train_batch_size=batch_size,
    gradient_accumulation_steps=gradient_accumulation,
    learning_rate=learning_rates[method],
    warmup_steps=2,
    max_steps=max_steps,
    logging_steps=5,
    save_strategy="no",
    use_cpu=True,
    remove_unused_columns=False,
    label_names=["labels"],
    report_to="none",
)

train_dataset = load_from_disk(TRAIN_DATA_PATH)

trainer = Seq2SeqTrainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    data_collator=Collator(),
)

trainer.train()

model.save_pretrained(OUTPUT_PATH)
processor.save_pretrained(OUTPUT_PATH)

print(f"Saved model to: {OUTPUT_PATH}")

metrics = evaluate(model, processor)
print(f"{method} evaluation:", metrics)