
import sys
import time
import os
import json

import torch
import jiwer

from datasets import load_from_disk
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
)
from transformers.models.whisper.english_normalizer import BasicTextNormalizer
from peft import PeftModel


BASE_MODEL = "openai/whisper-tiny"
TEST_DATA = "data/test"
BATCH_SIZE = 8


def load_model(model_path):
    processor_path = BASE_MODEL

    processor = WhisperProcessor.from_pretrained(processor_path)

    if model_path == BASE_MODEL:
        print("Loading baseline Whisper model.")
        model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL)
        return model, processor

    adapter_config_path = os.path.join(model_path, "adapter_config.json")

    if os.path.isfile(adapter_config_path):
        with open(adapter_config_path, "r", encoding="utf-8") as f:
            adapter_config = json.load(f)

        print("Detected PEFT adapter:", adapter_config.get("peft_type"))

        base_model_name = adapter_config.get(
            "base_model_name_or_path",
            BASE_MODEL,
        )

        base_model = WhisperForConditionalGeneration.from_pretrained(
            base_model_name
        )

        model = PeftModel.from_pretrained(
            base_model,
            model_path,
        )

        return model, processor

    print("Loading full fine-tuned model.")

    model = WhisperForConditionalGeneration.from_pretrained(
        model_path
    )

    processor = WhisperProcessor.from_pretrained(model_path)

    return model, processor


def evaluate(model, processor, split=TEST_DATA, batch_size=BATCH_SIZE):
    normalizer = BasicTextNormalizer()
    dataset = load_from_disk(split)

    model.eval()

    references = []
    predictions = []

    start_time = time.time()

    for i in range(0, len(dataset), batch_size):
        batch = dataset[i:i + batch_size]

        inputs = processor.feature_extractor(
            batch["audio"],
            sampling_rate=16000,
            return_tensors="pt",
            return_attention_mask=True,
        )

        with torch.no_grad():
            generated_ids = model.generate(
                input_features=inputs.input_features,
                attention_mask=inputs.attention_mask,
                language="en",
                task="transcribe",
                max_new_tokens=225,
            )

        batch_predictions = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        predictions.extend(
            normalizer(text) for text in batch_predictions
        )

        references.extend(
            normalizer(text) for text in batch["text"]
        )

    elapsed = time.time() - start_time

    return {
        "wer": jiwer.wer(references, predictions),
        "cer": jiwer.cer(references, predictions),
        "sec": elapsed,
    }


if __name__ == "__main__":
    model_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else BASE_MODEL
    )

    model, processor = load_model(model_path)

    results = evaluate(model, processor)

    print(results)
