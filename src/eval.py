
import sys
import time

import torch
import jiwer
from datasets import load_from_disk
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
)
from transformers.models.whisper.english_normalizer import BasicTextNormalizer


def evaluate(model, processor, split="data/test", batch_size=8):
    normalizer = BasicTextNormalizer()
    dataset = load_from_disk(split)

    model.eval()
    references = []
    predictions = []

    start_time = time.time()

    for i in range(0, len(dataset), batch_size):
        batch = dataset[i : i + batch_size]

        inputs = processor.feature_extractor(
            batch["audio"],
            sampling_rate=16000,
            return_tensors="pt",
            return_attention_mask=True,
        )

        input_features = inputs.input_features
        attention_mask = inputs.attention_mask

        with torch.no_grad():
            generated_ids = model.generate(
                input_features=input_features,
                attention_mask=attention_mask,
            )

        batch_predictions = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )

        predictions.extend(
            normalizer(text) for text in batch_predictions
        )

        references.extend(
            normalizer(text) for text in batch["text"]
        )

    evaluation_time = time.time() - start_time

    return {
        "wer": jiwer.wer(references, predictions),
        "cer": jiwer.cer(references, predictions),
        "sec": evaluation_time,
    }


if __name__ == "__main__":
    model_name = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "openai/whisper-tiny"
    )

    processor = WhisperProcessor.from_pretrained(model_name)

    model = WhisperForConditionalGeneration.from_pretrained(
        model_name
    )

    model.generation_config.language = "en"
    model.generation_config.task = "transcribe"
    model.generation_config.max_length = 225

    results = evaluate(
        model=model,
        processor=processor,
        split="data/test",
        batch_size=8,
    )

    print(results)
