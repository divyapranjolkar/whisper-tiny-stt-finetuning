import time
import torch
import jiwer
from datasets import load_from_disk
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from transformers.models.whisper.english_normalizer import BasicTextNormalizer
from peft import PeftModel

BASE_MODEL = "openai/whisper-tiny"
ADAPTER_PATH = "outputs/lora/final"

def evaluate(model, proc, split="data/test", bs=8):
    norm = BasicTextNormalizer()
    ds = load_from_disk(split)
    model.eval()
    refs, hyps = [], []
    t0 = time.time()

    for i in range(0, len(ds), bs):
        batch = ds[i:i + bs]
        features = proc.feature_extractor(
            batch["audio"],
            sampling_rate=16000,
            return_tensors="pt"
        ).input_features

        with torch.no_grad():
            ids = model.generate(
                input_features=features,
                language="en",
                task="transcribe",
                max_new_tokens=225
            )

        hyps.extend(norm(t) for t in proc.batch_decode(ids, skip_special_tokens=True))
        refs.extend(norm(t) for t in batch["text"])

    return {
        "wer": jiwer.wer(refs, hyps),
        "cer": jiwer.cer(refs, hyps),
        "sec": time.time() - t0
    }

if __name__ == "__main__":
    proc = WhisperProcessor.from_pretrained(
        BASE_MODEL, language="english", task="transcribe"
    )
    base = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL)
    model = PeftModel.from_pretrained(base, ADAPTER_PATH)

    print("Evaluating Whisper Tiny + saved LoRA adapter...")
    print(evaluate(model, proc))
