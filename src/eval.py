import sys, time, torch, jiwer
from datasets import load_from_disk
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from transformers.models.whisper.english_normalizer import BasicTextNormalizer

def evaluate(model, proc, split="data/test", bs=8):
    norm = BasicTextNormalizer()
    ds = load_from_disk(split)
    model.eval(); refs, hyps = [], []
    t0 = time.time()
    for i in range(0, len(ds), bs):
        b = ds[i:i+bs]
        f = proc.feature_extractor(b["audio"], sampling_rate=16000, return_tensors="pt").input_features
        with torch.no_grad():
            ids = model.generate(input_features=f, language="en", task="transcribe", max_new_tokens=225)
        hyps += [norm(t) for t in proc.batch_decode(ids, skip_special_tokens=True)]
        refs += [norm(t) for t in b["text"]]
    return {"wer": jiwer.wer(refs, hyps), "cer": jiwer.cer(refs, hyps), "sec": time.time() - t0}

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "openai/whisper-tiny"
    proc = WhisperProcessor.from_pretrained(name)
    model = WhisperForConditionalGeneration.from_pretrained(name)
    print(evaluate(model, proc))
    