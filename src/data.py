import io, soundfile as sf, librosa
from datasets import load_dataset, Audio, Dataset

def build(split, n, out):
    ds = load_dataset("openslr/librispeech_asr", "clean", split=split, streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    rows = []
    for ex in ds.take(n):
        wav, sr = sf.read(io.BytesIO(ex["audio"]["bytes"]))
        if sr != 16000:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        rows.append({"audio": wav.astype("float32"), "text": ex["text"].lower()})
    Dataset.from_list(rows).save_to_disk(out)

if __name__ == "__main__":
    build("train.100", 1500, "data/train")
    build("validation", 200, "data/val")
    build("test", 300, "data/test")