# Whisper Tiny STT Fine-Tuning

This project fine-tunes and evaluates `openai/whisper-tiny` on a subset of LibriSpeech.

## Dataset

The data script prepares:
- Training: 1,500 samples from LibriSpeech `train.100`
- Validation: 200 samples
- Test: 300 samples

Audio is resampled to 16 kHz and transcripts are converted to lowercase.

## Fine-tuning methods

- Full fine-tuning (FFT)
- LoRA
- IA3
- BitFit
- Prefix tuning

Some methods may not run with the installed library versions. See `reports/results.csv` for recorded results and statuses.

## Project files

- `src/data.py` — downloads and prepares the dataset
- `src/train.py` — fine-tunes Whisper using a selected method
- `src/eval.py` — evaluates a model using WER and CER
- `src/eval_lora.py` — evaluates the LoRA model
- `app.py` — Streamlit audio transcription app
- `reports/results.csv` — experiment results
- `reports/experiment_log.md` — experiment notes

## Run

Prepare the dataset:

```powershell
python src\data.py