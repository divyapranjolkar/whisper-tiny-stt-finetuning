# Project Flow

1. Prepare the LibriSpeech train, validation, and test splits with `src/data.py`.
2. Fine-tune `openai/whisper-tiny` using a method in `src/train.py`.
3. Evaluate using `src/eval.py`; results are recorded in `reports/results.csv`.
4. Run `streamlit run app.py` to transcribe audio using the saved LoRA adapter.
