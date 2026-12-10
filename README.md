# Whisper Tiny – Speech-to-Text Fine-Tuning

A hands-on Speech-to-Text (STT) fine-tuning project using **OpenAI Whisper Tiny** and the **LibriSpeech ASR dataset**. This project explores different fine-tuning techniques, compares their transcription performance, and demonstrates audio transcription through a Streamlit application.

## Project Objectives

- Understand and experiment with different fine-tuning approaches for speech recognition.
- Compare Parameter-Efficient Fine-Tuning (PEFT) with Full Fine-Tuning.
- Evaluate transcription quality using Word Error Rate (WER) and Character Error Rate (CER).
- Build a simple application to test speech transcription.

## Model and Dataset

**Base Model:** `openai/whisper-tiny`

**Dataset:** LibriSpeech ASR – Clean subset

| Split | Samples |
|-------|--------:|
| Training | 1,500 |
| Validation | 200 |
| Testing | 300 |

Audio is resampled to 16 kHz, and transcripts are converted to lowercase during preprocessing.

## Fine-Tuning Techniques Explored

| Technique | Description | Experiment status |
|-----------|-------------|-------------------|
| Full Fine-Tuning (FFT) | Updates all model parameters | Completed |
| LoRA | Uses low-rank trainable adapters | Completed |
| IA3 | Uses learned scaling vectors | Completed |
| BitFit | Fine-tunes bias parameters | Completed |
| Prefix Tuning | Adds trainable prefix representations | Failed – compatibility issue |
| Adapter Tuning | Adds trainable adapter modules | Unavailable in installed PEFT setup |
| QLoRA | Quantized parameter-efficient fine-tuning | Unavailable – no CUDA GPU |
| CPT | Continued pre-training | Not applicable to current experiment setup |
| DPO / ORPO / RLHF / GRPO | Preference- or reward-based optimization | Not applicable – required preference/reward data or setup unavailable |

## Experimental Results

The following results are taken from `reports/results.csv`.

| Method | WER | CER | Evaluation time (s) |
|--------|----:|----:|--------------------:|
| Baseline | 0.07917 | 0.03389 | 179.90 |
| LoRA | 0.095679 | 0.035417 | 193.75 |
| IA3 | 0.088735 | 0.033259 | 163.36 |
| BitFit | 0.080864 | 0.033950 | 180.06 |
| FFT | 0.081327 | 0.032540 | 163.73 |

**Observations:**

- The baseline achieved the lowest WER among the completed experiments.
- FFT achieved the lowest CER.
- IA3 slightly improved CER compared with the baseline.
- LoRA did not improve WER or CER in this experiment.

These results are specific to the dataset subset, configurations, and training steps used. They do not establish that one technique is universally better than another.

Evaluation times are the originally recorded experiment results. Standalone re-evaluation can produce different runtimes depending on system conditions. The IA3 adapter was separately re-evaluated after correcting the adapter-loading logic; its WER and CER matched the recorded results.

## Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face PEFT
- Hugging Face Datasets
- LibriSpeech
- Streamlit
- JiWER
- VS Code

## Project Structure

```text
stt_finetune/
│
├── app.py
├── requirements.txt
├── README.md
├── flow.md
├── .gitignore
│
├── src/
│   ├── data.py
│   ├── train.py
│   ├── eval.py
│   └── eval_lora.py
│
└── reports/
    ├── results.csv
    └── experiment_log.md
```

Generated datasets, model checkpoints, and the virtual environment are excluded from GitHub.

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/divyapranjolkar/whisper-tiny-stt-finetuning.git
cd whisper-tiny-stt-finetuning
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

### 1. Prepare the dataset

```powershell
python src/data.py
```

### 2. Run fine-tuning

Example using LoRA:

```powershell
python src/train.py lora
```

Other supported method arguments:

`fft`, `lora`, `ia3`, `bitfit`, `prefix`

### 3. Evaluate models

Evaluate the baseline model:

```powershell
python src/eval.py
```

Evaluate fine-tuned models and adapters:

```powershell
# LoRA adapter
python src/eval.py outputs/lora/final

# IA3 adapter
python src/eval.py outputs/ia3/final

# BitFit full model
python src/eval.py outputs/bitfit/final

# Full Fine-Tuning model
python src/eval.py outputs/fft/final
```

The evaluation script supports both PEFT adapters and full fine-tuned models.

- PEFT adapters such as LoRA and IA3 are detected through `adapter_config.json` and loaded with their corresponding base model.
- Full fine-tuned models such as BitFit and FFT are loaded directly.

Evaluation reports:

- Word Error Rate (WER)
- Character Error Rate (CER)
- Evaluation time in seconds

### 4. Launch the Streamlit application

```powershell
streamlit run app.py
```

The application accepts audio input and generates a transcription using the saved LoRA adapter.

## Hardware and Limitations

- Experiments were performed on a CPU-only local environment.
- The system used an Intel Core i5 12th Generation processor with 8 GB RAM.
- CUDA was unavailable.
- QLoRA could not be tested because CUDA was unavailable in this setup.
- Some techniques were incompatible with the installed library setup or required data that was not available.
- Experiments used a limited dataset subset and restricted training steps due to local hardware constraints.
- Results are based on a relatively small LibriSpeech subset and should not be treated as general benchmarks.

## Key Learnings

- Parameter-efficient fine-tuning does not automatically improve transcription accuracy.
- WER and CER provide complementary ways to evaluate speech recognition.
- Hardware constraints influence which fine-tuning techniques can be tested.
- Baseline evaluation is important for measuring actual improvements.
- Different fine-tuning methods involve trade-offs in trainable parameters, computation, and performance.
- Adapter-based models require the correct loading procedure during evaluation.

## Author

**Divya Pranjolkar**

GitHub: https://github.com/divyapranjolkar

---

*This project was developed as a practical exploration of speech recognition, model fine-tuning, and evaluation techniques.*
