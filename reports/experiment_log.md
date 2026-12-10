# STT Fine-Tuning Experiment Log

## Experiment 1 — Whisper Tiny + LoRA

### Baseline evaluation (before training)
- WER: 0.07917 (7.92%)
- CER: 0.03389 (3.39%)
- Evaluation time: 179.90 seconds

### Training configuration
- Base model: OpenAI Whisper Tiny
- Fine-tuning method: LoRA
- LoRA rank: 16
- LoRA alpha: 32
- LoRA dropout: 0.05
- Target modules: q_proj, v_proj
- Planned steps: 300
- Completed steps: 300
- Trainable parameters: 294,912
- Training runtime: 5,506 seconds (about 91.8 minutes)
- Final reported training loss: 0.7994

### Post-training evaluation
- WER: 0.095679 (9.57%)
- CER: 0.035417 (3.54%)
- Evaluation time: 193.75 seconds

### Comparison
- WER change: +0.016509 (+1.65 percentage points)
- CER change: +0.001527 (+0.15 percentage points)
- Conclusion: LoRA did not improve WER or CER on this test run. The higher test error, despite lower training loss, may indicate overfitting; this is not confirmed.

### Evaluation notes
- Transformers warned that both max_new_tokens (225) and max_length (448) were set; max_new_tokens took precedence.
- Transformers warned that an attention mask was not provided for batched generation because the pad token and EOS token are the same. Review the evaluation setup before treating the result as definitive.
- A ResourceTracker exception appeared after the evaluation metrics were printed.

## Experiment 2 — Whisper Tiny + IA3

### Training configuration
- Base model: OpenAI Whisper Tiny
- Fine-tuning method: IA3
- Target modules: k_proj, v_proj, fc2
- Feedforward module: fc2
- Planned steps: 300
- Completed steps: 300
- Trainable parameters: 21,504
- Training runtime: 5,003 seconds (about 83.4 minutes)
- Final reported training loss: 1.279

### Post-training evaluation
- WER: 0.088735 (8.87%)
- CER: 0.033259 (3.33%)
- Evaluation time: 163.36 seconds

### Comparison with baseline
- WER change: +0.009565 (+0.96 percentage points)
- CER change: -0.000631 (-0.06 percentage points)
- Conclusion: IA3 improved CER slightly but did not improve WER over the baseline. It performed better than LoRA on both metrics in this run.

### Evaluation notes
- Transformers warned that both max_new_tokens (225) and max_length (448) were set; max_new_tokens took precedence.
- Transformers warned that an attention mask was not provided for batched generation because the pad token and EOS token are the same.
- A ResourceTracker exception appeared after the evaluation metrics were printed.
