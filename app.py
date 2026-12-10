import io
import torch
import librosa
import streamlit as st
from peft import PeftModel
from transformers import WhisperProcessor, WhisperForConditionalGeneration

BASE_MODEL = "openai/whisper-tiny"
ADAPTER_PATH = "outputs/lora/final"
SAMPLE_RATE = 16000

st.set_page_config(page_title="Whisper Tiny + LoRA", page_icon="🎙️")
st.title("Whisper Tiny + LoRA")
st.write("Upload an audio file or record your voice, then transcribe it.")

@st.cache_resource
def load_model():
    processor = WhisperProcessor.from_pretrained(BASE_MODEL)
    base_model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL)
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()
    return processor, model

processor, model = load_model()

uploaded_audio = st.file_uploader(
    "Upload audio",
    type=["wav", "mp3", "flac", "ogg", "m4a"]
)

recorded_audio = st.audio_input("Or record using your microphone")

audio_file = recorded_audio if recorded_audio is not None else uploaded_audio

if audio_file is not None:
    st.audio(audio_file)

    if st.button("Transcribe"):
        with st.spinner("Transcribing audio..."):
            audio_bytes = audio_file.getvalue()
            audio, _ = librosa.load(
                io.BytesIO(audio_bytes),
                sr=SAMPLE_RATE,
                mono=True
            )

            inputs = processor.feature_extractor(
                audio,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt"
            ).input_features

            with torch.no_grad():
                predicted_ids = model.generate(
                    input_features=inputs,
                    language="en",
                    task="transcribe",
                    max_new_tokens=225
                )

            transcription = processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True
            )[0]

        st.subheader("Transcription")
        st.write(transcription)
