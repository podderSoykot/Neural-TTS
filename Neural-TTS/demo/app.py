import streamlit as st
from src.inference import InferenceTTS
import soundfile as sf
import tempfile
import numpy as np

st.title("🎤 Neural TTS Demo")
st.write("Enter text and generate speech using the toy Tacotron-like model.")

tts = InferenceTTS()

text = st.text_area("Input text", "Hello, this is a demo of Neural TTS.")

if st.button("Generate"):
    wav = tts.synthesize(text)

    # Save to temporary file for playback
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    sf.write(tmp_file.name, np.array(wav), 22050)
    st.audio(tmp_file.name)
