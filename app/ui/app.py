import sys
import os

# go to project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))



import streamlit as st
from PIL import Image
import tempfile

from app.pipeline.pipeline import VisionLLMPipeline

st.title("Vision LLM Agent")
st.write("Upload an image to analyze scene and risk")

pipeline = VisionLLMPipeline()

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # show image
    image = Image.open(uploaded_file)
    st.image(image, width=500)

    # save temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
      tmp.write(uploaded_file.getbuffer())
      temp_path = tmp.name

    st.write("Analyzing...")

    result = pipeline.run(temp_path)

    # display results
    st.subheader("Vision Output")
    st.json(result["vision"])

    st.subheader("Scene")
    st.json(result["scene"])

    st.subheader("Decision")
    st.json(result["decision"])