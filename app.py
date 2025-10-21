import streamlit as st
import os
from dotenv import load_dotenv
from PIL import Image
from ultralytics import YOLO
from google import genai
from gtts import gTTS
import pytesseract
import tempfile
import time
from streamlit_mic_recorder import speech_to_text
import fitz  # PyMuPDF for PDF processing

# -------------------------------
# 🔧 CONFIGURATION
# -------------------------------

# Load environment variables
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    st.error("❌ GOOGLE_API_KEY not found in .env")
    st.stop()

# Gemini client
client = genai.Client(api_key=API_KEY)

# Tesseract path (Windows)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Streamlit config
st.set_page_config(page_title="🩺 PneumoCare - Voice, X-ray, OCR & PDF Assistant", layout="wide")
st.title("🩺 PneumoCare - Pneumonia Assistant with Voice, X-ray, Handwriting & PDF")

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -------------------------------
# 🩻 SIDEBAR - X-RAY UPLOAD
# -------------------------------
st.sidebar.header("🩻 Upload Chest X-ray (Optional)")
uploaded_xray = st.sidebar.file_uploader("Upload Image (PNG/JPG)", type=['png', 'jpg', 'jpeg'])
detected_img_path = None

if uploaded_xray:
    xray_path = "uploaded_xray.jpg"
    with open(xray_path, "wb") as f:
        f.write(uploaded_xray.read())
    st.sidebar.image(xray_path, caption="🩻 Uploaded X-ray", width=300)
    detected_img_path = xray_path

    model_path = r'C:\Users\Shravya\OneDrive\Documents\major_finall\pneumoniaChatbot\best.pt'
    try:
        model = YOLO(model_path)
        results = model(detected_img_path)
        detected_img_path = "detected_image.jpg"
        results[0].save(filename=detected_img_path)
        st.sidebar.image(detected_img_path, caption="📍 Detected Regions", width=300)
    except Exception as e:
        st.sidebar.error(f"❌ YOLO detection failed: {e}")

# -------------------------------
# ✍ SIDEBAR - HANDWRITTEN OCR
# -------------------------------
st.sidebar.header("📝 Upload Handwritten Note/Report")
ocr_file = st.sidebar.file_uploader("Upload Handwriting Image (JPG/PNG)", type=["jpg", "jpeg", "png"])

ocr_text = ""
if ocr_file:
    ocr_image = Image.open(ocr_file)
    st.sidebar.image(ocr_image, caption="📜 Uploaded Handwriting", width=300)
    try:
        ocr_text = pytesseract.image_to_string(ocr_image)
        st.sidebar.success("✅ Handwriting recognized successfully!")
        st.sidebar.text_area("🧾 Extracted Text", ocr_text, height=150)
    except Exception as e:
        st.sidebar.error(f"❌ OCR Error: {e}")

# -------------------------------
# 📄 SIDEBAR - PDF UPLOAD & SUMMARY
# -------------------------------
st.sidebar.header("📄 Upload PDF for Summary")
uploaded_pdf = st.sidebar.file_uploader("Upload PDF", type=["pdf"])

pdf_summary = ""
if uploaded_pdf:
    pdf_path = "uploaded_doc.pdf"
    with open(pdf_path, "wb") as f:
        f.write(uploaded_pdf.read())

    # Extract text from PDF
    pdf_text = ""
    with fitz.open(pdf_path) as pdf_doc:
        for page in pdf_doc:
            pdf_text += page.get_text()

    st.sidebar.success("✅ PDF Uploaded & Extracted Successfully!")
    st.sidebar.text_area("📜 PDF Preview (first 1000 chars)", pdf_text[:1000], height=150)

    if st.sidebar.button("🧠 Summarize PDF"):
        try:
            summary_prompt = f"Summarize the following medical document in short, clear, medically relevant terms:\n\n{pdf_text}"
            summary_response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=summary_prompt
            )
            pdf_summary = summary_response.text
            st.subheader("🧾 PDF Summary")
            st.write(pdf_summary)

            # TTS for summary
            tts = gTTS(pdf_summary)
            tts_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
            tts.save(tts_file.name)
            st.audio(tts_file.name, format="audio/mp3", start_time=0)

        except Exception as e:
            st.error(f"❌ PDF summarization failed: {e}")

# -------------------------------
# 💬 MAIN CHAT DISPLAY
# -------------------------------
st.markdown("### 💬 Conversation")
for role, text in st.session_state.chat_history:
    if role == "You":
        st.markdown(f"🧑 You:** {text}")
    else:
        st.markdown(f"🤖 Bot:** {text}")

# -------------------------------
# 🎙 VOICE INPUT
# -------------------------------
st.markdown("### 🎤 Voice Input (Click mic and speak)")
speech_text = speech_to_text(
    language='en',
    start_prompt="🎙 Start Speaking",
    stop_prompt="🛑 Stop",
    just_once=True,
    key="mic_input"
)

user_message = None
if speech_text:
    st.success(f"🗣 You said: {speech_text}")
    st.session_state.chat_history.append(("You", speech_text))
    user_message = speech_text

# -------------------------------
# ⌨ TEXT INPUT (Fallback)
# -------------------------------
user_text_input = st.chat_input("Or type your question here...")
if user_text_input:
    st.session_state.chat_history.append(("You", user_text_input))
    user_message = user_text_input

# -------------------------------
# 🧠 PROCESS USER MESSAGE
# -------------------------------
if user_message or ocr_text or pdf_summary:
    final_input = user_message or ""
    if ocr_text:
        final_input += f"\n\nConsider this handwritten note:\n{ocr_text}"
    if pdf_summary:
        final_input += f"\n\nSummary of uploaded PDF:\n{pdf_summary}"

    response_placeholder = st.empty()
    context = "\n".join([f"{r}: {m}" for r, m in st.session_state.chat_history[-6:]])

    try:
        if detected_img_path:
            img = Image.open(detected_img_path)
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    f"Previous conversation:\n{context}\nUser: {final_input}\nRespond as a pneumonia assistant.",
                    img
                ]
            )
        else:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=f"Previous conversation:\n{context}\nUser: {final_input}\nRespond as a pneumonia assistant."
            )

        full_text = response.text

        # Typing animation effect
        displayed_text = ""
        for c in full_text:
            displayed_text += c
            response_placeholder.markdown(f"🤖 Bot:** {displayed_text}▋")
            time.sleep(0.02)
        response_placeholder.markdown(f"🤖 Bot:** {full_text}")

        st.session_state.chat_history.append(("Bot", full_text))

        # TTS for bot response
        tts = gTTS(full_text)
        tts_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tts.save(tts_file.name)
        st.audio(tts_file.name, format="audio/mp3", start_time=0)

    except Exception as e:
        st.error(f"❌ Error: {e}")
