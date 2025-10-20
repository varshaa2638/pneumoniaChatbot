import streamlit as st
import os
from dotenv import load_dotenv
from PIL import Image
from ultralytics import YOLO
from google import genai
from gtts import gTTS
import tempfile
import time
from streamlit_mic_recorder import speech_to_text

# --- Load API Key ---
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    st.error("❌ GOOGLE_API_KEY not found in .env")
    st.stop()

client = genai.Client(api_key=API_KEY)

# --- Streamlit config ---
st.set_page_config(page_title="🩺 PneumoCare Voice Chat", layout="wide")
st.title("🩺 PneumoCare - Voice & Text Pneumonia Assistant")

# --- Chat History ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- Sidebar: Upload X-ray ---
st.sidebar.header("🩻 Upload Chest X-ray (Optional)")
uploaded_file = st.sidebar.file_uploader("PNG/JPG", type=['png','jpg','jpeg'])
detected_img_path = None
if uploaded_file:
    input_path = "uploaded_xray.jpg"
    with open(input_path, "wb") as f:
        f.write(uploaded_file.read())
    st.sidebar.image(input_path, caption="🩻 Uploaded X-ray", width=300)
    detected_img_path = input_path

    model_path = r'C:\Users\Shravya\OneDrive\Documents\major_finall\pneumoniaChatbot\best.pt'

    try:
        model = YOLO(model_path)
        results = model(detected_img_path)
        detected_img_path = "detected_image.jpg"
        results[0].save(filename=detected_img_path)
        st.sidebar.image(detected_img_path, caption="📍 Detected Regions", width=300)
    except Exception as e:
        st.sidebar.error(f"❌ YOLO detection failed: {e}")

# --- Display Conversation ---
st.markdown("### 💬 Conversation")
for role, text in st.session_state.chat_history:
    if role == "You":
        st.markdown(f"🧑 You:** {text}")
    else:
        st.markdown(f"🤖 Bot:** {text}")

# --- Voice Input via streamlit-mic-recorder ---
st.markdown("### 🎙 Voice Input (Click mic and speak)")
speech_text = speech_to_text(language='en', start_prompt="🎤 Start speaking", stop_prompt="🛑 Stop", just_once=True, key="mic_input")

if speech_text:
    st.success(f"🗣 You said: {speech_text}")
    st.session_state.chat_history.append(("You", speech_text))
    user_message = speech_text
else:
    user_message = None

# --- Text Input fallback ---
user_text_input = st.chat_input("Or type your question here:")

if user_text_input:
    st.session_state.chat_history.append(("You", user_text_input))
    user_message = user_text_input

# --- Send message to Gemini ---
if user_message:
    response_placeholder = st.empty()
    context = "\n".join([f"{r}: {m}" for r,m in st.session_state.chat_history[-6:]])
    try:
        if detected_img_path:
            img = Image.open(detected_img_path)
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[f"Previous conversation:\n{context}\nUser: {user_message}\nAnswer as pneumonia assistant.", img]
            )
        else:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=f"Previous conversation:\n{context}\nUser: {user_message}\nAnswer as pneumonia assistant."
            )

        full_text = response.text
        displayed_text = ""
        for c in full_text:
            displayed_text += c
            response_placeholder.markdown(f"🤖 Bot:** {displayed_text}▋")
            time.sleep(0.02)
        response_placeholder.markdown(f"🤖 Bot:** {full_text}")
        st.session_state.chat_history.append(("Bot", full_text))

        # --- TTS ---
        tts = gTTS(full_text)
        tts_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tts.save(tts_file.name)
        st.audio(tts_file.name, format="audio/mp3", start_time=0)

    except Exception as e:
        st.error(f"❌ Error: {e}")