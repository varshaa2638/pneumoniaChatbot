import streamlit as st
from google import genai
import os
from dotenv import load_dotenv
from PIL import Image

# --- Streamlit Configuration ---
st.set_page_config(
    page_title="PneumoCare - personal pneumonia assistant",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Gemini Client Setup ---
@st.cache_resource
def setup_client():
    try:
        api_key = st.secrets["GOOGLE_API_KEY"]
    except (KeyError, FileNotFoundError):
        load_dotenv()
        api_key = os.getenv("GOOGLE_API_KEY")
    
    if not api_key:
        st.error("⚠️ GOOGLE_API_KEY not found. Add to Streamlit secrets or .env file.")
        st.stop()
    
    return genai.Client(api_key=api_key)

# --- Streaming Text Response ---
def get_text_response_streaming(client, user_input, placeholder):
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash", 
            contents=user_input
        )
        full_text = response.text
        displayed_text = ""
        import time
        for char in full_text:
            displayed_text += char
            placeholder.markdown(displayed_text + "▋")
            time.sleep(0.02)
        placeholder.markdown(full_text)
        return full_text
    except Exception as e:
        placeholder.error(f"Error: {str(e)}")
        return f"Error: {str(e)}"

# --- Streaming Chat Response ---
def chat_response_streaming(chat_session, user_message, placeholder):
    try:
        response = chat_session.send_message(message=user_message)
        full_text = response.text
        displayed_text = ""
        import time
        for char in full_text:
            displayed_text += char
            placeholder.markdown(f"**🤖 Bot:** {displayed_text}▋")
            time.sleep(0.02)
        placeholder.markdown(f"**🤖 Bot:** {full_text}")
        return full_text
    except Exception as e:
        placeholder.error(f"Error: {str(e)}")
        return f"Error: {str(e)}"

# --- Main App ---
def main():
    client = setup_client()
    st.title("PneumoCare - personal pneumonia assistant")
    st.markdown("---")

    # Initialize chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
        st.session_state.chat_session = None

    if st.session_state.chat_session is None:
        try:
            st.session_state.chat_session = client.chats.create(model='gemini-2.5-flash')
            st.success(" Chat session started!")
        except Exception as e:
            st.error(f" Error creating chat session: {e}")
            st.stop()

    # Sidebar for uploading X-ray
    st.sidebar.header("🩻 X-ray Upload (Optional)")
    uploaded_file = st.sidebar.file_uploader(
        "Upload Chest X-ray (PNG/JPG)",
        type=['png', 'jpg', 'jpeg']
    )

    detected_img_path = None
    if uploaded_file:
        # Save and display uploaded X-ray
        input_path = "uploaded_xray.jpg"
        with open(input_path, "wb") as f:
            f.write(uploaded_file.read())
        st.sidebar.image(input_path, caption="🩻 Uploaded X-ray", width=300)
        detected_img_path = input_path

        # Run YOLO detection if needed
        from ultralytics import YOLO
        model_path = r"E:\Multichatbot_streamlit-main\best.pt"
        try:
            model = YOLO(model_path)
        except Exception as e:
            st.error(f"❌ Failed to load YOLO model: {e}")
            st.stop()

        try:
            results = model(detected_img_path)
            detected_img_path = "detected_image.jpg"
            results[0].save(filename=detected_img_path)
            st.sidebar.image(detected_img_path, caption="📍 Detected Regions", width=300)
        except Exception as e:
            st.error(f"❌ YOLO detection failed: {e}")
            st.stop()

    # --- Chat + Image Analysis in Single Page ---
    user_message = st.text_area(
        "Ask anything (text or about uploaded X-ray):",
        placeholder="Type your message or question here...",
        height=100
    )

    if st.button("Send "):
        if user_message.strip():
            st.markdown(f"**You:** {user_message}")
            response_placeholder = st.empty()
            
            # If X-ray uploaded, include it in Gemini analysis
            if detected_img_path:
                try:
                    detected_image = Image.open(detected_img_path)
                    response = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=[user_message, detected_image]
                    )
                    bot_response = response.text
                except Exception as e:
                    bot_response = f"❌ Gemini error: {e}"
            else:
                # Normal chat without image
                bot_response = get_text_response_streaming(client, user_message, response_placeholder)
            
            st.markdown(f"**🤖 Bot:** {bot_response}")
            st.session_state.chat_history.append((user_message, bot_response))
        else:
            st.warning("⚠️ Please enter a message!")

if __name__ == "__main__":
    main()
