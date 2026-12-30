import base64
from io import BytesIO
import time
import cv2
from openai import OpenAI
from PIL import Image
import streamlit as st

st.set_page_config(page_title="Security Video Analyzer", layout="wide")
st.title("🎬 AI Video Frame Analyzer")
st.caption("Powered by Quantium Labs")

# Connect to OpenRouter using your Streamlit Secret API key
client = OpenAI(
    base_url="https://openrouter.ai",
    api_key=st.secrets["OPENROUTER_API_KEY"],
)

# Sidebar settings for clean client demos
with st.sidebar:
  st.header("Demo Settings")
  interval_sec = st.number_input(
      "Analyze every (seconds)", min_value=5, max_value=120, value=30, step=5
  )
  model_id = st.selectbox(
      "Vision Model (Free Tier)",
      [
          "qwen/qwen-2.5-vl-72b-instruct:free",
          "qwen/qwen3-235b-a22b-vl:free",
          "openrouter/free",
      ],
      help=(
          "Switch to openrouter/free if a specific free endpoint is"
          " temporarily busy."
      ),
  )


def encode_frame(frame_bgr):
  # Resize slightly to speed up upload and stay well within token limits
  image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
  image.thumbnail((1024, 1024))
  buffered = BytesIO()
  image.save(buffered, format="JPEG", quality=85)
  return base64.b64encode(buffered.getvalue()).decode("utf-8"), image


col1, col2 = st.columns([1, 1.2])

with col1:
  uploaded_video = st.file_uploader(
      "Upload a video file", type=["mp4", "mov", "avi"]
  )
  if uploaded_video:
    with open("temp_video.mp4", "wb") as f:
      f.write(uploaded_video.read())
    st.video("temp_video.mp4")

with col2:
  if uploaded_video and st.button(
      "🚀 Start Video Analysis", type="primary", use_container_width=True
  ):
    cap = cv2.VideoCapture("temp_video.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = int(frame_count / fps) if fps > 0 else 0

    timestamps = list(range(0, max(1, duration), int(interval_sec)))
    progress_bar = st.progress(0, text="Extracting and analyzing frames...")

    full_report = [f"VIDEO ANALYSIS REPORT\n{'='*50}\n"]

    for idx, sec in enumerate(timestamps):
      cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
      success, frame = cap.read()
      if not success:
        continue

      b64_img, pil_img = encode_frame(frame)

      try:
        response = client.chat.completions.create(
            model=model_id,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Describe this frame clearly. Include:\n"
                            "1. People visible\n"
                            "2. What is happening\n"
                            "3. Objects visible\n"
                            "4. Any awards or trophies\n"
                            "5. Any readable text\n"
                            "6. One sentence summary"
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64_img}"
                        },
                    },
                ],
            }],
            max_tokens=250,
        )
        analysis = response.choices[0].message.content
      except Exception as e:
        analysis = f"⚠️ API Rate Limit or Error at {sec}s: {str(e)}"

      # Display each frame result neatly in the UI
      with st.expander(f"⏱️ Timestamp: {sec}s", expanded=(idx == 0)):
        st.image(pil_img, width=280)
        st.markdown(analysis)

      full_report.append(f"\nTIME: {sec} seconds\n{'-'*30}\n{analysis}\n")

      # Update progress and pause briefly to respect OpenRouter's 20 req/min free limit
      progress_bar.progress(
          (idx + 1) / len(timestamps),
          text=f"Processed {idx + 1} of {len(timestamps)} frames...",
      )
      if idx < len(timestamps) - 1:
        time.sleep(3.2)

    cap.release()
    progress_bar.empty()
    st.success("Analysis complete!")

    # Download button for the text report
    report_text = "\n".join(full_report)
    st.download_button(
        label="📥 Download Full Report (.txt)",
        data=report_text,
        file_name="video_summary.txt",
        mime="text/plain",
        use_container_width=True,
    )