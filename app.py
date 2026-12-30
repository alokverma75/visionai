import base64
from io import BytesIO
import json
import time
import cv2
from openai import OpenAI
import pandas as pd
from PIL import Image
import streamlit as st

st.set_page_config(page_title="Security Video Analyzer", layout="wide")
st.title("🎬 AI Video Frame Analyzer")
st.caption("Powered by Quantium Labs")

# Connect to OpenRouter using your Streamlit Secret API key
api_key = st.secrets.get("OPENROUTER_API_KEY", "").strip()
if not api_key:
  st.error("Missing OPENROUTER_API_KEY in Streamlit Secrets.")
  st.stop()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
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
          "google/gemma-4-26b-a4b-it:free",
          "google/gemma-4-31b-it:free",
          "nvidia/nemotron-3.5-super-vl:free",
          "openrouter/free",
      ],
      help=(
          "Pick a specific model for consistent table output, or"
          " openrouter/free for automatic fallback."
      ),
  )


def encode_frame(frame_bgr):
  # Resize slightly to speed up upload and prevent 504 timeouts on free tiers
  image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
  image.thumbnail((800, 800))
  buffered = BytesIO()
  image.save(buffered, format="JPEG", quality=80)
  return base64.b64encode(buffered.getvalue()).decode("utf-8"), image


def parse_json_response(raw_text):
  cleaned = raw_text.strip()
  if "```" in cleaned:
    for part in cleaned.split("```"):
      part = part.strip()
      if part.startswith("json"):
        part = part[4:].strip()
      if part.startswith("{") and part.endswith("}"):
        cleaned = part
        break
  return json.loads(cleaned)


def analyze_frame_with_retry(b64_img, prompt, model_name, max_retries=3):
  last_error = "Unknown error"
  for attempt in range(max_retries):
    try:
      response = client.chat.completions.create(
          model=model_name,
          messages=[{
              "role": "user",
              "content": [
                  {"type": "text", "text": prompt},
                  {
                      "type": "image_url",
                      "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                  },
              ],
          }],
          max_tokens=300,
          timeout=30.0,
      )
      if not response or not getattr(response, "choices", None):
        raise ValueError("Empty response from provider")

      content = response.choices[0].message.content
      if not content or not content.strip():
        raise ValueError("Blank content returned by model")

      return parse_json_response(content)

    except Exception as e:
      last_error = str(e)
      if attempt < max_retries - 1:
        time.sleep(3 * (attempt + 1))

  raise RuntimeError(last_error)


col1, col2 = st.columns([1, 1.4])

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

    table_rows = []
    thumbnails = []

    prompt = (
        "Analyze this video frame carefully and respond ONLY with a valid JSON "
        "object using these exact keys:\n"
        '{"people": "...", "activity": "...", "objects": "...", '
        '"awards_trophies": "...", "readable_text": "...", "summary": "..."}\n'
        "Keep each value concise (1 short phrase or sentence). Do not include "
        "markdown fences or extra text."
    )

    for idx, sec in enumerate(timestamps):
      cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
      success, frame = cap.read()
      if not success:
        continue

      b64_img, pil_img = encode_frame(frame)
      thumbnails.append((sec, pil_img))

      try:
        data = analyze_frame_with_retry(b64_img, prompt, model_id)
        table_rows.append({
            "Time (s)": f"{sec}s",
            "Summary": data.get("summary", ""),
            "People Visible": data.get("people", ""),
            "What Is Happening": data.get("activity", ""),
            "Objects": data.get("objects", ""),
            "Awards / Trophies": data.get("awards_trophies", ""),
            "Readable Text": data.get("readable_text", ""),
        })
      except Exception as e:
        table_rows.append({
            "Time (s)": f"{sec}s",
            "Summary": f"⚠️ Error: {str(e)[:90]}",
            "People Visible": "-",
            "What Is Happening": "-",
            "Objects": "-",
            "Awards / Trophies": "-",
            "Readable Text": "-",
        })

      # Update progress and pause briefly to respect OpenRouter's 20 req/min free limit
      progress_bar.progress(
          (idx + 1) / len(timestamps),
          text=f"Processed {idx + 1} of {len(timestamps)} frames...",
      )
      if idx < len(timestamps) - 1:
        time.sleep(3.5)

    cap.release()
    progress_bar.empty()
    st.success("Analysis complete!")

    # Display interactive table
    df = pd.DataFrame(table_rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Collapsible frame preview strip
    with st.expander("🖼️ View Extracted Frame Thumbnails"):
      thumb_cols = st.columns(min(4, max(1, len(thumbnails))))
      for i, (t_sec, t_img) in enumerate(thumbnails):
        with thumb_cols[i % 4]:
          st.image(t_img, caption=f"{t_sec}s", use_container_width=True)

    # Download button for the CSV table
    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Table as CSV (Excel)",
        data=csv_data,
        file_name="video_summary.csv",
        mime="text/csv",
        use_container_width=True,
    )
