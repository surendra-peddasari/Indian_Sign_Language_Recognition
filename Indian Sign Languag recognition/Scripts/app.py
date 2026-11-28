import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from sign_model import SignRecognizer  # noqa: E402

CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
               (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

st.set_page_config(page_title="Hand-sign letter recognition", layout="wide")


@st.cache_resource(show_spinner="Loading models...")
def load_recognizer():
    return SignRecognizer(ROOT / "outputs")


def draw_skeleton(image, pts, size):
    """Draw the 21 hand keypoints on a copy of the photo (pts are in the coordinates of `size`)."""
    im = image.copy()
    d = ImageDraw.Draw(im)
    sx, sy = im.width / size[0], im.height / size[1]
    P = [(float(x) * sx, float(y) * sy) for x, y in pts]
    for a, b in CONNECTIONS:
        d.line([P[a], P[b]], fill=(0, 255, 0), width=max(2, im.width // 200))
    r = max(3, im.width // 150)
    for x, y in P:
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 0, 0))
    return im


rec = load_recognizer()

st.title("Hand-sign letter recognition")
st.write("Upload a photo or take one with your webcam. The app predicts which of 24 hand-sign letters "
         "(A to Y, without J and Z) is shown.")

source = st.radio("Input", ["Upload a photo", "Use the webcam"], horizontal=True)
if source == "Upload a photo":
    img_file = st.file_uploader("Photo of one hand", type=["jpg", "jpeg", "png", "webp"])
else:
    img_file = st.camera_input("Show a sign and take a photo")

with st.expander("Tips for a good photo"):
    st.markdown(
        "- Show **one hand**, completely inside the frame.\n"
        "- Plain background and even light work best.\n"
        "- Hold the sign the way the training photos do: one hand, fingers facing up or sideways, "
        "palm or back towards the camera.\n"
        "- Don't mirror or flip the photo: a flipped sign can look like a different letter."
    )

if img_file is not None:
    image = ImageOps.exif_transpose(Image.open(img_file)).convert("RGB")
    with st.spinner("Analysing..."):
        res = rec.predict(image)

    top5 = res["top5"]
    letter, conf = top5[0]
    kp = res["keypoint"]

    col_img, col_res = st.columns([3, 2])
    with col_img:
        show_skeleton = st.checkbox("Show detected hand keypoints", value=True,
                                    disabled=res["keypoints_xy"] is None)
        if show_skeleton and res["keypoints_xy"] is not None:
            st.image(draw_skeleton(image, res["keypoints_xy"], res["keypoints_size"]), use_container_width=True)
        else:
            st.image(image, use_container_width=True)

    with col_res:
        unsure = conf < 0.7 or (kp is not None and kp != letter)
        if unsure:
            st.markdown(f"### No confident match\nBest guess: **{letter}**")
        else:
            st.markdown(f"### Prediction: **{letter}**")        
        st.metric("Confidence (EfficientNet-B0)", f"{conf:.0%}")
        st.bar_chart(pd.DataFrame({"probability": [p for _, p in top5]}, index=[l for l, _ in top5]))

        if conf < 0.7:
            st.warning("Low confidence. Try a plainer background, better light, or move the hand fully into the frame.")
        if kp is None:
            st.info("No hand keypoints were found, so the second (keypoint) model could not check this result.")
        elif kp == letter:
            st.success(f"The keypoint model agrees: **{kp}**.")
        else:
            st.warning(f"The models disagree. The keypoint model says **{kp}**. Treat this result with caution.")

with st.expander("About the models and their limits"):
    st.markdown(
        "- **Main model:** EfficientNet-B0 (transfer learning), trained on 4,972 photos of 24 hand-sign letters. "
        "It scored 100% on the held-out test set (740 images).\n"
        "- **Second opinion:** MediaPipe hand keypoints with an SVM classifier (98.6% on the same test set). "
        "It sees only hand geometry, with no colour or background.\n"
        "- **Important limit:** the training and test photos come from the same capture sessions "
        "(same few people, backgrounds and cameras). Accuracy on new people, backgrounds and cameras "
        "has not been measured, and it may be lower.\n"
        "- J and Z are not included, because they involve motion.\n"
        "- This is a learning project, not an assistive-communication tool."
    )
