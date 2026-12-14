
import streamlit as st
from PIL import Image
from pathlib import Path
from ultralytics import YOLO

# ==============================
# 1. PROJECT PATHS
# ==============================

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "baseline_best.pt"

# ==============================
# 2. PAGE CONFIGURATION
# ==============================

st.set_page_config(
    page_title="Fire & Smoke Detection",
    page_icon="🔥",
    layout="wide"
)

# ==============================
# 3. CUSTOM CSS
# ==============================

st.markdown("""
<style>
.stApp {
    background-color: #101820;
    color: white;
}

.main-title {
    font-size: 38px;
    font-weight: bold;
    color: #FF5733;
}

.subtitle {
    font-size: 16px;
    color: #B0BEC5;
}

div.stButton > button {
    background-color: #E64A19;
    color: white;
    border-radius: 10px;
    height: 45px;
    width: 100%;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ==============================
# 4. LOAD MODEL
# ==============================

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))

# ==============================
# 5. SIDEBAR
# ==============================

st.sidebar.title("🔥 Fire Detection")
st.sidebar.markdown("---")
st.sidebar.subheader("Project Information")
st.sidebar.write("Deep Learning Project")
st.sidebar.write("Fire & Smoke Detection")

st.sidebar.info(
    "AI-based system for detecting fire and smoke."
)

# ==============================
# 6. MAIN HEADER
# ==============================

st.markdown(
    '<div class="main-title">🔥 Fire & Smoke Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Based Fire and Smoke Detection System'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# ==============================
# 7. IMAGE UPLOAD
# ==============================

st.header("📤 Upload Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
    key="image_uploader"
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.success("Image uploaded successfully!")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(
            image,
            caption="Original Image",
            use_container_width=True
        )

    with col2:
        st.subheader("Detection Result")

        if st.button("🔥 Detect Fire & Smoke"):

            if not MODEL_PATH.exists():
                st.error(
                    "Trained model not found! "
                    "Please train the model first."
                )

            else:
                try:
                    with st.spinner("Loading model and detecting..."):

                        model = load_model()

                        results = model.predict(
                            source=image,
                            conf=0.25,
                            iou=0.45,
                            verbose=False
                        )

                        result = results[0]

                        # Convert BGR image to RGB
                        annotated_image = result.plot()[..., ::-1]

                    st.image(
                        annotated_image,
                        caption="Detection Result",
                        use_container_width=True
                    )

                    # ==============================
                    # 8. DETECTION INFORMATION
                    # ==============================

                    st.divider()
                    st.header("📊 Detection Information")

                    boxes = result.boxes

                    if boxes is not None and len(boxes) > 0:

                        names = result.names

                        detections = []

                        for box in boxes:
                            class_id = int(box.cls.item())
                            confidence = float(box.conf.item())
                            class_name = names[class_id]

                            detections.append({
                                "class": class_name,
                                "confidence": confidence
                            })

                        detected_classes = sorted({
                            item["class"] for item in detections
                        })

                        highest_confidence = max(
                            item["confidence"] for item in detections
                        )

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Detected Objects",
                            len(detections)
                        )

                        col2.metric(
                            "Classes",
                            ", ".join(detected_classes)
                        )

                        col3.metric(
                            "Highest Confidence",
                            f"{highest_confidence:.1%}"
                        )

                        st.subheader("Detection Details")

                        st.dataframe(
                            detections,
                            use_container_width=True
                        )

                    else:
                        st.info(
                            "No fire or smoke objects detected."
                        )

                except Exception as error:
                    st.error(f"Detection error: {error}")

# ==============================
# 9. FOOTER
# ==============================

st.divider()

st.caption(
    "Fire & Smoke Detection | "
    "Deep Learning Project | Member 7"
)
