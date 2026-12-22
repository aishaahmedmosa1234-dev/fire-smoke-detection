
import streamlit as st
from PIL import Image
from pathlib import Path
import subprocess
import sys
import pandas as pd
import io

from inference import load_model, predict
from detection_utils import (
    extract_detections,
    get_detection_summary
)


# ==================================================
# 1. PROJECT PATHS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

VALIDATION_SCRIPT = ROOT / "scripts" / "dataset_validation.py"
FIGURES_DIR = ROOT / "report" / "figures"


# ==================================================
# 2. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Fire & Smoke Detection",
    page_icon="🔥",
    layout="wide"
)


# ==================================================
# 3. SESSION STATE
# ==================================================

# Keep detection results when navigating between pages.

if "original_image" not in st.session_state:
    st.session_state.original_image = None

if "uploaded_image_bytes" not in st.session_state:
    st.session_state.uploaded_image_bytes = None

if "annotated_image" not in st.session_state:
    st.session_state.annotated_image = None

if "detections" not in st.session_state:
    st.session_state.detections = []

if "detection_completed" not in st.session_state:
    st.session_state.detection_completed = False


# ==================================================
# 4. CUSTOM CSS
# ==================================================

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


# ==================================================
# 5. SIDEBAR
# ==================================================

st.sidebar.title("🔥 Fire Detection")

st.sidebar.markdown("---")

st.sidebar.subheader("Project Information")

st.sidebar.write("Deep Learning Project")
st.sidebar.write("Fire & Smoke Detection")

st.sidebar.markdown("---")

st.sidebar.info(
    "AI-based system for detecting fire and smoke "
    "using Deep Learning."
)


# ==================================================
# 6. MAIN HEADER
# ==================================================

st.markdown(
    '<div class="main-title">'
    '🔥 Fire & Smoke Detection'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Based Fire and Smoke Detection System'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==================================================
# 7. NAVIGATION
# ==================================================

st.sidebar.subheader("Navigation")

page = st.sidebar.radio(
    "Choose a function:",
    [
        "Fire & Smoke Detection",
        "Dataset Validation"
    ]
)


# ==================================================
# 8. FIRE & SMOKE DETECTION
# ==================================================

if page == "Fire & Smoke Detection":

    st.header("📤 Upload Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        key="image_uploader"
    )

    # Check whether the user uploaded a new image.
    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        if image_bytes != st.session_state.uploaded_image_bytes:

            image = Image.open(
                io.BytesIO(image_bytes)
            ).convert("RGB")

            st.session_state.original_image = image
            st.session_state.uploaded_image_bytes = image_bytes

            # Clear old detection results for the new image.
            st.session_state.annotated_image = None
            st.session_state.detections = []
            st.session_state.detection_completed = False

    # Display the current or previously saved image.
    if st.session_state.original_image is not None:

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")

            st.image(
                st.session_state.original_image,
                caption="Original Image",
                use_container_width=True
            )

        with col2:
            st.subheader("Detection Result")

            if st.button("🔥 Detect Fire & Smoke"):

                try:
                    with st.spinner(
                        "Loading model and detecting..."
                    ):

                        model = load_model()

                        result = predict(
                            model,
                            st.session_state.original_image,
                            conf=0.25,
                            iou=0.45
                        )

                        # Save results in session state.
                        st.session_state.annotated_image = (
                            result.plot()[..., ::-1]
                        )

                        st.session_state.detections = (
                            extract_detections(result)
                        )

                        st.session_state.detection_completed = True

                except Exception as error:
                    st.error(f"Detection error: {error}")

            # Display saved detection result.
            if st.session_state.annotated_image is not None:

                st.image(
                    st.session_state.annotated_image,
                    caption="Detection Result",
                    use_container_width=True
                )

        # Display saved detection information.
        if st.session_state.detection_completed:

            st.divider()

            st.header("📊 Detection Information")

            detections = st.session_state.detections

            if detections:

                summary = get_detection_summary(detections)

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Detected Objects",
                    summary["total"]
                )

                col2.metric(
                    "Detected Classes",
                    ", ".join(summary["classes"])
                )

                col3.metric(
                    "Highest Confidence",
                    f'{summary["highest_confidence"]:.2f}%'
                )

                st.subheader("Detection Details")

                st.dataframe(
                    pd.DataFrame(detections),
                    use_container_width=True
                )

            else:
                st.info(
                    "No fire or smoke objects detected."
                )

        # Option to clear the saved image and results.
        if st.button("🗑️ Clear Image and Results"):

            st.session_state.original_image = None
            st.session_state.uploaded_image_bytes = None
            st.session_state.annotated_image = None
            st.session_state.detections = []
            st.session_state.detection_completed = False

            st.rerun()

    else:
        st.info(
            "Please upload an image to start detection."
        )


# ==================================================
# 9. DATASET VALIDATION
# ==================================================

elif page == "Dataset Validation":

    st.header("🔍 Dataset Validation")

    st.write(
        "Validate dataset images and labels, "
        "detect corrupted images, missing files, "
        "invalid labels and duplicate images."
    )

    st.divider()

    st.subheader("Validation Process")

    st.write(
        "Click the button below to start checking "
        "the dataset."
    )

    if st.button("🚀 Run Dataset Validation"):

        if not VALIDATION_SCRIPT.exists():

            st.error(
                "dataset_validation.py was not found "
                "inside the scripts folder."
            )

        else:

            try:
                with st.spinner(
                    "Validating dataset... Please wait."
                ):

                    process = subprocess.run(
                        [
                            sys.executable,
                            str(VALIDATION_SCRIPT)
                        ],
                        cwd=str(ROOT),
                        capture_output=True,
                        text=True,
                        timeout=600
                    )

                if process.returncode == 0:

                    st.success(
                        "Dataset validation completed successfully!"
                    )

                    st.subheader("Validation Report")

                    if process.stdout:
                        st.code(
                            process.stdout,
                            language="text"
                        )

                    if process.stderr:
                        st.warning(
                            "Additional messages:"
                        )

                        st.code(
                            process.stderr,
                            language="text"
                        )

                    # DISPLAY CSV REPORTS

                    st.divider()

                    st.subheader("📋 Validation Reports")

                    issues_file = (
                        FIGURES_DIR / "validation_issues.csv"
                    )

                    duplicates_file = (
                        FIGURES_DIR / "duplicate_images.csv"
                    )

                    if issues_file.exists():

                        st.write("Validation Issues")

                        issues_df = pd.read_csv(
                            issues_file
                        )

                        st.dataframe(
                            issues_df,
                            use_container_width=True
                        )

                        with open(issues_file, "rb") as file:
                            st.download_button(
                                "Download Validation Issues",
                                data=file,
                                file_name="validation_issues.csv",
                                mime="text/csv"
                            )

                    if duplicates_file.exists():

                        st.write("Duplicate Images")

                        duplicates_df = pd.read_csv(
                            duplicates_file
                        )

                        st.dataframe(
                            duplicates_df,
                            use_container_width=True
                        )

                        with open(duplicates_file, "rb") as file:
                            st.download_button(
                                "Download Duplicate Report",
                                data=file,
                                file_name="duplicate_images.csv",
                                mime="text/csv"
                            )

                    # DISPLAY GENERATED FIGURES

                    st.divider()

                    st.subheader("🖼️ Dataset Samples")

                    for cls in (0, 1):

                        figure = (
                            FIGURES_DIR /
                            f"samples_only_class_{cls}.png"
                        )

                        if figure.exists():
                            st.image(
                                str(figure),
                                caption=f"Class {cls} Samples",
                                use_container_width=True
                            )

                else:
                    st.error(
                        "Dataset validation failed."
                    )

                    st.code(
                        process.stderr,
                        language="text"
                    )

                    if process.stdout:
                        st.text(process.stdout)

            except subprocess.TimeoutExpired:
                st.error(
                    "Dataset validation took too long."
                )

            except Exception as error:
                st.error(
                    f"Validation error: {error}"
                )


# ==================================================
# 10. FOOTER
# ==================================================

st.divider()

st.caption(
    "Fire & Smoke Detection | "
    "Deep Learning Project | Member 7"
)
