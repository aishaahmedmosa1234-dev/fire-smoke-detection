
import streamlit as st
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Fire & Smoke Detection",
    page_icon="🔥",
    layout="wide"
)

# Main title
st.title("🔥 Fire & Smoke Detection")
st.subheader("AI-Based Fire and Smoke Detection System")

st.write(
    "Upload an image to check it using our "
    "Deep Learning detection model."
)

st.divider()

# Sidebar
st.sidebar.title("Project Information")
st.sidebar.write("Fire & Smoke Detection")
st.sidebar.write("Deep Learning Project")

st.sidebar.info(
    "Upload an image and prepare it for detection."
)

# Image upload
st.header("📤 Upload Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

    with col2:
        st.subheader("Detection Result")

        if st.button("🔍 Detect Fire & Smoke",
                     use_container_width=True):

            st.info(
                "Image uploaded successfully. "
                "Model integration is pending."
            )

            st.warning(
                "Detection will be available "
                "after connecting Member 6's inference module."
            )

else:
    st.info("Please upload an image to get started.")

st.divider()

st.caption(
    "Fire & Smoke Detection | Deep Learning Project"
)
