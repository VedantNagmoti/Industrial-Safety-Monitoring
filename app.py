import streamlit as st
from ultralytics import YOLO
import numpy as np
from PIL import Image
import time

st.set_page_config(page_title="Safety Monitoring System", layout="wide")

# ----------------------------
# Load Models
# ----------------------------
@st.cache_resource
def load_models():
    return {
        "ppe": {
            "baseline": YOLO("model/ppe_baseline.pt"),
            "proposed": YOLO("model/ppe_best.pt")
        },
        "fire": {
            "baseline": YOLO("model/fire_baseline.pt"),
            "proposed": YOLO("model/fire_best.pt")
        },
        "crowd": {
            "baseline": YOLO("model/yolov8n.pt"),
            "proposed": YOLO("model/yolov8s.pt")
        },
        "fall": {
            "baseline": YOLO("model/yolov8n-pose.pt"),
            "proposed": YOLO("model/yolov8n-pose.pt")  # same for now
        }
    }

models = load_models()

# ----------------------------
# Helper Function
# ----------------------------
def run_detection_ui(model, image, conf_threshold, model_name):
    st.subheader(model_name)

    start = time.time()
    results = model(image, conf=conf_threshold)
    end = time.time()

    annotated = results[0].plot()

    col1, col2 = st.columns(2)

    with col1:
        st.image(annotated, caption="Detection Output", use_column_width=True)

    with col2:
        st.metric("Inference Time (ms)", f"{(end - start)*1000:.2f}")

        st.subheader("Detections")
        boxes = results[0].boxes

        if boxes is not None:
            for i, box in enumerate(boxes):
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                label = model.names[cls_id]
                st.write(f"{i+1}. {label} - {conf:.2f}")
        else:
            st.write("No detections")

# ----------------------------
# Title
# ----------------------------
st.title("🏭 Industrial Safety Monitoring System")
st.markdown("Multi-feature system using **YOLO-based adaptive models**")

# ----------------------------
# Main Tabs
# ----------------------------
tab_ppe, tab_fire, tab_crowd, tab_fall = st.tabs([
    "🦺 PPE Detection",
    "🔥 Fire & Smoke Detection",
    "👥 Overcrowding Detection",
    "🤕 Fall Detection"
])

# ----------------------------
# PPE TAB
# ----------------------------
with tab_ppe:

    st.header("🦺 PPE Detection")

    subtab1, subtab2 = st.tabs(["🚀 Proposed Model", "📉 Baseline Model"])

    uploaded_file = st.file_uploader("Upload Image (PPE)", ["jpg", "png", "jpeg"], key="ppe")

    conf_threshold = st.slider("Confidence Threshold (PPE)", 0.1, 1.0, 0.4)

    if uploaded_file:
        image = np.array(Image.open(uploaded_file))
        st.image(image, caption="Input Image", use_column_width=True)

        with subtab1:
            run_detection_ui(models["ppe"]["proposed"], image, conf_threshold, "🚀 Proposed")

        with subtab2:
            run_detection_ui(models["ppe"]["baseline"], image, conf_threshold, "📉 Baseline")

# ----------------------------
# FIRE TAB
# ----------------------------
with tab_fire:

    st.header("🔥 Fire & Smoke Detection")

    subtab1, subtab2 = st.tabs(["🚀 Proposed Model", "📉 Baseline Model"])

    uploaded_file = st.file_uploader("Upload Image (Fire)", ["jpg", "png", "jpeg"], key="fire")

    conf_threshold = st.slider("Confidence Threshold (Fire)", 0.1, 1.0, 0.4)

    if uploaded_file:
        image = np.array(Image.open(uploaded_file))
        st.image(image, caption="Input Image", use_column_width=True)

        with subtab1:
            run_detection_ui(models["fire"]["proposed"], image, conf_threshold, "🚀 Proposed")

        with subtab2:
            run_detection_ui(models["fire"]["baseline"], image, conf_threshold, "📉 Baseline")

# ----------------------------
# CROWD TAB
# ----------------------------
with tab_crowd:

    st.header("👥 Overcrowding Detection")

    subtab1, subtab2 = st.tabs(["🚀 Proposed Model", "📉 Baseline Model"])

    uploaded_file = st.file_uploader("Upload Image (Crowd)", ["jpg", "png", "jpeg"], key="crowd")

    conf_threshold = st.slider("Confidence Threshold (Crowd)", 0.1, 1.0, 0.4)
    threshold_people = st.slider("Overcrowding Threshold", 1, 50, 10)

    if uploaded_file:
        image = np.array(Image.open(uploaded_file))
        st.image(image, caption="Input Image", use_column_width=True)

        for tab, model_type in zip([subtab1, subtab2], ["proposed", "baseline"]):
            with tab:
                model = models["crowd"][model_type]

                start = time.time()
                results = model(image, conf=conf_threshold)
                end = time.time()

                annotated = results[0].plot()
                boxes = results[0].boxes

                person_count = sum(
                    1 for box in boxes
                    if model.names[int(box.cls[0])] == "person"
                ) if boxes is not None else 0

                status = "⚠ Overcrowded" if person_count > threshold_people else "✅ Normal"

                col1, col2 = st.columns(2)

                with col1:
                    st.image(annotated, use_column_width=True)

                with col2:
                    st.metric("Inference Time (ms)", f"{(end-start)*1000:.2f}")
                    st.metric("People Count", person_count)
                    st.metric("Status", status)

# ----------------------------
# FALL TAB (NEW)
# ----------------------------
with tab_fall:

    st.header("🤕 Fall Detection")

    uploaded_file = st.file_uploader("Upload Image (Fall)", ["jpg", "png", "jpeg"], key="fall")

    conf_threshold = st.slider("Confidence Threshold (Fall)", 0.1, 1.0, 0.4)

    if uploaded_file:
        image = np.array(Image.open(uploaded_file))
        st.image(image, caption="Input Image", use_column_width=True)

        model = models["fall"]["proposed"]

        start = time.time()
        results = model(image, conf=conf_threshold)
        end = time.time()

        annotated = results[0].plot()

        # ----------------------------
        # FALL LOGIC
        # ----------------------------
        status = "No Person Detected"

        if results[0].keypoints is not None:
            keypoints = results[0].keypoints.xy

            if keypoints is not None and len(keypoints) > 0:
                y_vals = [kp[1] for kp in keypoints[0] if kp[1] > 0]

                if len(y_vals) >= 6:
                    height = max(y_vals) - min(y_vals)

                    # threshold for lying vs standing
                    if height < 10:   # adjustable
                        status = "⚠ Fall Detected"
                    else:
                        status = "✅ Normal"

        col1, col2 = st.columns(2)

        with col1:
            st.image(annotated, caption="Pose Output", use_column_width=True)

        with col2:
            st.metric("Inference Time (ms)", f"{(end-start)*1000:.2f}")
            st.metric("Fall Status", status)