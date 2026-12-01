
import streamlit as st
import cv2
import tempfile
import os
import time
import torch
import numpy as np

from detector import TrafficDetector


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Traffic Intelligence",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 Traffic Intelligence System")

st.caption(
    "YOLO Vehicle and Pedestrian Detection "
    "with ByteTrack Multi-Object Tracking"
)


# ==================================================
# 2. LOAD DETECTION MODEL
# ==================================================

@st.cache_resource
def load_detector():
    return TrafficDetector()


with st.spinner("Loading YOLO detection model..."):
    detector = load_detector()


# ==================================================
# 3. SIDEBAR SETTINGS
# ==================================================

st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.20,
    step=0.05
)

detector.update_confidence(confidence)

st.sidebar.success("Detection engine ready")

if torch.cuda.is_available():
    st.sidebar.success(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )
else:
    st.sidebar.warning("Running on CPU")


mode = st.sidebar.selectbox(
    "Select Detection Mode",
    [
        "Image Detection",
        "Video Detection"
    ]
)


# ==================================================
# 4. IMAGE DETECTION
# ==================================================

if mode == "Image Detection":

    st.header("📷 Image Detection")

    uploaded_image = st.file_uploader(
        "Upload a traffic image",
        type=["jpg", "jpeg", "png"],
        key="image_upload"
    )

    if uploaded_image:

        image_bytes = uploaded_image.getvalue()

        image = cv2.imdecode(
            np.frombuffer(image_bytes, np.uint8),
            cv2.IMREAD_COLOR
        )

        if image is None:

            st.error("Unable to read uploaded image.")

        else:

            if st.button(
                "Run Detection",
                type="primary"
            ):

                start = time.perf_counter()

                with st.spinner(
                    "Detecting vehicles and pedestrians..."
                ):

                    annotated, counts, detections = (
                        detector.process_frame(image)
                    )

                elapsed = time.perf_counter() - start

                left, right = st.columns(2)

                with left:

                    st.subheader("Original Image")

                    st.image(
                        cv2.cvtColor(
                            image,
                            cv2.COLOR_BGR2RGB
                        ),
                        width="stretch"
                    )

                with right:

                    st.subheader("Detection Results")

                    st.image(
                        cv2.cvtColor(
                            annotated,
                            cv2.COLOR_BGR2RGB
                        ),
                        width="stretch"
                    )

                # Detection analytics
                st.subheader("📊 Detection Analytics")

                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "Pedestrians",
                    counts["pedestrians"]
                )

                c2.metric(
                    "Vehicles",
                    counts["vehicles"]
                )

                c3.metric(
                    "Total Objects",
                    counts["total"]
                )

                c4.metric(
                    "Processing Time",
                    f"{elapsed:.3f}s"
                )

                # Detection details
                st.subheader("Object Breakdown")

                if detections:

                    for index, detection in enumerate(
                        detections,
                        start=1
                    ):

                        st.write(
                            f"{index}. "
                            f"{detection['object']} - "
                            f"{detection['confidence']:.1%}"
                        )

                else:

                    st.info(
                        "No vehicles or pedestrians detected."
                    )

                # Download image
                success, encoded = cv2.imencode(
                    ".jpg",
                    annotated
                )

                if success:

                    st.download_button(
                        "⬇️ Download Annotated Image",
                        data=encoded.tobytes(),
                        file_name="traffic_detection.jpg",
                        mime="image/jpeg"
                    )


# ==================================================
# 5. VIDEO DETECTION WITH BYTETRACK
# ==================================================

elif mode == "Video Detection":

    st.header("🎥 Video Detection & Object Tracking")

    st.caption(
        "YOLO detection combined with ByteTrack "
        "for persistent object tracking."
    )

    uploaded_video = st.file_uploader(
        "Upload a traffic video",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_upload"
    )

    if uploaded_video:

        if st.button(
            "Process Video with ByteTrack",
            type="primary"
        ):

            input_path = None
            output_path = None

            cap = None
            writer = None

            try:

                # ----------------------------------
                # SAVE INPUT VIDEO
                # ----------------------------------

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp_input:

                    temp_input.write(
                        uploaded_video.getvalue()
                    )

                    input_path = temp_input.name

                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():

                    raise RuntimeError(
                        "Unable to open uploaded video."
                    )

                fps = cap.get(
                    cv2.CAP_PROP_FPS
                )

                width = int(
                    cap.get(
                        cv2.CAP_PROP_FRAME_WIDTH
                    )
                )

                height = int(
                    cap.get(
                        cv2.CAP_PROP_FRAME_HEIGHT
                    )
                )

                total_frames = int(
                    cap.get(
                        cv2.CAP_PROP_FRAME_COUNT
                    )
                )

                if fps <= 0:
                    fps = 25.0

                if width <= 0 or height <= 0:

                    raise RuntimeError(
                        "Invalid video dimensions."
                    )

                # ----------------------------------
                # CREATE OUTPUT VIDEO
                # ----------------------------------

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp_output:

                    output_path = temp_output.name

                writer = cv2.VideoWriter(
                    output_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height)
                )

                if not writer.isOpened():

                    raise RuntimeError(
                        "Unable to create output video."
                    )

                # ----------------------------------
                # RESET TRACKER
                # ----------------------------------

                st.info(
                    "Initialising YOLO and ByteTrack..."
                )

                detector.reset_tracker()

                unique_pedestrian_ids = set()
                unique_vehicle_ids = set()

                totals = {
                    "pedestrians": 0,
                    "vehicles": 0,
                    "frames": 0
                }

                # ----------------------------------
                # PROCESSING INTERFACE
                # ----------------------------------

                st.subheader("Video Processing")

                progress = st.progress(0)

                status = st.empty()

                preview = st.empty()

                start_time = time.perf_counter()

                # ----------------------------------
                # PROCESS VIDEO FRAMES
                # ----------------------------------

                while True:

                    ret, frame = cap.read()

                    if not ret:
                        break

                    annotated, counts, detections = (
                        detector.process_tracking_frame(frame)
                    )

                    writer.write(annotated)

                    # Detection event counts
                    totals["pedestrians"] += (
                        counts["pedestrians"]
                    )

                    totals["vehicles"] += (
                        counts["vehicles"]
                    )

                    totals["frames"] += 1

                    # Collect unique tracking IDs
                    for detection in detections:

                        track_id = detection.get(
                            "track_id"
                        )

                        if track_id is None:
                            continue

                        if detection["object"] == "Pedestrian":

                            unique_pedestrian_ids.add(
                                track_id
                            )

                        else:

                            unique_vehicle_ids.add(
                                track_id
                            )

                    # Progress
                    if total_frames > 0:

                        progress.progress(
                            min(
                                totals["frames"] / total_frames,
                                1.0
                            )
                        )

                    # Live preview every 10 frames
                    if totals["frames"] % 10 == 0:

                        status.write(
                            f"Frames: {totals['frames']} / "
                            f"{total_frames} | "
                            f"Pedestrians: "
                            f"{len(unique_pedestrian_ids)} | "
                            f"Vehicles: "
                            f"{len(unique_vehicle_ids)}"
                        )

                        preview.image(
                            cv2.cvtColor(
                                annotated,
                                cv2.COLOR_BGR2RGB
                            ),
                            caption="YOLO + ByteTrack Preview",
                            width="stretch"
                        )

                # ----------------------------------
                # RELEASE VIDEO RESOURCES
                # ----------------------------------

                cap.release()
                cap = None

                writer.release()
                writer = None

                elapsed = (
                    time.perf_counter() - start_time
                )

                if totals["frames"] == 0:

                    raise RuntimeError(
                        "No frames were processed."
                    )

                processing_fps = (
                    totals["frames"] / elapsed
                    if elapsed > 0 else 0
                )

                # Read video before deleting temporary file
                with open(output_path, "rb") as video_file:

                    output_video = video_file.read()

                progress.progress(1.0)

                status.success(
                    "Video processing completed successfully!"
                )

                # ==================================
                # VIDEO ANALYTICS
                # ==================================

                st.divider()

                st.subheader("📊 Video Detection Analytics")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Frames Processed",
                    totals["frames"]
                )

                col2.metric(
                    "Processing FPS",
                    f"{processing_fps:.2f}"
                )

                col3.metric(
                    "Processing Time",
                    f"{elapsed:.2f}s"
                )

                # ==================================
                # UNIQUE TRACKED OBJECTS
                # ==================================

                st.subheader("🚶 Unique Tracked Objects")

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Unique Pedestrians",
                    len(unique_pedestrian_ids)
                )

                c2.metric(
                    "Unique Vehicles",
                    len(unique_vehicle_ids)
                )

                total_unique = (
                    len(unique_pedestrian_ids)
                    + len(unique_vehicle_ids)
                )

                c3.metric(
                    "Total Tracking IDs",
                    total_unique
                )

                # ==================================
                # DETECTION EVENTS
                # ==================================

                st.subheader(
                    "Detection Events Across Frames"
                )

                d1, d2, d3 = st.columns(3)

                d1.metric(
                    "Pedestrian Events",
                    totals["pedestrians"]
                )

                d2.metric(
                    "Vehicle Events",
                    totals["vehicles"]
                )

                d3.metric(
                    "Total Events",
                    (
                        totals["pedestrians"]
                        + totals["vehicles"]
                    )
                )

                st.info(
                    "Detection events count objects in every frame. "
                    "Unique tracked objects count distinct ByteTrack "
                    "IDs observed throughout the video. Tracking IDs "
                    "may switch or be lost during occlusion."
                )

                # ==================================
                # TRACKING ID SUMMARY
                # ==================================

                st.subheader("Tracking ID Summary")

                pedestrian_ids_text = ", ".join(
                    str(track_id)
                    for track_id in sorted(
                        unique_pedestrian_ids
                    )
                )

                vehicle_ids_text = ", ".join(
                    str(track_id)
                    for track_id in sorted(
                        unique_vehicle_ids
                    )
                )

                st.markdown("**Pedestrian Tracking IDs**")

                st.text(
                    pedestrian_ids_text
                    if pedestrian_ids_text
                    else "No pedestrian IDs found"
                )

                st.markdown("**Vehicle Tracking IDs**")

                st.text(
                    vehicle_ids_text
                    if vehicle_ids_text
                    else "No vehicle IDs found"
                )

                # ==================================
                # PROCESSED VIDEO
                # ==================================

                st.divider()

                st.subheader(
                    "🎬 Processed Video with Tracking IDs"
                )

                st.video(output_video)

                st.download_button(
                    "⬇️ Download Tracked Video",
                    data=output_video,
                    file_name="traffic_tracking_output.mp4",
                    mime="video/mp4"
                )

            except Exception as error:

                st.error(
                    f"Video processing failed: {error}"
                )

            finally:

                if cap is not None:
                    cap.release()

                if writer is not None:
                    writer.release()

                for path in (
                    input_path,
                    output_path
                ):

                    if path and os.path.exists(path):

                        try:
                            os.remove(path)

                        except OSError:
                            pass


# ==================================================
# 6. FOOTER
# ==================================================

st.divider()

st.caption(
    "Computational Intelligence Project | "
    "YOLO Vehicle and Pedestrian Detection | "
    "ByteTrack Multi-Object Tracking | "
    "Powered by PyTorch and OpenCV"
)
