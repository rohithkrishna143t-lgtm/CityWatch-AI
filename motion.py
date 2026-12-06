import cv2
import numpy as np
import streamlit as st
import pandas as pd
import tempfile
import os
import sqlite3
import hashlib
from contextlib import closing


# MOTION DETECTION

def detect_motion(frames, fps):

    previous = None
    events = []
    last_second = -1

    for index, frame in enumerate(frames):

        if index >= fps * 30:
            break

        frame = cv2.resize(frame, (320, 180))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        if previous is not None:

            difference = cv2.absdiff(previous, gray)

            _, threshold = cv2.threshold(
                difference, 25, 255, cv2.THRESH_BINARY
            )

            motion = (
                cv2.countNonZero(threshold)
                / threshold.size
            ) * 100

            seconds = index / fps

            if motion >= 1 and int(seconds) != last_second:

                events.append({
                    "Time (seconds)": round(seconds, 2),
                    "Event": "Motion Detected",
                    "Changed Pixels (%)": round(motion, 2),
                    "Status": "Pending"
                })

                last_second = int(seconds)

        previous = gray

    if previous is None:
        raise ValueError("No readable video frames found.")

    return events


# DATABASE STORAGE

def save_motion_events(results, source="DEMO"):

    with closing(sqlite3.connect("citywatch.db")) as conn:

        with conn:

            conn.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    camera TEXT,
                    event TEXT,
                    time TEXT,
                    status TEXT
                )
            """)

            for record in results:

                seconds = record["Time (seconds)"]

                event_id = f"{source}-MOTION-{seconds:.2f}"

                event_type = (
                    "Motion (Synthetic)"
                    if source == "DEMO"
                    else "Motion (Uploaded Sample)"
                )

                conn.execute("""
                    INSERT OR IGNORE INTO events
                    (event_id, camera, event, time, status)
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    event_id,
                    "CAM-01",
                    event_type,
                    f"Video +{seconds:.2f}s",
                    "Pending"
                ))

            added = conn.total_changes

    return added


# SYNTHETIC DEMO

def demo_frames():

    for i in range(60):

        frame = np.zeros(
            (180, 320, 3), dtype=np.uint8
        )

        x = 20 + min(max(i - 10, 0), 25) * 8

        cv2.rectangle(
            frame,
            (x, 60),
            (x + 60, 120),
            (255, 255, 255),
            -1
        )

        yield frame


# UPLOADED VIDEO ANALYSIS

def analyze_video(uploaded_file):

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=os.path.splitext(uploaded_file.name)[1]
    ) as temp:

        temp.write(uploaded_file.getvalue())
        path = temp.name

    cap = cv2.VideoCapture(path)

    try:

        if not cap.isOpened():
            raise ValueError("Unable to open video.")

        fps = cap.get(cv2.CAP_PROP_FPS)

        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video frame rate.")

        def frames():

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                yield frame

        return detect_motion(frames(), fps)

    finally:

        cap.release()
        os.remove(path)


# USER INTERFACE

def render_motion_page():

    st.header("Computer Vision - Motion Detection")

    st.info(
        "Use synthetic or permitted non-identifying videos only."
    )

    st.caption(
        "Maximum file size: 50 MB | Analysis: first 30 seconds"
    )

    uploaded = st.file_uploader(
        "Upload Sample Video",
        type=["mp4", "avi", "mov"]
    )

    results = None
    source = "DEMO"

    if st.button("Run Demo Test"):

        results = detect_motion(demo_frames(), 10)

    if uploaded is not None:

        if uploaded.size > 50 * 1024 * 1024:

            st.error("Maximum video size is 50 MB.")

        else:

            if st.button("Analyze Video"):

                try:

                    with st.spinner("Processing video..."):

                        source = "VIDEO-" + hashlib.sha256(
                            uploaded.getvalue()
                        ).hexdigest()

                        results = analyze_video(uploaded)

                except (ValueError, OSError, cv2.error) as error:

                    st.error(str(error))

    if results is not None:

        st.metric("Motion Records", len(results))

        if results:

            try:

                added = save_motion_events(results, source)

                if added > 0:

                    st.success(
                        f"{added} new motion records saved to SQLite!"
                    )

                else:

                    st.info(
                        "No new records. These events already exist."
                    )

            except sqlite3.Error as error:

                st.error(f"Database error: {error}")

            st.success("Motion detected successfully!")

            result_df = pd.DataFrame(results)

            st.subheader("Detected Events")

            st.dataframe(
                result_df,
                hide_index=True
            )

            st.subheader("Motion Intensity Graph")

            st.line_chart(
                result_df.set_index("Time (seconds)")[
                    "Changed Pixels (%)"
                ]
            )

            st.download_button(
                "Download Motion Analysis",
                result_df.to_csv(index=False),
                file_name="motion_analysis.csv",
                mime="text/csv"
            )

        else:

            st.info("No significant motion detected.")


if __name__ == "__main__":

    st.set_page_config(
        page_title="CityWatch Motion Detection",
        layout="wide"
    )

    st.title("CityWatch AI")

    render_motion_page()