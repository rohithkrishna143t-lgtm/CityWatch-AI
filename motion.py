import cv2
import numpy as np
import streamlit as st
import pandas as pd
import tempfile
import os
import sqlite3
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

        gray = cv2.cvtColor(
            frame, cv2.COLOR_BGR2GRAY
        )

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

    return events


# DATABASE INTEGRATION

def save_motion_events(results):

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

                event_id = f"DEMO-MOTION-{seconds:.2f}"

                conn.execute("""
                    INSERT OR IGNORE INTO events
                    (event_id, camera, event, time, status)
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    event_id,
                    "CAM-01",
                    "Motion (Synthetic)",
                    f"Video +{seconds:.2f}s",
                    "Pending"
                ))

            added = conn.total_changes

    return added


# SYNTHETIC DEMO VIDEO

def demo_frames():

    for i in range(60):

        frame = np.zeros(
            (180, 320, 3),
            dtype=np.uint8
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


# VIDEO ANALYSIS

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
            raise ValueError("Unable to open video")

        fps = cap.get(cv2.CAP_PROP_FPS)

        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video frame rate")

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

    uploaded = st.file_uploader(
        "Upload Sample Video",
        type=["mp4", "avi", "mov"]
    )

    results = None

    # DEMO TEST AND DATABASE STORAGE

    if st.button("Run Demo Test"):

        results = detect_motion(demo_frames(), 10)

        try:

            added = save_motion_events(results)

            if added > 0:

                st.success(
                    f"{added} new motion records saved to SQLite!"
                )

            else:

                st.info(
                    "No new records. Demo events already exist."
                )

        except sqlite3.Error as error:

            st.error(f"Database error: {error}")

    # UPLOADED VIDEO PROCESSING

    if uploaded is not None:

        if uploaded.size > 50 * 1024 * 1024:

            st.error("Maximum video size is 50 MB.")

        else:

            if st.button("Analyze Video"):

                try:

                    with st.spinner("Processing video..."):

                        results = analyze_video(uploaded)

                except ValueError as error:

                    st.error(str(error))

    # DISPLAY RESULTS

    if results is not None:

        st.metric("Motion Records", len(results))

        if results:

            st.success("Motion detected successfully!")

            st.dataframe(
                pd.DataFrame(results),
                hide_index=True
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