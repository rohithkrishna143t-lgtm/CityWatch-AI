import streamlit as st
import pandas as pd
import sqlite3
from contextlib import closing
from motion import render_motion_page
from ml_model import render_ml_page

st.set_page_config(
    page_title="CityWatch AI",
    page_icon="🏙️",
    layout="wide"
)

# DATABASE SETUP

def initialize_database():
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

            records = [
                ("E001", "CAM-01", "Motion", "09:15", "Reviewed"),
                ("E002", "CAM-02", "Obstruction", "10:20", "Pending"),
                ("E003", "CAM-03", "Offline", "11:30", "Pending"),
                ("E004", "CAM-01", "Motion", "12:45", "Reviewed"),
                ("E005", "CAM-04", "Obstruction", "14:10", "Pending"),
                ("E006", "CAM-02", "Motion", "15:30", "Reviewed")
            ]

            conn.executemany("""
                INSERT OR IGNORE INTO events
                VALUES (?, ?, ?, ?, ?)
            """, records)


def load_events():
    with closing(sqlite3.connect("citywatch.db")) as conn:
        return pd.read_sql_query("""
            SELECT event_id AS "Event ID",
                   camera AS Camera,
                   event AS Event,
                   time AS Time,
                   status AS Status
            FROM events
            ORDER BY event_id
        """, conn)


def review_event(event_id):
    with closing(sqlite3.connect("citywatch.db")) as conn:
        with conn:
            conn.execute("""
                UPDATE events
                SET status = 'Reviewed'
                WHERE event_id = ?
            """, (event_id,))


# ADVANCED FILTERING

def filter_events(data):

    a, b, c = st.columns(3)

    camera = a.selectbox(
        "Camera",
        ["All"] + sorted(data["Camera"].unique().tolist())
    )

    event = b.selectbox(
        "Event Type",
        ["All"] + sorted(data["Event"].unique().tolist())
    )

    status = c.selectbox(
        "Review Status",
        ["All", "Pending", "Reviewed"]
    )

    filtered = data.copy()

    if camera != "All":
        filtered = filtered[filtered["Camera"] == camera]

    if event != "All":
        filtered = filtered[filtered["Event"] == event]

    if status != "All":
        filtered = filtered[filtered["Status"] == status]

    return filtered


# INITIALIZE SYSTEM

initialize_database()
df = load_events()

st.title("🏙️ CityWatch AI")

st.caption("Smart CCTV Event Analysis System")

st.info("Simulation Mode - Fictional and Sample Video Data")

st.sidebar.title("🏙️ CityWatch AI")
st.sidebar.caption("Smart Event Analytics System")
st.sidebar.divider()
st.sidebar.header("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Event Analysis",
        "Event Records",
        "Event Review",
        "Motion Detection",
        "Event Timeline",
        "Machine Learning",
        "Reports"
    ]
)


# DASHBOARD

if page == "Dashboard":

    st.header("System Overview")

    a, b, c, d = st.columns(4)

    a.metric(
        "📹 Demo Cameras",
        df["Camera"].nunique(),
        border=True
    )

    b.metric(
        "📊 Total Events",
        len(df),
        border=True
    )

    c.metric(
        "⏳ Pending Review",
        (df["Status"] == "Pending").sum(),
        border=True
    )

    d.metric(
        "✅ Reviewed",
        (df["Status"] == "Reviewed").sum(),
        border=True
    )

    left, right = st.columns(2)

    with left:
        st.subheader("Event Statistics")
        st.bar_chart(
            df["Event"].value_counts(),
            color="#22D3EE"
        )

    with right:
        st.subheader("Camera Analytics")
        st.bar_chart(
            df["Camera"].value_counts(),
            color="#818CF8"
        )
    st.subheader("Review Progress")

    reviewed = (df["Status"] == "Reviewed").sum()
    progress = float(reviewed / len(df)) if len(df) else 0.0

    st.progress(progress)
    st.write(f"{progress * 100:.1f}% of events reviewed")

    st.subheader("Event Records")
    st.dataframe(df, hide_index=True)


# EVENT ANALYSIS

elif page == "Event Analysis":

    st.header("Event Analytics")

    st.subheader("Events by Type")
    st.bar_chart(df["Event"].value_counts())

    st.subheader("Events by Camera")
    st.bar_chart(df["Camera"].value_counts())

    st.subheader("Review Status")
    st.bar_chart(df["Status"].value_counts())


# EVENT RECORDS

elif page == "Event Records":

    st.header("Search and Filter Events")

    filtered = filter_events(df)

    search = st.text_input(
        "Search camera, event type or event ID"
    )

    filtered = filtered[
        filtered["Camera"].str.contains(
            search, case=False, regex=False
        ) |
        filtered["Event"].str.contains(
            search, case=False, regex=False
        ) |
        filtered["Event ID"].str.contains(
            search, case=False, regex=False
        )
    ]

    st.metric("Matching Records", len(filtered))

    st.dataframe(filtered, hide_index=True)


# EVENT REVIEW

elif page == "Event Review":

    st.header("Review Pending Events")

    pending = df[df["Status"] == "Pending"]

    if pending.empty:

        st.success("All events have been reviewed!")

    else:

        st.dataframe(pending, hide_index=True)

        selected = st.selectbox(
            "Select Event ID",
            pending["Event ID"].tolist()
        )

        if st.button("Mark as Reviewed"):

            review_event(selected)
            st.rerun()


# MOTION DETECTION

elif page == "Motion Detection":

    render_motion_page()


# EVENT TIMELINE

elif page == "Event Timeline":

    st.header("Event Timeline")

    source = st.selectbox(
        "Select Event Source",
        [
            "Fictional Clock Events",
            "Synthetic Demo",
            "Uploaded Sample Videos"
        ]
    )

    if source == "Fictional Clock Events":

        timeline = df[
            df["Event ID"].str.startswith("E")
        ].copy()

        clock = pd.to_datetime(
            timeline["Time"],
            format="%H:%M",
            errors="coerce"
        )

        axis = "Minutes since midnight"

        timeline[axis] = (
            clock.dt.hour * 60 + clock.dt.minute
        )

    else:

        if source == "Synthetic Demo":

            timeline = df[
                df["Event ID"].str.startswith("DEMO-")
            ].copy()

        else:

            timeline = df[
                df["Event ID"].str.startswith("VIDEO-")
            ].copy()

            if not timeline.empty:

                timeline["Video Source"] = (
                    timeline["Event ID"]
                    .str.rsplit("-MOTION-", n=1)
                    .str[0]
                )

                selected_video = st.selectbox(
                    "Select Sample Video",
                    timeline["Video Source"].unique().tolist(),
                    format_func=lambda value: value[:20]
                )

                timeline = timeline[
                    timeline["Video Source"] == selected_video
                ].copy()

        axis = "Seconds into video"

        timeline[axis] = pd.to_numeric(
            timeline["Time"].str.extract(
                r"\+(\d+(?:\.\d+)?)s"
            )[0],
            errors="coerce"
        )

    timeline = filter_events(timeline)

    timeline = timeline.dropna(
        subset=[axis]
    ).sort_values(axis)

    st.metric("Timeline Events", len(timeline))

    if timeline.empty:

        st.info("No matching events found.")

    else:

        st.subheader("Timeline Visualization")

        st.scatter_chart(
            timeline,
            x=axis,
            y="Camera",
            color="Status"
        )

        st.subheader("Chronological Event Records")

        st.dataframe(
            timeline[
                ["Time", "Camera", "Event", "Status", "Event ID"]
            ],
            hide_index=True
        )


# REPORTS

elif page == "Machine Learning":

    render_ml_page()

elif page == "Reports":

    st.header("Generate Reports")

    filtered = filter_events(df)

    st.metric("Report Records", len(filtered))

    st.dataframe(filtered, hide_index=True)

    st.download_button(
        "Download CSV Report",
        filtered.to_csv(index=False),
        file_name="citywatch_report.csv",
        mime="text/csv"
    )


# SIDEBAR STATUS

st.sidebar.divider()

st.sidebar.success("SQLite Database Connected")

st.sidebar.caption("CityWatch AI | Version 8.0")