import streamlit as st
import pandas as pd
import sqlite3
from contextlib import closing
from motion import render_motion_page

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


initialize_database()
df = load_events()

# USER INTERFACE

st.title("🏙️ CityWatch AI")
st.caption("Smart CCTV Event Analysis System")
st.info("Simulation Mode - Fictional Event Data")

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    ["Dashboard", "Event Analysis",
     "Event Records", "Event Review",
     "Motion Detection", "Reports"]
)

# DASHBOARD

if page == "Dashboard":

    st.header("System Overview")

    a, b, c, d = st.columns(4)

    a.metric("Demo Cameras", df["Camera"].nunique())
    b.metric("Total Events", len(df))
    c.metric("Pending", (df["Status"] == "Pending").sum())
    d.metric("Reviewed", (df["Status"] == "Reviewed").sum())

    st.subheader("Event Statistics")
    st.bar_chart(df["Event"].value_counts())

    st.subheader("Recent Events")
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

    st.header("Search Event Records")

    search = st.text_input("Search camera or event type")

    filtered = df[
        df["Camera"].str.contains(
            search, case=False, regex=False
        ) |
        df["Event"].str.contains(
            search, case=False, regex=False
        )
    ]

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

# REPORTS

elif page == "Reports":

    st.header("Generate Reports")

    st.dataframe(df, hide_index=True)

    st.download_button(
        "Download CSV Report",
        df.to_csv(index=False),
        file_name="citywatch_report.csv",
        mime="text/csv"
    )

st.sidebar.divider()
st.sidebar.success("SQLite Database Connected")
st.sidebar.caption("CityWatch AI | Version 5.0")