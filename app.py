import io
import json
import os
import re
import zipfile
import subprocess
import sys
import signal
import time
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(
    page_title="KIB4014 Balance Monitoring",
    page_icon="⚖️",
    layout="wide"
)

st.markdown("""
<style>
/* Clean, clinician-oriented layout: light surfaces, restrained blue/teal accents */
:root {
    --clinical-navy: #18324b;
    --clinical-blue: #246b8f;
    --clinical-teal: #258477;
    --clinical-border: #dce5eb;
    --clinical-muted: #607486;
}
.stApp { background: #f5f8fa; color: #203447; }
.block-container { padding-top: 1.2rem; max-width: 1500px; }
h1, h2, h3 { color: var(--clinical-navy) !important; letter-spacing: -0.02em; }
[data-testid="stHeader"] { background: rgba(245,248,250,0.92); }
[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid var(--clinical-border);
    border-left: 4px solid var(--clinical-blue);
    padding: 14px 16px;
    border-radius: 10px;
    box-shadow: 0 1px 3px rgba(24,50,75,0.05);
}
[data-testid="stMetricLabel"] { color: var(--clinical-muted) !important; }
[data-testid="stMetricValue"] { color: var(--clinical-navy) !important; }
[data-testid="stSidebar"] {display: none;}
.stTabs [data-baseweb="tab-list"] {
    gap: 8px; border-bottom: 1px solid var(--clinical-border);
}
.stTabs [data-baseweb="tab"] {
    background: #eaf0f4; border-radius: 8px 8px 0 0;
    padding: 10px 16px; color: var(--clinical-navy);
}
.stTabs [aria-selected="true"] {
    background: #ffffff !important; color: var(--clinical-blue) !important;
    border-bottom: 3px solid var(--clinical-teal);
}
div[data-testid="stDataFrame"] {
    border: 1px solid var(--clinical-border); border-radius: 9px; overflow: hidden;
}
.stButton > button, .stDownloadButton > button {
    border-radius: 8px; border: 1px solid #c9d8e2; font-weight: 600;
}
.stButton > button[kind="primary"] {
    background: var(--clinical-blue); border-color: var(--clinical-blue);
}
div[data-testid="stAlert"] { border-radius: 9px; }
.small-note { color: var(--clinical-muted); font-size: 0.88rem; }
.clinical-banner {
    background: #eaf3f7; border: 1px solid #d3e2ea;
    border-left: 5px solid var(--clinical-teal);
    padding: 12px 16px; border-radius: 9px; margin: 8px 0 18px 0;
}
</style>
""", unsafe_allow_html=True)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "recordings"
DATA_DIR.mkdir(exist_ok=True)
RECEIVER = ROOT / "live_ble_receiver.py"


# Local session database stored on this laptop.
DB_PATH = DATA_DIR / "assessment_records.db"

def init_database():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS assessment_sessions (
                session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                participant_id TEXT NOT NULL,
                age_years INTEGER,
                assessment_type TEXT NOT NULL,
                assessment_date TEXT NOT NULL,
                trial_count INTEGER NOT NULL DEFAULT 3,
                notes TEXT,
                recording_file TEXT,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()

def save_session_record(pid, age, assessment, date_value, trials, notes, recording_file):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO assessment_sessions
            (participant_id, age_years, assessment_type, assessment_date,
             trial_count, notes, recording_file, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (pid, age, assessment, date_value, trials, notes, recording_file,
              datetime.now().isoformat(timespec="seconds")))
        conn.commit()

def load_session_records():
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(
            "SELECT * FROM assessment_sessions ORDER BY session_id DESC", conn
        )

init_database()

ACC = ["ax_filtered", "ay_filtered", "az_filtered"]
GYR = ["gx_filtered", "gy_filtered", "gz_filtered"]
STANCE_MAP = {
    "Stand": "Standing", "Standing": "Standing",
    "Instep": "Semi-tandem", "OneFoot": "One-foot", "Tandem": "Tandem"
}
STANCE_ORDER = ["Standing", "Semi-tandem", "Tandem", "One-foot"]

ACTIVITIES = {
    "Static balance (4-stage stance)": "stance",
    "Dynamic balance (TUG)": "tug",
    "Sit-to-stand": "sit2stand",
    "Stand-to-sit": "stand2sit",
    "One-shoe walking": "one_shoe_walk",
}

# Export metadata defaults. Participant details are entered under New assessment.
participant_id = ""
age_value = ""
session_date = datetime.now().date()


def add_metadata(df, activity):
    out = df.copy()
    out.insert(0, "Participant_ID", participant_id or "Not provided")
    out.insert(1, "Age_years", age_value)
    out.insert(2, "Assessment_date", session_date.isoformat())
    out.insert(3, "Assessment_type", activity)
    return out


def read_zip_tables(upload):
    z = zipfile.ZipFile(upload)
    csv_names = [n for n in z.namelist() if n.lower().endswith(".csv")]
    cleaned = [n for n in csv_names if "/cleaned/" in n.lower()]
    if not cleaned:
        cleaned = [n for n in csv_names if n.lower().startswith("cleaned/")]
    if not cleaned:
        cleaned = [n for n in csv_names if not any(x in n.lower() for x in ("events.csv", "manifest.csv", "summary.csv", "cropped_raw/"))]
    events = None
    for n in csv_names:
        if n.lower().endswith("events.csv"):
            try:
                events = pd.read_csv(io.BytesIO(z.read(n)))
                break
            except Exception:
                pass
    return z, cleaned, events


def resultant_metrics(df):
    """Descriptive signal features over available, non-gap samples."""
    needed = ["time_s"] + ACC + GYR
    if any(c not in df.columns for c in needed):
        return {}
    d = df[needed].copy()
    for c in needed:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna()
    if len(d) < 2:
        return {"Samples": len(d), "Acceleration_RMS_g": np.nan,
                "Gyro_mean_deg_s": np.nan, "Gyro_SD_deg_s": np.nan}
    av = d[ACC].to_numpy(float)
    av = av - np.mean(av, axis=0)
    acc_rms = float(np.sqrt(np.mean(np.sum(av ** 2, axis=1))))
    gyro_mag = np.linalg.norm(d[GYR].to_numpy(float), axis=1)
    return {
        "Samples": len(d),
        "Acceleration_RMS_g": acc_rms,
        "Gyro_mean_deg_s": float(np.mean(gyro_mag)),
        "Gyro_SD_deg_s": float(np.std(gyro_mag, ddof=1)),
    }


def event_lookup(events, filename):
    if events is None or "file" not in events.columns:
        return None
    match = events[events["file"].astype(str).str.lower() == filename.lower()]
    return match.iloc[0].to_dict() if len(match) else None


def signal_chart(df, title):
    fig = go.Figure()
    for col in ACC:
        if col in df.columns:
            fig.add_scatter(x=df["time_s"], y=df[col], mode="lines", name=col)
    fig.update_layout(title=f"{title} – filtered accelerometer", xaxis_title="Time (s)", yaxis_title="g")
    return fig


def gyro_chart(df, title):
    fig = go.Figure()
    for col in GYR:
        if col in df.columns:
            fig.add_scatter(x=df["time_s"], y=df[col], mode="lines", name=col)
    fig.update_layout(title=f"{title} – filtered gyroscope", xaxis_title="Time (s)", yaxis_title="deg/s")
    return fig


def theme(fig, height=320):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=48, b=8),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font_color="#d8e7ed")
    fig.update_xaxes(gridcolor="#e1e9ee")
    fig.update_yaxes(gridcolor="#e1e9ee")
    return fig


def analyse_static(z, cleaned_files, start_s, end_s):
    rows, signals, errors = [], {}, []
    for member in cleaned_files:
        fn = member.rsplit("/", 1)[-1]
        match = re.match(r"(F\d+)_(Stand|Standing|Instep|OneFoot|Tandem)_(\d+)\.csv$", fn, re.I)
        if not match:
            continue
        pid, code, trial = match.groups()
        code = code[0].upper() + code[1:]
        position = STANCE_MAP.get(code, code)
        try:
            df = pd.read_csv(io.BytesIO(z.read(member)))
            required = ["time_s"] + ACC + GYR
            if any(c not in df.columns for c in required):
                raise ValueError("Required time/filtered sensor columns missing")
            for col in required:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            d = df[(df.time_s >= start_s) & (df.time_s < end_s)].dropna(subset=required).copy()
            features = resultant_metrics(d)
            expected = max(1, round((end_s - start_s) * 50))
            coverage = 100 * len(d) / expected
            rows.append({
                "Dataset_Participant": pid, "Position": position, "Trial": int(trial),
                "File": fn, "Coverage_percent": coverage,
                "Acceleration_RMS_g": features.get("Acceleration_RMS_g", np.nan),
                "Gyro_SD_deg_s": features.get("Gyro_SD_deg_s", np.nan),
                "Gyro_mean_deg_s": features.get("Gyro_mean_deg_s", np.nan),
                "Samples": len(d)
            })
            signals[fn] = d
        except Exception as exc:
            errors.append(f"{fn}: {exc}")
    if not rows:
        raise ValueError("No recognised stance CSVs found. Expected filenames such as F1_Stand_01.csv.")
    return pd.DataFrame(rows), signals, errors


def analyse_event_dataset(z, cleaned_files, events, kind):
    rows, signals, errors = [], {}, []
    configs = {
        "tug": {
            "label": "tug_active", "start": "tug_start_s", "end": "tug_end_s",
            "duration": "active_duration_s", "name": "TUG"
        },
        "sit2stand": {
            "label": "rise", "start": "rise_onset_s", "end": "rise_end_s",
            "duration": "rise_duration_s", "name": "Sit-to-stand"
        },
        "stand2sit": {
            "label": "descent", "start": "descent_onset_s", "end": "descent_end_s",
            "duration": "descent_duration_s", "name": "Stand-to-sit"
        },
        "one_shoe_walk": {
            "label": "walk_active", "start": "walk_start_s", "end": "walk_end_s",
            "duration": "active_duration_s", "name": "One-shoe walking"
        }
    }
    cfg = configs[kind]

    for member in cleaned_files:
        fn = member.rsplit("/", 1)[-1]
        try:
            df = pd.read_csv(io.BytesIO(z.read(member)))
            required = ["time_s", "phase_estimated"] + ACC + GYR
            if any(c not in df.columns for c in required):
                raise ValueError("Required phase/time/filtered sensor columns missing")
            df["time_s"] = pd.to_numeric(df["time_s"], errors="coerce")
            active = df[df["phase_estimated"].astype(str) == cfg["label"]].copy()
            if active.empty:
                raise ValueError(f"No '{cfg['label']}' rows found")
            features = resultant_metrics(active)
            ev = event_lookup(events, fn)
            start = end = duration = np.nan
            source = "phase_estimated labels"
            if ev is not None and cfg["start"] in ev and cfg["end"] in ev:
                start = pd.to_numeric(ev.get(cfg["start"]), errors="coerce")
                end = pd.to_numeric(ev.get(cfg["end"]), errors="coerce")
                duration = pd.to_numeric(ev.get(cfg["duration"]), errors="coerce")
                source = str(ev.get("label_source", source))
            if pd.isna(duration) and active.time_s.notna().sum() >= 2:
                start = float(active.time_s.min())
                end = float(active.time_s.max())
                duration = end - start
            rows.append({
                "Dataset_Participant": fn.split("_")[0],
                "Trial_File": fn,
                "Estimated_start_s": start,
                "Estimated_end_s": end,
                "Estimated_active_duration_s": duration,
                "Signal_samples": features.get("Samples", 0),
                "Acceleration_RMS_g": features.get("Acceleration_RMS_g", np.nan),
                "Gyro_mean_deg_s": features.get("Gyro_mean_deg_s", np.nan),
                "Gyro_SD_deg_s": features.get("Gyro_SD_deg_s", np.nan),
                "Event_source": source
            })
            signals[fn] = df
        except Exception as exc:
            errors.append(f"{fn}: {exc}")

    if not rows:
        raise ValueError("No usable cleaned trial CSVs found in this ZIP.")
    return pd.DataFrame(rows), signals, errors


st.title("Body Balance Assessment")
st.caption("KIB4014 prototype • IMU-based static and dynamic balance measurements")
st.markdown(
    '<div class="clinical-banner"><strong>Assessment workspace</strong><br>'
    '<span class="small-note">Record participant-coded sessions, review individual trials, '
    'and compare repeat measurements. This educational prototype is not a diagnostic tool.</span></div>',
    unsafe_allow_html=True
)

tab_new, tab_history, tab_hist, tab_walk_compare, tab_live = st.tabs([
    "New assessment", "Assessment history", "Research / dataset analysis",
    "Walking comparison", "Live monitoring"
])



with tab_new:
    st.subheader("Register and save an assessment")
    st.caption("Create a participant-coded session record. Details are saved locally on this laptop.")
    with st.form("new_assessment_form"):
        c1, c2 = st.columns(2)
        with c1:
            new_pid = st.text_input("Participant ID", placeholder="e.g. P001")
            new_age = st.number_input("Age (optional)", min_value=0, max_value=120, value=0)
        with c2:
            new_date = st.date_input("Assessment date", value=datetime.now().date())
            new_assessment = st.selectbox(
                "Assessment type",
                ["Static Balance – 4-Stage Test", "Dynamic Balance – Timed Up and Go (TUG)"]
            )
        new_trials = st.selectbox("Number of trials", [1, 2, 3], index=2)
        new_notes = st.text_area("Session notes (optional)")
        submitted = st.form_submit_button("Save assessment record", type="primary")
        if submitted:
            if not new_pid.strip():
                st.error("Enter a participant ID before saving.")
            else:
                recording = DATA_DIR / "live_imu_recording.csv"
                save_session_record(
                    new_pid.strip(), int(new_age) if new_age > 0 else None,
                    new_assessment, new_date.isoformat(), int(new_trials),
                    new_notes.strip(), str(recording) if recording.exists() else None
                )
                st.success("Assessment record saved on this laptop.")
                st.info("This saves session details. Sensor measurements are recorded separately through Live monitoring.")
    st.markdown("#### Workflow")
    st.write("1. Register the participant using a study ID. 2. Select Static Balance or TUG. 3. Record sensor data in Live monitoring. 4. Save the session and review it in Assessment history.")
    st.warning("Records are stored locally in recordings/assessment_records.db. This prototype database is not encrypted. Do not enter patient names or sensitive identifiers.")


with tab_history:
    st.subheader("Saved assessment history")
    st.caption("Previously saved sessions on this laptop.")
    history = load_session_records()
    if history.empty:
        st.info("No saved sessions yet. Create one under New assessment.")
    else:
        st.metric("Saved sessions", len(history))
        st.dataframe(history.drop(columns=["created_at"], errors="ignore"),
                     use_container_width=True, hide_index=True)
        ids = history["session_id"].tolist()
        chosen = st.selectbox("Select a session", ids,
            format_func=lambda x: f"#{x} – {history.loc[history.session_id == x, 'participant_id'].iloc[0]} – {history.loc[history.session_id == x, 'assessment_type'].iloc[0]}")
        record = history[history.session_id == chosen].iloc[0]
        st.markdown("#### Session details")
        st.write({
            "Participant ID": record["participant_id"],
            "Assessment": record["assessment_type"],
            "Date": record["assessment_date"],
            "Trials planned": int(record["trial_count"]),
            "Notes": record["notes"] or "—",
            "Recording file": record["recording_file"] or "No recording file linked"
        })
        st.download_button("Export assessment history CSV",
            history.to_csv(index=False).encode("utf-8"),
            "assessment_history.csv", "text/csv")

with tab_hist:
    st.subheader("Research dataset analysis")
    activity = st.selectbox("Select assessment", list(ACTIVITIES.keys()))
    kind = ACTIVITIES[activity]
    upload = st.file_uploader("Upload the matching preprocessed ZIP", type=["zip"], key="all_assessment_zip")

    if upload:
        try:
            z, cleaned_files, events = read_zip_tables(upload)
            st.metric("Cleaned CSV trials found", len(cleaned_files))

            if kind == "stance":
                st.write("Four-stage static balance: standing, semi-tandem, tandem and one-foot.")
                left, right = st.columns(2)
                with left:
                    start_s = st.number_input("Analysis window start (s)", 0.0, 30.0, 2.0, 0.5)
                with right:
                    end_s = st.number_input("Analysis window end (s)", 0.5, 60.0, 8.0, 0.5)
                if end_s <= start_s:
                    st.error("End time must be greater than start time.")
                else:
                    result, signals, errors = analyse_static(z, cleaned_files, start_s, end_s)
                    st.warning("The stance README describes [2, 8) seconds as a provisional hold proxy, not a verified hold boundary. Check trial coverage and observer notes.")
                    summary = result.groupby("Position", as_index=False).agg(
                        Trials=("Trial", "count"),
                        Mean_RMS_g=("Acceleration_RMS_g", "mean"),
                        SD_RMS_g=("Acceleration_RMS_g", "std"),
                        Mean_Gyro_SD_deg_s=("Gyro_SD_deg_s", "mean"),
                        Mean_Coverage_percent=("Coverage_percent", "mean")
                    )
                    summary["Position"] = pd.Categorical(summary.Position, categories=STANCE_ORDER, ordered=True)
                    summary = summary.sort_values("Position")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Participants in files", result.Dataset_Participant.nunique())
                    c2.metric("Trials analysed", len(result))
                    c3.metric("Trials below 90% coverage", int((result.Coverage_percent < 90).sum()))
                    st.markdown("#### Results by standing position")
                    st.dataframe(summary.round(4), use_container_width=True, hide_index=True)
                    st.markdown("#### Participant comparison")
                    participant_summary = result.groupby("Dataset_Participant", as_index=False).agg(
                        Mean_Acceleration_RMS_g=("Acceleration_RMS_g", "mean"),
                        Mean_Gyro_Variability_deg_s=("Gyro_SD_deg_s", "mean"),
                        Mean_Coverage_percent=("Coverage_percent", "mean"),
                        Trial_Count=("Acceleration_RMS_g", "count"))
                    st.dataframe(participant_summary.round(4), use_container_width=True, hide_index=True)
                    st.plotly_chart(theme(px.bar(participant_summary, x="Dataset_Participant",
                        y="Mean_Acceleration_RMS_g", title="Mean acceleration RMS by participant")),
                        use_container_width=True)
                    p1, p2 = st.columns(2)
                    with p1:
                        fig = px.bar(summary, x="Position", y="Mean_RMS_g", error_y="SD_RMS_g", title="Acceleration RMS by position")
                        st.plotly_chart(theme(fig), use_container_width=True)
                    with p2:
                        fig = px.bar(summary, x="Position", y="Mean_Gyro_SD_deg_s", title="Angular-velocity variability by position")
                        st.plotly_chart(theme(fig), use_container_width=True)
                    st.markdown("#### Trial repeatability: mean ± SD by subject and position")
                    repeatability = result.groupby(
                        ["Dataset_Participant", "Position"], as_index=False
                    ).agg(
                        Trial_Count=("Acceleration_RMS_g", "count"),
                        RMS_Mean_g=("Acceleration_RMS_g", "mean"),
                        RMS_SD_g=("Acceleration_RMS_g", "std"),
                        Gyro_Mean_deg_s=("Gyro_SD_deg_s", "mean"),
                        Gyro_SD_deg_s=("Gyro_SD_deg_s", "std"),
                        Mean_Coverage_percent=("Coverage_percent", "mean")
                    )
                    st.dataframe(repeatability.round(4), use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download subject repeatability summary",
                        add_metadata(repeatability, activity).to_csv(index=False).encode(),
                        "static_subject_repeatability.csv", "text/csv"
                    )

                    st.markdown("#### Individual trials")
                    st.dataframe(result.round(4), use_container_width=True, hide_index=True)
                    st.download_button("Download static trial results", add_metadata(result, activity).to_csv(index=False).encode(), "static_trial_results.csv", "text/csv")
                    st.download_button("Download static position summary", add_metadata(summary, activity).to_csv(index=False).encode(), "static_position_summary.csv", "text/csv")
                    report_html = ("<html><head><meta charset='utf-8'></head><body>"
                        "<h1>KIB4014 Static Balance Report</h1>"
                        f"<p>Date: {session_date.isoformat()} | Dashboard participant: {participant_id or 'Not provided'}</p>"
                        "<p>Educational research output; not a clinical diagnosis.</p><h2>Position summary</h2>"
                        + summary.to_html(index=False, border=1) + "<h2>Participant summary</h2>"
                        + participant_summary.to_html(index=False, border=1) + "<h2>Individual trials</h2>"
                        + result.to_html(index=False, border=1) + "</body></html>")
                    st.download_button("Download static assessment report (HTML)", report_html.encode("utf-8"),
                        "static_balance_report.html", "text/html")
                    st.markdown("#### Inspect an individual participant and trial")
                    trial_col = "Trial_File" if "Trial_File" in result.columns else "File"
                    subject_options = sorted(result["Dataset_Participant"].dropna().astype(str).unique())
                    selected_subject = st.selectbox("1. Select subject", subject_options, key="static_subject")
                    subject_result = result[result["Dataset_Participant"].astype(str) == selected_subject].copy()

                    position_options = [p for p in STANCE_ORDER if p in subject_result["Position"].astype(str).unique()]
                    selected_position = st.selectbox("2. Select standing position", position_options, key="static_position")
                    position_result = subject_result[subject_result["Position"].astype(str) == selected_position].copy()

                    selected = st.selectbox(
                        "3. Select trial",
                        position_result[trial_col].astype(str).tolist(),
                        key="static_trial"
                    )
                    selected_row = position_result[position_result[trial_col].astype(str) == selected].iloc[0]
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Acceleration RMS", f"{selected_row['Acceleration_RMS_g']:.4f} g")
                    m2.metric("Gyro variability", f"{selected_row['Gyro_SD_deg_s']:.4f} °/s")
                    m3.metric("Data coverage", f"{selected_row['Coverage_percent']:.1f}%")

                    st.markdown("#### Compare this subject's repeated trials")
                    compare_trials = position_result.copy()
                    compare_trials["Trial label"] = compare_trials[trial_col].astype(str)
                    fig_trials = px.bar(
                        compare_trials, x="Trial label", y="Acceleration_RMS_g",
                        error_y=None, title=f"{selected_subject} – {selected_position}: acceleration RMS by trial",
                        labels={"Acceleration_RMS_g": "Acceleration RMS (g)", "Trial label": "Trial"}
                    )
                    fig_trials.update_layout(showlegend=False)
                    st.plotly_chart(theme(fig_trials), use_container_width=True)

                    if selected in signals:
                        d = signals[selected]
                        p1, p2 = st.columns(2)
                        with p1:
                            st.plotly_chart(theme(signal_chart(d, selected)), use_container_width=True)
                        with p2:
                            st.plotly_chart(theme(gyro_chart(d, selected)), use_container_width=True)
                    if errors:
                        with st.expander(f"Files skipped ({len(errors)})"):
                            st.write(errors)

            else:
                result, signals, errors = analyse_event_dataset(z, cleaned_files, events, kind)
                st.markdown(f"#### {activity} – trial summary")
                if kind == "tug":
                    st.info("TUG activity boundaries are estimated from gyroscope activity in the supplied events.csv. The data do not separately annotate rise, walking, turn and sitting boundaries. Turning duration is therefore not calculated here.")
                    metric_label = "Estimated TUG active duration (s)"
                elif kind == "sit2stand":
                    st.info("Rise onset/end are estimated from gyroscope bursts in events.csv. Treat these as algorithmic event estimates and check against video/observer notes where available.")
                    metric_label = "Estimated rise duration (s)"
                elif kind == "stand2sit":
                    st.info("Descent onset/end are estimated from gyroscope bursts in events.csv. Treat these as algorithmic event estimates and check against video/observer notes where available.")
                    metric_label = "Estimated descent duration (s)"
                else:
                    st.info("Walking activity boundaries are estimated from gyroscope activity. The one-shoe dataset does not identify individual steps, turns, or shoe side.")
                    metric_label = "Estimated walking activity duration (s)"

                c1, c2, c3 = st.columns(3)
                c1.metric("Trials analysed", len(result))
                c2.metric("Mean estimated duration", f"{result['Estimated_active_duration_s'].mean():.2f} s")
                c3.metric("Participants in files", result.Dataset_Participant.nunique())

                st.dataframe(result.round(4), use_container_width=True, hide_index=True)

                st.markdown("#### Trial repeatability: mean ± SD by subject")
                duration_summary = result.groupby("Dataset_Participant", as_index=False).agg(
                    Trial_Count=("Estimated_active_duration_s", "count"),
                    Mean_Duration_s=("Estimated_active_duration_s", "mean"),
                    SD_Duration_s=("Estimated_active_duration_s", "std")
                )
                st.dataframe(duration_summary.round(3), use_container_width=True, hide_index=True)
                valid_count = int(result["Estimated_active_duration_s"].notna().sum())
                missing_count = int(result["Estimated_active_duration_s"].isna().sum())
                q1, q2, q3 = st.columns(3)
                q1.metric("Trials with duration", valid_count)
                q2.metric("Trials without duration", missing_count)
                q3.metric("Duration data availability", f"{100*valid_count/max(len(result),1):.1f}%")
                st.markdown("#### Participant comparison")
                fig_compare = px.bar(duration_summary, x="Dataset_Participant", y="Mean_Duration_s",
                    error_y="SD_Duration_s", title=f"Mean estimated {kind} duration by participant")
                st.plotly_chart(theme(fig_compare), use_container_width=True)
                st.download_button(
                    f"Download {kind} subject repeatability summary",
                    add_metadata(duration_summary, activity).to_csv(index=False).encode(),
                    f"{kind}_subject_repeatability.csv", "text/csv"
                )

                valid = result.dropna(subset=["Estimated_active_duration_s"])
                if len(valid):
                    fig = px.bar(valid, x="Trial_File", y="Estimated_active_duration_s",
                                 color="Dataset_Participant", title=metric_label)
                    fig.update_layout(xaxis_tickangle=-45)
                    st.plotly_chart(theme(fig, 380), use_container_width=True)

                st.download_button(
                    f"Download {kind} trial results",
                    add_metadata(result, activity).to_csv(index=False).encode(),
                    f"{kind}_trial_results.csv",
                    "text/csv"
                )
                dynamic_html = ("<html><head><meta charset='utf-8'></head><body>"
                    f"<h1>KIB4014 {activity} Report</h1><p>Date: {session_date.isoformat()}</p>"
                    "<p>Durations are estimates where indicated; not a clinical diagnosis.</p>"
                    + result.to_html(index=False, border=1) + duration_summary.to_html(index=False, border=1)
                    + "</body></html>")
                st.download_button(f"Download {kind} assessment report (HTML)", dynamic_html.encode("utf-8"),
                    f"{kind}_assessment_report.html", "text/html")

                st.markdown("#### Inspect an individual participant and trial")
                subject_options = sorted(result["Dataset_Participant"].dropna().astype(str).unique())
                selected_subject = st.selectbox("1. Select subject", subject_options, key=f"{kind}_subject")
                subject_result = result[result["Dataset_Participant"].astype(str) == selected_subject].copy()
                selected = st.selectbox(
                    "2. Select trial",
                    subject_result["Trial_File"].astype(str).tolist(),
                    key=f"{kind}_trial"
                )
                selected_row = subject_result[subject_result["Trial_File"].astype(str) == selected].iloc[0]
                st.write("Selected trial summary")
                st.dataframe(pd.DataFrame([selected_row]).round(4), use_container_width=True, hide_index=True)

                st.markdown("#### Compare this subject's repeated trials")
                subject_valid = subject_result.dropna(subset=["Estimated_active_duration_s"]).copy()
                if not subject_valid.empty:
                    fig_subject_trials = px.bar(
                        subject_valid, x="Trial_File", y="Estimated_active_duration_s",
                        title=f"{selected_subject}: {metric_label} by trial",
                        labels={"Estimated_active_duration_s": metric_label, "Trial_File": "Trial"}
                    )
                    fig_subject_trials.update_layout(showlegend=False, xaxis_tickangle=-30)
                    st.plotly_chart(theme(fig_subject_trials), use_container_width=True)
                    subject_mean = subject_valid["Estimated_active_duration_s"].mean()
                    subject_sd = subject_valid["Estimated_active_duration_s"].std()
                    q1, q2 = st.columns(2)
                    q1.metric("Subject mean", f"{subject_mean:.2f} s")
                    q2.metric("Subject SD", f"{subject_sd:.2f} s" if pd.notna(subject_sd) else "Not available")
                if selected in signals:
                    d = signals[selected]
                    p1, p2 = st.columns(2)
                    with p1:
                        st.plotly_chart(theme(signal_chart(d, selected)), use_container_width=True)
                    with p2:
                        st.plotly_chart(theme(gyro_chart(d, selected)), use_container_width=True)

                if errors:
                    with st.expander(f"Files skipped ({len(errors)})"):
                        st.write(errors)

        except Exception as exc:
            st.error(f"Could not analyse this ZIP: {exc}")




with tab_walk_compare:
    st.subheader("Normal walking vs one-shoe walking")
    st.caption(
        "Compare the walking segment from TUG (tug_active) with the one-shoe walking "
        "segment (walk_active). Upload the two corresponding preprocessed ZIP datasets."
    )
    normal_zip = st.file_uploader(
        "Upload normal walking dataset (TUG; tug_active phase)",
        type=["zip"], key="normal_walk_compare_zip"
    )
    altered_zip = st.file_uploader(
        "Upload one-shoe walking dataset (walk_active phase)",
        type=["zip"], key="one_shoe_compare_zip"
    )
    st.info(
        "This comparison treats tug_active as walking-only, based on your team's "
        "confirmation that non-walking portions have already been removed."
    )

    if normal_zip is not None and altered_zip is not None:
        try:
            normal_z, normal_files, normal_events = read_zip_tables(normal_zip)
            altered_z, altered_files, altered_events = read_zip_tables(altered_zip)
            normal_result, normal_signals, normal_errors = analyse_event_dataset(
                normal_z, normal_files, normal_events, "tug"
            )
            altered_result, altered_signals, altered_errors = analyse_event_dataset(
                altered_z, altered_files, altered_events, "one_shoe_walk"
            )

            normal_result = normal_result.copy()
            altered_result = altered_result.copy()
            normal_result["Walking_condition"] = "Normal walking"
            altered_result["Walking_condition"] = "One-shoe walking"
            combined = pd.concat([normal_result, altered_result], ignore_index=True)

            st.markdown("#### Dataset coverage")
            n1, n2, n3 = st.columns(3)
            n1.metric("Normal walking trials", len(normal_result))
            n2.metric("One-shoe walking trials", len(altered_result))
            shared = sorted(
                set(normal_result["Dataset_Participant"].astype(str))
                & set(altered_result["Dataset_Participant"].astype(str))
            )
            n3.metric("Participants in both datasets", len(shared))

            metric_labels = {
                "Acceleration_RMS_g": "Acceleration RMS (g)",
                "Gyro_mean_deg_s": "Mean angular velocity (°/s)",
                "Gyro_SD_deg_s": "Angular velocity variability (°/s)",
                "Estimated_active_duration_s": "Walking duration (s)"
            }
            st.markdown("#### Overall condition comparison")
            overall = combined.groupby("Walking_condition").agg(
                Trial_Count=("Trial_File", "count"),
                Acceleration_RMS_mean=("Acceleration_RMS_g", "mean"),
                Acceleration_RMS_SD=("Acceleration_RMS_g", "std"),
                Gyro_mean=("Gyro_mean_deg_s", "mean"),
                Gyro_SD_mean=("Gyro_SD_deg_s", "mean"),
                Gyro_SD_between_trials=("Gyro_SD_deg_s", "std"),
                Walking_duration_mean_s=("Estimated_active_duration_s", "mean"),
                Walking_duration_SD_s=("Estimated_active_duration_s", "std")
            ).reset_index()
            st.dataframe(overall.round(4), use_container_width=True, hide_index=True)

            selected_metric = st.selectbox(
                "Select measurement to compare",
                list(metric_labels.keys()),
                format_func=lambda x: metric_labels[x],
                key="walk_compare_metric"
            )
            plot_data = combined.dropna(subset=[selected_metric])
            if not plot_data.empty:
                fig_compare = px.box(
                    plot_data, x="Walking_condition", y=selected_metric,
                    color="Walking_condition", points="all",
                    title=f"{metric_labels[selected_metric]}: normal vs one-shoe walking"
                )
                st.plotly_chart(theme(fig_compare), use_container_width=True)
            else:
                st.warning("No valid values are available for the selected measurement.")

            st.markdown("#### Participant-level comparison")
            if shared:
                participant_summary = combined[
                    combined["Dataset_Participant"].astype(str).isin(shared)
                ].groupby(["Dataset_Participant", "Walking_condition"], as_index=False).agg(
                    Trial_Count=("Trial_File", "count"),
                    Acceleration_RMS_g=("Acceleration_RMS_g", "mean"),
                    Gyro_mean_deg_s=("Gyro_mean_deg_s", "mean"),
                    Gyro_variability_deg_s=("Gyro_SD_deg_s", "mean"),
                    Walking_duration_s=("Estimated_active_duration_s", "mean")
                )
                st.dataframe(participant_summary.round(4), use_container_width=True, hide_index=True)
                participant_metric = st.selectbox(
                    "Participant comparison measurement",
                    ["Acceleration_RMS_g", "Gyro_mean_deg_s",
                     "Gyro_variability_deg_s", "Walking_duration_s"],
                    format_func=lambda x: {
                        "Acceleration_RMS_g": "Acceleration RMS (g)",
                        "Gyro_mean_deg_s": "Mean angular velocity (°/s)",
                        "Gyro_variability_deg_s": "Angular velocity variability (°/s)",
                        "Walking_duration_s": "Walking duration (s)"
                    }[x],
                    key="walk_compare_participant_metric"
                )
                fig_subject = px.bar(
                    participant_summary, x="Dataset_Participant",
                    y=participant_metric, color="Walking_condition",
                    barmode="group", title="Mean result by participant and walking condition"
                )
                st.plotly_chart(theme(fig_subject), use_container_width=True)
            else:
                st.warning(
                    "No matching participant IDs were found in both datasets. "
                    "Overall condition summaries are shown, but participant-level paired comparison is unavailable."
                )

            st.markdown("#### Side-by-side walking signal comparison")
            st.caption(
                "Choose one trial from each condition. The two signal plots are displayed "
                "side by side to make waveform differences easier to inspect."
            )
            participant_choices = shared or sorted(
                set(combined["Dataset_Participant"].astype(str))
            )
            chosen_walk_pid = st.selectbox(
                "Select participant",
                participant_choices, key="walk_compare_signal_pid"
            )
            normal_files_for_pid = normal_result[
                normal_result["Dataset_Participant"].astype(str) == str(chosen_walk_pid)
            ]["Trial_File"].tolist()
            altered_files_for_pid = altered_result[
                altered_result["Dataset_Participant"].astype(str) == str(chosen_walk_pid)
            ]["Trial_File"].tolist()

            left_plot, right_plot = st.columns(2)
            normal_signal_df = None
            altered_signal_df = None
            with left_plot:
                st.markdown("**Normal walking**")
                if normal_files_for_pid:
                    normal_trial = st.selectbox(
                        "Normal walking trial",
                        normal_files_for_pid,
                        key="walk_compare_normal_trial"
                    )
                    normal_signal_df = normal_signals[normal_trial]
                else:
                    st.warning("No normal walking trial found for this participant.")
            with right_plot:
                st.markdown("**One-shoe walking**")
                if altered_files_for_pid:
                    altered_trial = st.selectbox(
                        "One-shoe walking trial",
                        altered_files_for_pid,
                        key="walk_compare_one_shoe_trial"
                    )
                    altered_signal_df = altered_signals[altered_trial]
                else:
                    st.warning("No one-shoe walking trial found for this participant.")

            def make_gyro_plot(signal_df, title):
                fig = go.Figure()
                for axis in GYR:
                    if axis in signal_df.columns:
                        fig.add_scatter(
                            x=signal_df["time_s"], y=signal_df[axis],
                            mode="lines", name=axis
                        )
                fig.update_layout(
                    title=title,
                    xaxis_title="Time (s)",
                    yaxis_title="Angular velocity (°/s)",
                    legend_title="Gyroscope axis",
                    margin=dict(l=10, r=10, t=55, b=10),
                    height=360
                )
                return fig

            if normal_signal_df is not None and altered_signal_df is not None:
                left_plot, right_plot = st.columns(2)
                with left_plot:
                    st.plotly_chart(
                        theme(signal_chart(normal_signal_df, "Normal walking — filtered acceleration")),
                        use_container_width=True
                    )
                    st.plotly_chart(
                        theme(make_gyro_plot(normal_signal_df, "Normal walking — gyroscope")),
                        use_container_width=True
                    )
                with right_plot:
                    st.plotly_chart(
                        theme(signal_chart(altered_signal_df, "One-shoe walking — filtered acceleration")),
                        use_container_width=True
                    )
                    st.plotly_chart(
                        theme(make_gyro_plot(altered_signal_df, "One-shoe walking — gyroscope")),
                        use_container_width=True
                    )

            st.download_button(
                "Download combined walking comparison CSV",
                add_metadata(combined, "Normal vs one-shoe walking").to_csv(index=False).encode("utf-8"),
                "normal_vs_one_shoe_walking_comparison.csv", "text/csv"
            )
            report = (
                "<html><head><meta charset='utf-8'></head><body>"
                "<h1>Normal Walking vs One-Shoe Walking Comparison</h1>"
                "<p>Normal walking uses the team-defined walking-only tug_active segment. "
                "One-shoe walking uses walk_active.</p>"
                "<p>This is an experimental comparison, not a clinical classification of abnormal gait.</p>"
                "<h2>Overall summary</h2>" + overall.to_html(index=False, border=1)
                + "<h2>Trial-level results</h2>" + combined.to_html(index=False, border=1)
                + "</body></html>"
            )
            st.download_button(
                "Download walking comparison report (HTML)",
                report.encode("utf-8"), "walking_comparison_report.html", "text/html"
            )
            if normal_errors or altered_errors:
                with st.expander("Dataset processing notes"):
                    for msg in normal_errors + altered_errors:
                        st.write(msg)
        except Exception as exc:
            st.error(f"Could not compare the two walking datasets: {exc}")
    else:
        st.info("Upload both ZIP datasets to generate the walking comparison.")


with tab_live:
    st.subheader("Live sensor monitoring")
    st.write("Connect to the XIAO MG24 Sensor 02 first. Start and stop each recording independently while keeping the Bluetooth connection active.")
    st.info("Power the sensor and enable Bluetooth on this laptop before connecting.")
    st.code("Device: XIAO_MG24_Sensor_02\nService: 1841\nIMU notify: FFF1\nCommand write: FFF2\nBattery: FFF3", language="text")

    cal_col, battery_col = st.columns(2)
    with cal_col:
        st.metric("Calibration status", "Not verified")
        st.caption("The current recording firmware does not apply the EEPROM calibration values.")
    with battery_col:
        st.metric("Battery status", "Not displayed")
        st.caption("Battery characteristic FFF3 is not decoded by the current receiver.")

    status_path = DATA_DIR / "live_ble_status.json"
    control_path = DATA_DIR / "live_ble_control.json"
    if "ble_proc" not in st.session_state:
        st.session_state.ble_proc = None
    proc = st.session_state.ble_proc
    process_running = proc is not None and proc.poll() is None

    status_data = {}
    if status_path.exists():
        try:
            status_data = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            status_data = {}
    state = status_data.get("state", "not_started")
    connected = state in ("connected", "recording") and process_running
    recording = state == "recording" and process_running

    def send_live_control(action, output=None):
        payload = {"action": action, "updated_at": time.time()}
        if output:
            payload["output"] = str(output)
        temp = control_path.with_suffix(".tmp")
        temp.write_text(json.dumps(payload), encoding="utf-8")
        temp.replace(control_path)

    st.markdown("#### Connection and recording controls")
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        if st.button("Connect Sensor", type="primary", disabled=process_running):
            if not RECEIVER.exists():
                st.error("live_ble_receiver.py is missing beside app.py.")
            else:
                status_path.unlink(missing_ok=True)
                control_path.unlink(missing_ok=True)
                command = [sys.executable, str(RECEIVER), "--status", str(status_path), "--control", str(control_path)]
                try:
                    st.session_state.ble_proc = subprocess.Popen(
                        command, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not start BLE connection: {exc}")
    with b2:
        if st.button("Start Recording", type="primary", disabled=not connected or recording):
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            live_path = DATA_DIR / f"live_imu_recording_{stamp}.csv"
            send_live_control("start", live_path)
            st.rerun()
    with b3:
        if st.button("Stop Recording", disabled=not recording):
            send_live_control("stop")
            st.rerun()
    with b4:
        if st.button("Disconnect Sensor", disabled=not process_running):
            send_live_control("disconnect")
            st.rerun()

    status_labels = {
        "not_started": "Not connected", "scanning": "Searching for sensor",
        "connecting": "Connecting", "connected": "Connected — not recording",
        "recording": "Connected — recording", "stopped": "Disconnected",
        "error": "Connection error"
    }
    status_title = status_labels.get(state, "Connection status unavailable")
    if state == "recording":
        st.success(f"🟢 {status_title}")
    elif state == "connected":
        st.success(f"🟢 {status_title}")
    elif state == "error":
        st.error(f"🔴 {status_title}: {status_data.get('message', '')}")
    elif state in ("scanning", "connecting"):
        st.info(f"🔵 {status_title}")
    else:
        st.warning(f"⚪ {status_title}")
    if status_data.get("message"):
        st.caption(status_data["message"])
    if status_data:
        st.caption(f"Last status update: {datetime.fromtimestamp(status_data.get('updated_at', time.time())).strftime('%H:%M:%S')}")

    live_name = status_data.get("recording_file")
    live_path = Path(live_name) if live_name else None
    if live_path and live_path.exists():
        st.markdown("#### Current recording")
        try:
            live = pd.read_csv(live_path)
            expected_cols = ["global_seq", "mcu_time_s", "ax", "ay", "az", "gx", "gy", "gz"]
            if all(c in live.columns for c in expected_cols) and len(live):
                for col in expected_cols:
                    live[col] = pd.to_numeric(live[col], errors="coerce")
                live = live.dropna(subset=["mcu_time_s", "ax", "ay", "az", "gx", "gy", "gz"])
                sample_count = len(live)
                duration = float(live["mcu_time_s"].max() - live["mcu_time_s"].min()) if sample_count > 1 else 0.0
                seq = live["global_seq"].dropna().astype("uint64").tolist()
                missing = sum(((int(cur) - int(prev)) & 0xFFFFFFFF) - 1 for prev, cur in zip(seq[:-1], seq[1:]) if 1 < ((int(cur) - int(prev)) & 0xFFFFFFFF) < 0x80000000)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Samples recorded", f"{sample_count:,}")
                m2.metric("Recording duration", f"{duration:.1f} s")
                m3.metric("Estimated missing samples", f"{missing:,}")
                m4.metric("Average sample rate", f"{(sample_count-1)/duration:.1f} Hz" if duration > 0 else "—")
                display = live.tail(500)
                acc_fig = go.Figure()
                for axis, label in [("ax", "X"), ("ay", "Y"), ("az", "Z")]:
                    acc_fig.add_scatter(x=display["mcu_time_s"], y=display[axis], mode="lines", name=f"Acceleration {label}")
                acc_fig.update_layout(title="Accelerometer signals", xaxis_title="Device time (s)", yaxis_title="Acceleration (g)", height=360)
                gyro_fig = go.Figure()
                for axis, label in [("gx", "X"), ("gy", "Y"), ("gz", "Z")]:
                    gyro_fig.add_scatter(x=display["mcu_time_s"], y=display[axis], mode="lines", name=f"Gyroscope {label}")
                gyro_fig.update_layout(title="Gyroscope signals", xaxis_title="Device time (s)", yaxis_title="Angular velocity (°/s)", height=360)
                left, right = st.columns(2)
                with left:
                    st.plotly_chart(theme(acc_fig), use_container_width=True)
                with right:
                    st.plotly_chart(theme(gyro_fig), use_container_width=True)
                st.dataframe(live.tail(10), use_container_width=True, hide_index=True)
                st.download_button("Download this trial CSV", live_path.read_bytes(), live_path.name, "text/csv")
            else:
                st.info("Waiting for valid IMU samples.")
        except Exception as exc:
            st.warning(f"Could not read the recording while it is being written: {exc}")
    else:
        st.info("No trial is currently being recorded. Connect the sensor, then select Start Recording.")

    if st.button("Refresh live status / data", key="refresh_live_data"):
        st.rerun()
    st.caption("Connection remains active after Stop Recording. Use Disconnect Sensor to end the BLE session. Charts show the current trial and refresh when this page reruns.")
