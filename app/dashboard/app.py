"""Streamlit web dashboard for the facial biometric attendance system.

Run with:
    streamlit run app/dashboard/app.py
"""

import streamlit as st
import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app import config
from app.auth.jwt_auth import authenticate, verify_token, create_user
from app.auth.roles import Role, check_permission
from app.utils.db import init_db

# Initialize DB on startup
init_db(str(config.DB_PATH))


def login_page() -> None:
    """Render the login page."""
    st.title("Attendance System Login")
    st.markdown("---")

    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login")

    if submitted:
        if not username or not password:
            st.error("Please enter both username and password.")
            return
        result = authenticate(str(config.DB_PATH), username, password)
        if result:
            st.session_state["token"] = result["token"]
            st.session_state["user"] = {
                "username": result["username"],
                "role": result["role"],
                "display_name": result["display_name"],
            }
            st.rerun()
        else:
            st.error("Invalid username or password.")

    st.markdown("---")
    st.caption("Default admin: create one with `python -m app.create_admin`")


def sidebar_nav(user: dict) -> str:
    """Render sidebar navigation based on user role."""
    role = Role(user["role"])

    st.sidebar.title("Attendance System")
    st.sidebar.markdown(f"**{user['display_name'] or user['username']}**")
    st.sidebar.caption(f"Role: {role.value.upper()}")

    if st.sidebar.button("Logout"):
        for key in ["token", "user"]:
            st.session_state.pop(key, None)
        st.rerun()

    st.sidebar.markdown("---")

    pages = ["Dashboard"]
    if check_permission(role, "view_all_attendance"):
        pages.append("Attendance Reports")
    if check_permission(role, "view_own_attendance"):
        pages.append("My Attendance")
    if check_permission(role, "view_analytics"):
        pages.append("Analytics")
    if check_permission(role, "enroll_student"):
        pages.append("Enrollment")
    if check_permission(role, "manage_users"):
        pages.append("User Management")

    return st.sidebar.radio("Navigation", pages)


def dashboard_page(user: dict) -> None:
    """Main dashboard overview."""
    from datetime import date
    import pandas as pd
    from app.utils.db import get_connection

    st.header("Dashboard Overview")

    today = date.today().isoformat()

    with get_connection(str(config.DB_PATH)) as conn:
        total_students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        today_events = conn.execute(
            "SELECT COUNT(DISTINCT student_id) FROM checkpoint_events WHERE DATE(timestamp) = ?",
            (today,),
        ).fetchone()[0]
        total_events = conn.execute("SELECT COUNT(*) FROM checkpoint_events").fetchone()[0]

    col1, col2, col3 = st.columns(3)
    col1.metric("Enrolled Students", total_students)
    col2.metric("Today's Check-ins", today_events)
    col3.metric("Total Events", total_events)

    st.markdown("---")
    st.subheader(f"Today's Activity — {today}")

    with get_connection(str(config.DB_PATH)) as conn:
        df = pd.read_sql_query(
            """
            SELECT student_id, checkpoint, timestamp, confidence_score
            FROM checkpoint_events
            WHERE DATE(timestamp) = ?
            ORDER BY timestamp DESC
            LIMIT 50
            """,
            conn,
            params=[today],
        )

    if df.empty:
        st.info("No checkpoint events recorded today.")
    else:
        st.dataframe(df, use_container_width=True)


def attendance_reports_page(user: dict) -> None:
    """Attendance reports for all students."""
    from datetime import date
    import pandas as pd
    from app.analytics.reporter import Reporter

    st.header("Attendance Reports")

    report_date = st.date_input("Select date", value=date.today())
    date_str = report_date.isoformat()

    reporter = Reporter(str(config.DB_PATH))
    summary = reporter.daily_summary(date_str)

    if summary.empty:
        st.warning(f"No attendance data for {date_str}")
    else:
        # Summary metrics
        total = len(summary)
        present = len(summary[summary["status"] == "present"])
        partial = len(summary[summary["status"] == "partial"])

        col1, col2, col3 = st.columns(3)
        col1.metric("Present", present, delta=None)
        col2.metric("Partial", partial)
        col3.metric("Total Students", total)

        st.dataframe(summary, use_container_width=True)

        # Export
        csv = summary.to_csv(index=False)
        st.download_button(
            "Download CSV", csv, file_name=f"attendance_{date_str}.csv", mime="text/csv"
        )

        st.markdown("---")
        st.subheader("Confusion Matrix Evaluation (Optional)")
        st.caption(
            "Upload a ground-truth CSV with columns: student_id, actual_status "
            "(values: present/partial/absent)."
        )

        truth_file = st.file_uploader(
            "Ground Truth CSV",
            type=["csv"],
            key=f"truth_csv_{date_str}",
        )

        if truth_file is not None:
            try:
                truth_df = pd.read_csv(truth_file)
                eval_result = reporter.confusion_matrix_report(date_str, truth_df)
            except Exception as exc:
                st.error(f"Unable to compute confusion matrix: {exc}")
            else:
                metrics = eval_result["overall_metrics"]

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
                c2.metric("Precision (Macro)", f"{metrics['precision_macro']:.3f}")
                c3.metric("Recall (Macro)", f"{metrics['recall_macro']:.3f}")
                c4.metric("F1 (Macro)", f"{metrics['f1_macro']:.3f}")

                st.caption(f"Evaluated samples: {eval_result['evaluated_samples']}")

                st.write("Confusion Matrix (rows = actual, columns = predicted)")
                st.dataframe(eval_result["confusion_matrix"], use_container_width=True)

                st.write("Per-Class Metrics")
                st.dataframe(eval_result["per_class_metrics"], use_container_width=True)


def my_attendance_page(user: dict) -> None:
    """Student's own attendance view."""
    import pandas as pd
    from app.utils.db import get_connection

    st.header("My Attendance")

    # Student role users see only their own data
    student_id = user["username"]

    with get_connection(str(config.DB_PATH)) as conn:
        df = pd.read_sql_query(
            """
            SELECT checkpoint, timestamp, confidence_score, status
            FROM checkpoint_events
            WHERE student_id = ?
            ORDER BY timestamp DESC
            LIMIT 100
            """,
            conn,
            params=[student_id],
        )

    if df.empty:
        st.info("No attendance records found for your account.")
    else:
        st.dataframe(df, use_container_width=True)


def analytics_page(user: dict) -> None:
    """Behavioral analytics and anomaly detection."""
    from app.analytics.feature_engineering import FeatureEngineer
    from app.analytics.anomaly_detector import AnomalyDetector

    st.header("Behavioral Analytics")

    fe = FeatureEngineer(str(config.DB_PATH))
    features = fe.build_features()

    if features.empty:
        st.warning("Not enough data for analytics. Enroll students and collect attendance first.")
        return

    st.subheader("Student Features")
    st.dataframe(features, use_container_width=True)

    st.markdown("---")
    st.subheader("Anomaly Detection")

    if len(features) < config.MIN_RECORDS_FOR_ANALYSIS:
        st.info(
            f"Need at least {config.MIN_RECORDS_FOR_ANALYSIS} student records for anomaly detection. "
            f"Currently have {len(features)}."
        )
    else:
        detector = AnomalyDetector(str(config.DB_PATH))
        results = detector.detect(features)
        if not results.empty:
            anomalies = results[results["is_anomaly"]]
            st.metric("Anomalies Detected", len(anomalies))
            if not anomalies.empty:
                st.warning("The following students show irregular attendance patterns:")
                st.dataframe(anomalies, use_container_width=True)
            else:
                st.success("No anomalies detected.")


def enrollment_page(user: dict) -> None:
    """Student enrollment management (admin only)."""
    import pandas as pd
    from app.utils.db import get_connection

    st.header("Student Enrollment")

    # Show enrolled students
    with get_connection(str(config.DB_PATH)) as conn:
        students = pd.read_sql_query(
            "SELECT student_id, name, department, enrolled_date FROM students",
            conn,
        )

    if not students.empty:
        st.subheader("Enrolled Students")
        st.dataframe(students, use_container_width=True)
    else:
        st.info("No students enrolled yet.")

    st.markdown("---")
    st.subheader("Enroll via Camera")
    st.code("python -m app.enroll --id STU001 --name \"John Doe\" --department \"CS\"", language="bash")
    st.caption("Run the enroll command in your terminal to capture a face with the camera.")


def user_management_page(user: dict) -> None:
    """User account management (admin only)."""
    import pandas as pd
    from app.utils.db import get_connection

    st.header("User Management")

    with get_connection(str(config.DB_PATH)) as conn:
        users = pd.read_sql_query(
            "SELECT username, role, display_name FROM users", conn
        )

    if not users.empty:
        st.subheader("System Users")
        st.dataframe(users, use_container_width=True)

    st.markdown("---")
    st.subheader("Create New User")

    with st.form("create_user_form"):
        new_username = st.text_input("Username")
        new_display = st.text_input("Display Name")
        new_password = st.text_input("Password", type="password")
        new_role = st.selectbox("Role", [r.value for r in Role])
        submitted = st.form_submit_button("Create User")

    if submitted:
        if not new_username or not new_password:
            st.error("Username and password are required.")
        else:
            success = create_user(
                str(config.DB_PATH),
                new_username,
                new_password,
                Role(new_role),
                new_display,
            )
            if success:
                st.success(f"User '{new_username}' created with role '{new_role}'.")
                st.rerun()
            else:
                st.error("Failed to create user. Username may already exist.")


def main() -> None:
    st.set_page_config(
        page_title="Biometric Attendance System",
        page_icon="📋",
        layout="wide",
    )

    # Check authentication
    if "user" not in st.session_state:
        login_page()
        return

    user = st.session_state["user"]

    # Verify token is still valid
    token = st.session_state.get("token", "")
    if not verify_token(token):
        st.session_state.pop("user", None)
        st.session_state.pop("token", None)
        st.warning("Session expired. Please log in again.")
        login_page()
        return

    # Navigation
    page = sidebar_nav(user)

    page_map = {
        "Dashboard": dashboard_page,
        "Attendance Reports": attendance_reports_page,
        "My Attendance": my_attendance_page,
        "Analytics": analytics_page,
        "Enrollment": enrollment_page,
        "User Management": user_management_page,
    }

    page_fn = page_map.get(page, dashboard_page)
    page_fn(user)


if __name__ == "__main__":
    main()
