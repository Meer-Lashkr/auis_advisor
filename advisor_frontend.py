import streamlit as st
import pandas as pd
import io
from academic_advisor import AcademicAdvisor  # your class above

# Page config
st.set_page_config(
    page_title="AUIS Smart Academic Advisor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1e40af;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
    }
    .success-box {
        background-color: #d1fae5;
        padding: 1rem;
        border-radius: 8px;
        border-left: 5px solid #10b981;
    }
</style>
""", unsafe_allow_html=True)

# Initialize advisor
@st.cache_resource
def load_advisor():
    return AcademicAdvisor("courses_list.csv", "courses_availability.csv")

advisor = load_advisor()

# Header
st.markdown('<h1 class="main-header">🎓 AUIS Smart Academic Advisor</h1>', unsafe_allow_html=True)
st.markdown("**Phase 1: Rule-based Course Planning & Minor Tracking**")

# Sidebar
st.sidebar.header("📊 Upload Transcript")
transcript_file = st.sidebar.file_uploader(
    "Choose CSV file (Course_Code, Credits, Status, Semester_Taken)",
    type="csv",
    help="Format: Course_Code, Credits, Status (Completed/In Progress), Semester_Taken"
)

# Sample transcript button
if st.sidebar.button("📋 Use Sample Transcript"):
    sample_data = {
        'Course_Code': ['SE 101', 'SE 102', 'MATH 151', 'ENGL 101', 'SE 201'],
        'Credits': [3, 3, 4, 3, 3],
        'Status': ['Completed', 'Completed', 'Completed', 'Completed', 'In Progress'],
        'Semester_Taken': ['Fall_2024', 'Fall_2024', 'Fall_2024', 'Fall_2024', 'Spring_2025']
    }
    transcript_df = pd.DataFrame(sample_data)
    transcript_file = io.BytesIO(transcript_df.to_csv(index=False).encode())

# Load transcript
transcript_df = None
if transcript_file is not None:
    transcript_df = pd.read_csv(transcript_file)
    st.sidebar.success(f"✅ Loaded {len(transcript_df)} courses")
    st.sidebar.dataframe(transcript_df.head(5), use_container_width=True)

# Main tabs
tab1, tab2, tab3, tab4 = st.tabs(["📈 Next Semester", "🎯 Graduation Plan", "🎓 Minor Tracker", "ℹ️ Course Search"])

# Tab 1: Next Semester Recommendations
with tab1:
    st.header("📅 Next Semester Recommendations")

    col1, col2 = st.columns([1, 3])
    with col1:
        semester_options = ['Spring_2026', 'Fall_2026', 'Spring_2027']
        target_semester = st.selectbox("Target Semester:", semester_options)

    if transcript_df is not None and not transcript_df.empty:
        with st.spinner("Computing recommendations..."):
            recs = advisor.recommend_next_semester(transcript_df, target_semester)

        # Student summary
        student_info = recs['student_info']
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Total Credits", f"{student_info['total_credits']}/120")
        with col_b:
            st.metric("Courses Completed", len(student_info['completed_courses']))
        with col_c:
            st.metric("Current Semester", student_info['current_semester'])

        # Recommendations
        st.subheader("Recommended Courses")

        major_cols = [c for c in recs['major_available'] if c['category'] == 'SE_Major_Required']
        core_cols = [c for c in recs['core_available'] if c['category'] == 'Core_Required']

        if major_cols:
            st.markdown("### 🎯 Major Required")
            for course in major_cols[:4]:
                st.markdown(f"**{course['course_code']}** - {course['course_name']} ({course['credits']} cr)")

        if core_cols:
            st.markdown("### 📚 Core Required")
            for course in core_cols[:3]:
                st.markdown(f"**{course['course_code']}** - {course['course_name']} ({course['credits']} cr)")

        # Full list
        if recs['available_courses']:
            st.markdown("---")
            df_display = pd.DataFrame(recs['available_courses'])
            st.dataframe(df_display, use_container_width=True)
        else:
            st.warning("No courses available for this semester. Try another semester.")
    else:
        st.info("👆 Upload your transcript in the sidebar to get recommendations")

# Tab 2: Graduation Plan
with tab2:
    st.header("🎓 Plan to Graduation")

    col1, col2 = st.columns([2, 1])
    with col1:
        minor_name = st.selectbox("Optional Minor:", ["None"] + list(advisor.minor_requirements.keys()))
    with col2:
        credits_per_sem = st.slider("Credits per Semester", 12, 18, 15)

    if transcript_df is not None and not transcript_df.empty:
        with st.spinner("Planning path to graduation..."):
            plan = advisor.plan_to_graduation(transcript_df, minor_name if minor_name != "None" else None, credits_per_sem)

        # Summary
        st.markdown("### 📊 Graduation Summary")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Current Credits", plan['student_info']['total_credits'])
        with col2:
            st.metric("Final Credits", plan['final_credits'])
        with col3:
            st.metric("Semesters Left", plan['semesters_to_graduate'])

        if plan['minor_progress']:
            st.markdown("### 🎓 Minor Progress")
            minor = plan['minor_progress']
            prog = f"{minor['progress_percent']:.1f}%"
            st.metric("Minor Completion", prog)
            st.markdown(f"**Completed:** {len(minor['completed_courses'])}/{minor['total_required']}")

        # Semester plan
        st.markdown("### 📅 Semester-by-Semester Plan")
        for semester, courses in plan['semester_plan'].items():
            with st.expander(f"{semester} ({courses['total_credits']} credits)"):
                course_list = [f"**{c['course_code']}** - {c['course_name']} ({c['credits']} cr)"
                               for c in courses['courses']]
                st.markdown("\n".join(course_list))
    else:
        st.info("👆 Upload transcript to see graduation plan")

# Tab 3: Minor Tracker
with tab3:
    st.header("🎓 Minor Progress Tracker")

    minor_list = list(advisor.minor_requirements.keys())
    selected_minor = st.selectbox("Select Minor Program:", minor_list)

    if transcript_df is not None and not transcript_df.empty:
        with st.spinner("Analyzing minor progress..."):
            progress = advisor.track_minor_progress(
                advisor.parse_transcript(transcript_df)['completed_courses'],
                selected_minor
            )

        if progress['valid']:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Completed", progress['completed'], delta=f"+{progress['completed']}")
            with col2:
                st.metric("Remaining", progress['remaining'])

            prog_bar = st.progress(progress['progress_percent'] / 100)
            st.success(f"**{progress['progress_percent']:.1f}% complete**")

            st.markdown("### 📋 Course Status")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**✅ Completed**")
                for course in progress['completed_courses'][:6]:
                    st.markdown(f"• {course}")
            with col2:
                st.markdown("**⏳ Remaining**")
                for course in progress['remaining_courses'][:6]:
                    st.markdown(f"• {course}")
        else:
            st.error(progress['message'])
    else:
        st.info("👆 Upload transcript to track minor progress")

# Tab 4: Course Search
with tab4:
    st.header("🔍 Course Search & Eligibility")

    search_query = st.text_input("Search courses (e.g., SE 301, Math, Core)...")

    if search_query:
        # Filter courses
        filtered = advisor.courses_df[
            advisor.courses_df['Course_Name'].str.contains(search_query, case=False, na=False) |
            advisor.courses_df['Course_Code'].str.contains(search_query.upper(), na=False)
            ]

        if not filtered.empty:
            st.dataframe(filtered[['Course_Code', 'Course_Name', 'Credit_Hours', 'Category']],
                         use_container_width=True)

            if transcript_df is not None:
                course_code = st.selectbox("Check eligibility for:", filtered['Course_Code'].tolist())
                if st.button("✅ Check Prerequisites"):
                    student_info = advisor.parse_transcript(transcript_df)
                    eligible, reason = advisor.check_prerequisites(course_code,
                                                                   student_info['completed_courses'],
                                                                   student_info['total_credits'])
                    if eligible:
                        st.success(f"✅ **{course_code}**: Eligible! ({reason})")
                    else:
                        st.error(f"❌ **{course_code}**: {reason}")
        else:
            st.warning("No courses found")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #6b7280;'>
        <p>AUIS Smart Academic Advisor | Phase 1 Demo<br>
        Team: Meer, Las, Faeq | ENGR 423</p>
    </div>
    """,
    unsafe_allow_html=True
)

