"""
degree_planner.py

Pure algorithmic engine for AUIS Smart Academic Advisor:
- Loads courses and availability
- Parses a student's transcript
- Recommends courses for the next semester
- Plans all future semesters until graduation (120 credits)

Dependencies:
- pandas
- courses_list.csv
- courses_availability.csv
"""

from __future__ import annotations
import pandas as pd
import re
from typing import List, Dict, Set, Tuple, Optional


class DegreePlanner:
    """
    Core academic advising engine.
    Provides:
    - parse_transcript
    - recommend_next_semester
    - plan_to_graduation
    """

    def __init__(
            self,
            courses_file: str = "courses_list.csv",
            availability_file: str = "courses_availability.csv",
            total_credits_required: int = 120,
    ):
        self.total_credits_required = total_credits_required

        # Load CSVs
        self.courses_df = pd.read_csv(courses_file)
        self.availability_df = pd.read_csv(availability_file)

        # Ensure numeric credits
        self.courses_df["Credit_Hours"] = pd.to_numeric(
            self.courses_df["Credit_Hours"], errors="coerce"
        ).fillna(0)

        # Build quick catalog
        self.course_catalog: Dict[str, Dict] = {}
        for _, row in self.courses_df.iterrows():
            code = row["Course_Code"]
            self.course_catalog[code] = {
                "name": row["Course_Name"],
                "credits": int(row["Credit_Hours"]),
                "prerequisite": row["Prerequisite"]
                if pd.notna(row["Prerequisite"])
                else "None",
                "category": row["Category"],
                "subcategory": row["Subcategory"],
            }

        # Minor requirements
        self._extract_minor_requirements()

    # ---------------- Core parsing ----------------

    def parse_transcript(self, transcript_df: pd.DataFrame) -> Dict:
        """
        Parse a student transcript DataFrame.

        Expected columns:
        - Course_Code
        - Credits
        - Status ("Completed", "In Progress", ...)
        - Semester_Taken (e.g., "Fall_2024")
        """
        if transcript_df is None or transcript_df.empty:
            return {
                "completed_courses": set(),
                "total_credits": 0,
                "current_semester": "Not Started",
            }

        if "Credits" in transcript_df.columns:
            transcript_df["Credits"] = pd.to_numeric(
                transcript_df["Credits"], errors="coerce"
            ).fillna(0)

        completed = transcript_df[
            transcript_df["Status"].str.lower() == "completed"
            ].copy()

        if completed.empty:
            return {
                "completed_courses": set(),
                "total_credits": 0,
                "current_semester": "Not Started",
            }

        completed_courses = set(completed["Course_Code"].tolist())
        total_credits = int(completed["Credits"].sum())
        current_semester = (
            completed["Semester_Taken"].iloc[-1]
            if "Semester_Taken" in completed.columns
            else "Not Started"
        )

        return {
            "completed_courses": completed_courses,
            "total_credits": total_credits,
            "current_semester": current_semester,
        }

    # ---------------- Prerequisites ----------------

    @staticmethod
    def _parse_prerequisite(prereq_string: str) -> Dict:
        """
        Parse prerequisite text into:
        - courses: list of course codes like "SE 201"
        - min_credits: numeric minimum credits if mentioned
        """
        if pd.isna(prereq_string) or str(prereq_string).strip().lower() in {
            "none",
            "",
            "see catalog",
        }:
            return {"courses": [], "min_credits": 0}

        text = str(prereq_string)
        credit_match = re.search(
            r"(\d+)\s+(?:earned\s+)?credits?", text, re.IGNORECASE
        )
        min_credits = int(credit_match.group(1)) if credit_match else 0
        course_pattern = r"\b[A-Z]{2,4}\s+\d{3}\b"
        courses = re.findall(course_pattern, text)

        return {"courses": courses, "min_credits": min_credits}

    def check_prerequisites(
            self,
            course_code: str,
            completed_courses: Set[str],
            total_credits: int,
    ) -> Tuple[bool, str]:
        """Return (eligible, reason)."""
        if course_code not in self.course_catalog:
            return False, "Course not found in catalog"

        prereq_string = self.course_catalog[course_code]["prerequisite"]
        parsed = self._parse_prerequisite(prereq_string)

        # Credit check
        if parsed["min_credits"] > total_credits:
            return False, f"Requires {parsed['min_credits']} credits"

        # Course check
        missing = [c for c in parsed["courses"] if c not in completed_courses]
        if missing:
            return False, f"Missing: {', '.join(missing)}"

        return True, "Prerequisites met"

    # ---------------- Minor programs ----------------

    def _extract_minor_requirements(self):
        """Build minor_requirements from 'Minor_Course' rows."""
        self.minor_requirements: Dict[str, Dict] = {}
        minor_rows = self.courses_df[
            self.courses_df["Category"] == "Minor_Course"
            ]

        if minor_rows.empty:
            return

        for minor_name, group in minor_rows.groupby("Subcategory"):
            self.minor_requirements[minor_name] = {
                "required_courses": group["Course_Code"].tolist(),
                "total_courses": len(group),
            }

    def track_minor_progress(
            self, completed_courses: Set[str], minor_name: str
    ) -> Dict:
        """Return progress in a given minor."""
        if minor_name not in self.minor_requirements:
            return {"valid": False, "message": f"Minor not found: {minor_name}"}

        minor_info = self.minor_requirements[minor_name]
        required = set(minor_info["required_courses"])
        completed = required.intersection(completed_courses)
        remaining = required - completed

        total = minor_info["total_courses"]
        progress_percent = (len(completed) / total * 100) if total > 0 else 0.0

        return {
            "valid": True,
            "minor_name": minor_name,
            "total_required": total,
            "completed": len(completed),
            "remaining": len(remaining),
            "completed_courses": sorted(list(completed)),
            "remaining_courses": sorted(list(remaining)),
            "progress_percent": progress_percent,
        }

    # ---------------- Eligibility & availability ----------------

    def get_eligible_courses(
            self,
            completed_courses: Set[str],
            total_credits: int,
            category_filter: Optional[str] = None,
    ) -> List[Dict]:
        """
        Return list of courses the student is eligible to take,
        optionally filtered by Category.
        """
        eligible: List[Dict] = []

        if category_filter:
            rows = self.courses_df[
                self.courses_df["Category"] == category_filter
                ]
        else:
            rows = self.courses_df

        for _, row in rows.iterrows():
            code = row["Course_Code"]

            # Skip already completed
            if code in completed_courses:
                continue

            ok, _ = self.check_prerequisites(code, completed_courses, total_credits)
            if not ok:
                continue

            eligible.append(
                {
                    "course_code": code,
                    "course_name": row["Course_Name"],
                    "credits": int(row["Credit_Hours"]),
                    "category": row["Category"],
                    "subcategory": row["Subcategory"],
                }
            )

        return eligible

    def filter_by_semester(
            self, courses: List[Dict], semester: str
    ) -> List[Dict]:
        """Filter provided courses by availability in a given semester column."""
        if semester not in self.availability_df.columns:
            return courses  # no data, assume all

        available: List[Dict] = []
        for course in courses:
            code = course["course_code"]
            row = self.availability_df[
                self.availability_df["Course_Code"] == code
                ]
            if row.empty:
                continue
            val = str(row.iloc[0][semester]).strip().lower()
            if val == "yes":
                available.append(course)

        return available

    # ---------------- Next semester recommendation ----------------

    def recommend_next_semester(
            self,
            transcript_df: pd.DataFrame,
            target_semester: str = "Spring_2026",
            target_credits: int = 15,
            minor_name: Optional[str] = None,
    ) -> Dict:
        """
        Recommend a set of courses for the next semester.

        Returns:
        {
          'student_info': {...},
          'target_semester': 'Spring_2026',
          'selected_courses': [...],
          'total_credits': int,
          'eligible_pool_size': int
        }
        """
        student = self.parse_transcript(transcript_df)
        completed = student["completed_courses"]
        total_credits = student["total_credits"]

        # Optionally compute minor progress
        minor_progress = None
        if minor_name:
            minor_progress = self.track_minor_progress(completed, minor_name)

        # 1) Build eligibility pool
        all_eligible = self.get_eligible_courses(completed, total_credits)
        available = self.filter_by_semester(all_eligible, target_semester)

        # 2) Select courses with priorities
        selected = self._select_for_semester(
            available, minor_progress, target_credits
        )
        selected_credits = sum(c["credits"] for c in selected)

        return {
            "student_info": student,
            "minor_progress": minor_progress,
            "target_semester": target_semester,
            "selected_courses": selected,
            "total_credits": selected_credits,
            "eligible_pool_size": len(available),
        }

    # ---------------- Full path to graduation ----------------

    def plan_to_graduation(
            self,
            transcript_df: pd.DataFrame,
            minor_name: Optional[str] = None,
            credits_per_semester: int = 15,
            max_semesters_ahead: int = 10,
    ) -> Dict:
        """
        Build a semester-by-semester plan until 120 credits (or max_semesters_ahead).

        Returns:
        {
          'student_info': {...},
          'minor_progress': {...} or None,
          'semester_plan': {
              'Spring_2026': {
                  'courses': [...],
                  'total_credits': int,
                  'cumulative_credits': int,
              },
              ...
          },
          'final_credits': int,
          'semesters_to_graduate': int
        }
        """
        student = self.parse_transcript(transcript_df)
        completed = set(student["completed_courses"])
        current_credits = student["total_credits"]

        # Starting semester sequence
        semesters = self._generate_semesters(
            student["current_semester"], max_semesters_ahead
        )

        # Minor progress baseline
        minor_progress = None
        if minor_name:
            minor_progress = self.track_minor_progress(completed, minor_name)

        semester_plan: Dict[str, Dict] = {}
        sim_completed = set(completed)
        sim_credits = current_credits

        for sem in semesters:
            if sim_credits >= self.total_credits_required:
                break

            # Build pool and filter
            pool = self.get_eligible_courses(sim_completed, sim_credits)
            available = self.filter_by_semester(pool, sem)

            if not available:
                continue

            selected = self._select_for_semester(
                available, minor_progress, credits_per_semester
            )
            if not selected:
                continue

            sem_credits = sum(c["credits"] for c in selected)
            for c in selected:
                sim_completed.add(c["course_code"])
            sim_credits += sem_credits

            semester_plan[sem] = {
                "courses": selected,
                "total_credits": sem_credits,
                "cumulative_credits": sim_credits,
            }

        return {
            "student_info": student,
            "minor_progress": minor_progress,
            "semester_plan": semester_plan,
            "final_credits": sim_credits,
            "semesters_to_graduate": len(semester_plan),
        }

    # ---------------- Internal helpers ----------------

    def _generate_semesters(self, current: str, num: int) -> List[str]:
        """
        Generate next `num` semesters after `current`.
        Example: current = "Fall_2024" → "Spring_2025", "Fall_2025", ...
        """
        if not current or current == "Not Started":
            current = "Fall_2025"

        try:
            if "Fall" in current:
                year = int(current.split("_")[-1])
                next_sem = f"Spring_{year + 1}"
            else:
                year = int(current.split("_")[-1])
                next_sem = f"Fall_{year}"

            semesters: List[str] = []
            for _ in range(num):
                semesters.append(next_sem)
                if "Fall" in next_sem:
                    year = int(next_sem.split("_")[-1])
                    next_sem = f"Spring_{year + 1}"
                else:
                    year = int(next_sem.split("_")[-1])
                    next_sem = f"Fall_{year}"

            return semesters
        except Exception:
            return [current]

    def _select_for_semester(
            self,
            available: List[Dict],
            minor_progress: Optional[Dict],
            target_credits: int,
    ) -> List[Dict]:
        """
        Prioritized selection:
        1) SE_Major_Required
        2) Core_Required
        3) Minor courses (if any)
        4) SE_Major_Elective + Core_Elective
        """
        selected: List[Dict] = []
        credits = 0

        def add_courses(candidates: List[Dict], limit: Optional[int] = None):
            nonlocal credits, selected
            for course in candidates:
                if limit is not None and len(selected) >= limit:
                    break
                cr = int(course.get("credits", 0))
                if cr <= 0:
                    continue
                if credits + cr <= target_credits:
                    selected.append(course)
                    credits += cr

        # 1) Major required
        major_req = [
            c for c in available if c["category"] == "SE_Major_Required"
        ]
        add_courses(major_req)

        # 2) Core required
        core_req = [c for c in available if c["category"] == "Core_Required"]
        add_courses(core_req)

        # 3) Minor
        if minor_progress and minor_progress.get("valid", False):
            minor_name = minor_progress["minor_name"]
            minor_courses = [
                c for c in available if c["subcategory"] == minor_name
            ]
            add_courses(minor_courses)

        # 4) Electives
        electives = [
            c
            for c in available
            if c["category"] in ["SE_Major_Elective", "Core_Elective"]
        ]
        add_courses(electives)

        return selected


# ----------------------------------------------------------------
# Optional: quick CLI test
# ----------------------------------------------------------------
if __name__ == "__main__":
    print("Quick test of DegreePlanner...")
    planner = DegreePlanner()

    # Example minimal transcript
    sample = pd.DataFrame(
        {
            "Course_Code": ["SE 101", "SE 102", "MATH 151"],
            "Credits": [3, 3, 4],
            "Status": ["Completed", "Completed", "Completed"],
            "Semester_Taken": ["Fall_2024", "Fall_2024", "Fall_2024"],
        }
    )

    plan = planner.plan_to_graduation(sample, minor_name=None, credits_per_semester=15)
    print("Semesters to graduate:", plan["semesters_to_graduate"])
    for sem, info in plan["semester_plan"].items():
        print(sem, "->", [c["course_code"] for c in info["courses"]])
