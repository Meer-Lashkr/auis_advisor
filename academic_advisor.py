"""
Academic Advisor with Semester Availability Checking
Recommends courses based on prerequisites, completion status, and actual semester offerings
"""

import pandas as pd
import numpy as np
import re
from typing import Dict, List, Set, Optional


class AcademicAdvisor:
    """
    Rule-based academic advisor that checks semester availability
    """

    def __init__(self,
                 courses_file: str = 'courses_list.csv',
                 availability_file: str = 'courses_availability.csv',
                 spring_2026_file: str = 'Spring_2026_Courses.csv'):
        """
        Initialize advisor with course data and semester offerings

        Args:
            courses_file: Main course catalog (Course_Code, Course_Name, Credit_Hours, Category, Prerequisite)
            availability_file: Historical semester offerings
            spring_2026_file: Specific offerings for Spring 2026
        """
        print("📚 Initializing Academic Advisor...")

        # Load course catalog
        try:
            self.courses_df = pd.read_csv(courses_file)
            print(f"   ✅ Loaded {len(self.courses_df)} courses from catalog")
        except Exception as e:
            print(f"   ❌ Error loading {courses_file}: {e}")
            raise

        # Load availability data (optional)
        try:
            self.availability_df = pd.read_csv(availability_file)
            print(f"   ✅ Loaded semester availability data")
        except Exception as e:
            print(f"   ⚠️ No availability file found, will use Spring 2026 only")
            self.availability_df = pd.DataFrame()

        # Load Spring 2026 specific offerings
        try:
            self.spring_2026_df = pd.read_csv(spring_2026_file)
            # Ensure we have the Course_Code column
            if 'Course_Code' not in self.spring_2026_df.columns:
                # Try common alternatives
                if 'Course Code' in self.spring_2026_df.columns:
                    self.spring_2026_df.rename(columns={'Course Code': 'Course_Code'}, inplace=True)
                elif 'Code' in self.spring_2026_df.columns:
                    self.spring_2026_df.rename(columns={'Code': 'Course_Code'}, inplace=True)

            self.spring_2026_courses = set(self.spring_2026_df['Course_Code'].tolist())
            print(f"   ✅ Loaded {len(self.spring_2026_courses)} courses offered in Spring 2026")
        except Exception as e:
            print(f"   ⚠️ Error loading {spring_2026_file}: {e}")
            print("   ⚠️ Will use availability_df for Spring 2026 offerings")
            self.spring_2026_df = pd.DataFrame()
            self.spring_2026_courses = set()

        print("   ✅ Academic Advisor ready\n")

    def recommend_next_semester(self,
                                transcript_df: pd.DataFrame,
                                target_semester: str,
                                target_credits: int = 15,
                                minor_name: Optional[str] = None) -> Dict:
        """
        Recommend courses for next semester - ONLY courses actually offered

        Args:
            transcript_df: Student's completed courses (columns: Course_Code, Credits, Status, Semester_Taken)
            target_semester: e.g., "Spring_2026", "Fall_2026"
            target_credits: Target credit load (default 15)
            minor_name: Optional minor to consider

        Returns:
            Dictionary with student_info, selected_courses, and availability warnings
        """
        # Parse transcript
        if transcript_df.empty:
            completed_courses = set()
            total_credits = 0
            current_semester = "Fall_2025"
        else:
            completed = transcript_df[transcript_df['Status'].str.lower() == 'completed']
            completed_courses = set(completed['Course_Code'].tolist())
            total_credits = int(completed['Credits'].sum())
            current_semester = completed['Semester_Taken'].iloc[-1] if not completed.empty else "Fall_2025"

        student_info = {
            'completed_courses': list(completed_courses),
            'total_credits': total_credits,
            'current_semester': current_semester
        }

        # Get eligible courses
        eligible_courses = []
        not_offered = []  # Courses student could take but aren't offered
        prerequisite_blocked = []  # Courses blocked by prerequisites

        for _, row in self.courses_df.iterrows():
            course_code = row['Course_Code']

            # Skip if already completed
            if course_code in completed_courses:
                continue

            # Check prerequisites
            prereq = row.get('Prerequisite', 'None')
            prereqs_met = True
            missing_prereqs = []

            if pd.notna(prereq) and prereq != 'None':
                prereq_list = [p.strip() for p in str(prereq).split(',')]
                for p in prereq_list:
                    if p not in completed_courses:
                        prereqs_met = False
                        missing_prereqs.append(p)

                if not prereqs_met:
                    prerequisite_blocked.append({
                        'course_code': course_code,
                        'course_name': row['Course_Name'],
                        'missing_prereqs': missing_prereqs
                    })
                    continue  # Prerequisites not met

            # Check if course is offered in target semester
            is_offered = self._is_course_offered(course_code, target_semester)

            if not is_offered:
                if prereqs_met:
                    not_offered.append({
                        'course_code': course_code,
                        'course_name': row['Course_Name'],
                        'credits': int(row['Credit_Hours']),
                        'category': row.get('Category', 'Unknown')
                    })
                continue  # Not offered - skip

            # Course is eligible!
            eligible_courses.append({
                'course_code': course_code,
                'course_name': row['Course_Name'],
                'credits': int(row['Credit_Hours']),
                'category': row.get('Category', 'Unknown')
            })

        # Select courses up to target credits
        selected_courses = []
        current_credits = 0

        # Prioritize required courses
        required = [c for c in eligible_courses if 'Required' in c['category']]
        electives = [c for c in eligible_courses if 'Elective' in c['category']]

        for course in required + electives:
            if current_credits + course['credits'] <= target_credits:
                selected_courses.append(course)
                current_credits += course['credits']

        # Validate prerequisites (no course with its prereq in same semester)
        validated_courses = self._validate_prerequisites_in_semester(
            [c['course_code'] for c in selected_courses],
            completed_courses
        )

        final_courses = [c for c in selected_courses if c['course_code'] in validated_courses]

        return {
            'student_info': student_info,
            'target_semester': target_semester,
            'selected_courses': final_courses,
            'total_credits': sum(c['credits'] for c in final_courses),
            'eligible_pool_size': len(eligible_courses),
            'courses_not_offered': not_offered[:5],  # Top 5 courses not offered
            'prerequisite_blocked': prerequisite_blocked[:5],  # Top 5 blocked by prereqs
            'minor_progress': self.track_minor_progress(completed_courses, minor_name) if minor_name else None
        }

    def _is_course_offered(self, course_code: str, target_semester: str) -> bool:
        """
        Check if course is offered in target semester

        Priority:
        1. Check Spring_2026_Courses.csv if target is Spring 2026
        2. Fall back to availability_df
        3. If not found, assume offered (backward compatibility)
        """
        # If asking about Spring 2026 and we have specific data
        if 'Spring_2026' in target_semester or 'Spring 2026' in target_semester:
            if self.spring_2026_courses:
                return course_code in self.spring_2026_courses

        # Check availability dataframe
        if not self.availability_df.empty:
            avail_row = self.availability_df[self.availability_df['Course_Code'] == course_code]

            if not avail_row.empty:
                # Check if target_semester appears in any column
                for col in avail_row.columns:
                    if col == 'Course_Code':
                        continue

                    cell_value = str(avail_row[col].values[0]).strip().upper()
                    target_clean = target_semester.strip().upper().replace('_', ' ')

                    if target_clean in cell_value or cell_value in target_clean:
                        return True

                return False  # Course found but not offered this semester

        # Not found in any availability data - assume offered (backward compatibility)
        return True

    def _validate_prerequisites_in_semester(self, courses_in_semester: List[str], completed: set) -> List[str]:
        """
        Ensure courses with prerequisites aren't taken in same semester as their prereqs
        Returns validated list with proper ordering
        """
        validated = []
        semester_courses = set()

        # Sort by prerequisite depth (courses with no prereqs first)
        courses_sorted = sorted(courses_in_semester, key=lambda c: self._get_prereq_depth(c, completed))

        for course_code in courses_sorted:
            course_row = self.courses_df[self.courses_df['Course_Code'] == course_code]
            if course_row.empty:
                validated.append(course_code)
                continue

            prereq = course_row.iloc[0].get('Prerequisite', 'None')

            if pd.notna(prereq) and prereq != 'None':
                prereq_list = [p.strip() for p in str(prereq).split(',')]

                # Check if any prerequisite is in THIS semester's courses
                prereq_in_same_semester = any(p in semester_courses for p in prereq_list)

                if prereq_in_same_semester:
                    continue  # Skip - can't take with prereq

                # Check if all prerequisites are completed
                all_prereqs_met = all(p in completed for p in prereq_list)
                if not all_prereqs_met:
                    continue

            validated.append(course_code)
            semester_courses.add(course_code)

        return validated

    def _get_prereq_depth(self, course_code: str, completed: set) -> int:
        """Calculate prerequisite depth for sorting"""
        course_row = self.courses_df[self.courses_df['Course_Code'] == course_code]
        if course_row.empty:
            return 0

        prereq = course_row.iloc[0].get('Prerequisite', 'None')
        if pd.isna(prereq) or prereq == 'None':
            return 0

        prereq_list = [p.strip() for p in str(prereq).split(',')]
        if all(p in completed for p in prereq_list):
            return 1

        return 0

    def plan_to_graduation(self,
                           transcript_df: pd.DataFrame,
                           minor_name: Optional[str] = None,
                           credits_per_semester: int = 15,
                           max_semesters_ahead: int = 10) -> Dict:
        """
        Generate multi-semester plan to graduation

        Args:
            transcript_df: Student transcript
            minor_name: Optional minor to include
            credits_per_semester: Target credits per semester
            max_semesters_ahead: Maximum semesters to plan

        Returns:
            Dictionary with semester_plan, semesters_to_graduate, final_credits
        """
        # Parse current state
        if transcript_df.empty:
            completed_courses = set()
            total_credits = 0
            current_semester = "Fall_2025"
        else:
            completed = transcript_df[transcript_df['Status'].str.lower() == 'completed']
            completed_courses = set(completed['Course_Code'].tolist())
            total_credits = int(completed['Credits'].sum())

            # FIXED: Robust semester parsing
            if not completed.empty and 'Semester_Taken' in completed.columns:
                raw_semester = str(completed['Semester_Taken'].iloc[-1])
                current_semester = self._normalize_semester(raw_semester)
            else:
                current_semester = "Fall_2025"

        # FIXED: Determine next semester with better parsing
        next_semester = self._get_next_semester(current_semester)

        semester_plan = {}
        cumulative_credits = total_credits
        semesters_planned = 0

        # Simulate future semesters
        current_completed = completed_courses.copy()

        for i in range(max_semesters_ahead):
            # Stop if we have enough credits
            if cumulative_credits >= 120:
                break

            # Get recommendations for this semester
            temp_transcript = self._create_temp_transcript(current_completed, current_semester)

            recommendations = self.recommend_next_semester(
                temp_transcript,
                next_semester,
                target_credits=credits_per_semester,
                minor_name=minor_name
            )

            courses = recommendations.get('selected_courses', [])

            if not courses:
                # No more courses available
                break

            sem_credits = sum(c['credits'] for c in courses)
            cumulative_credits += sem_credits

            semester_plan[next_semester] = {
                'courses': courses,
                'total_credits': sem_credits,
                'cumulative_credits': cumulative_credits
            }

            # Update completed courses for next iteration
            for course in courses:
                current_completed.add(course['course_code'])

            semesters_planned += 1

            # Move to next semester
            next_semester = self._get_next_semester(next_semester)

        return {
            'semester_plan': semester_plan,
            'semesters_to_graduate': semesters_planned,
            'final_credits': cumulative_credits,
            'student_info': {
                'completed_courses': list(completed_courses),  # ← Convert set to list!
                'total_credits': total_credits,
                'current_semester': current_semester
            },
            'minor_progress': self.track_minor_progress(current_completed, minor_name) if minor_name else None
        }

    def _normalize_semester(self, raw_semester: str) -> str:
        """
        Normalize semester format to Fall_YYYY or Spring_YYYY

        Handles:
        - "Fall 2025" -> "Fall_2025"
        - "Spring2025" -> "Spring_2025"
        - "F2025" -> "Fall_2025"
        - "S 2025" -> "Spring_2025"
        """
        raw = str(raw_semester).strip()

        # Already in correct format
        if '_' in raw and any(term in raw for term in ['Fall', 'Spring']):
            return raw

        # Extract year (4 digits)
        year_match = re.search(r'(20\d{2})', raw)
        year = year_match.group(1) if year_match else "2025"

        # Determine semester
        raw_lower = raw.lower()
        if 'fall' in raw_lower or raw_lower.startswith('f'):
            return f"Fall_{year}"
        elif 'spring' in raw_lower or raw_lower.startswith('s'):
            return f"Spring_{year}"
        else:
            # Default to Fall if unclear
            return f"Fall_{year}"

    def _get_next_semester(self, current_semester: str) -> str:
        """
        Get the next semester after current_semester

        Fall_2025 -> Spring_2026
        Spring_2025 -> Fall_2025
        """
        try:
            # Normalize first
            current = self._normalize_semester(current_semester)

            # Parse
            parts = current.split('_')
            if len(parts) != 2:
                return "Spring_2026"  # Default fallback

            term, year_str = parts
            year = int(year_str)

            if 'Fall' in term:
                # Fall -> Spring (next calendar year)
                return f"Spring_{year + 1}"
            else:
                # Spring -> Fall (same year)
                return f"Fall_{year}"

        except Exception as e:
            print(f"   ⚠️ Error parsing semester '{current_semester}': {e}")
            return "Spring_2026"  # Safe fallback

    def _create_temp_transcript(self, completed_courses: set, current_semester: str) -> pd.DataFrame:
        """Create temporary transcript for planning simulation"""
        if not completed_courses:
            return pd.DataFrame(columns=['Course_Code', 'Credits', 'Status', 'Semester_Taken'])

        transcript_data = []
        for course_code in completed_courses:
            course_row = self.courses_df[self.courses_df['Course_Code'] == course_code]
            if not course_row.empty:
                transcript_data.append({
                    'Course_Code': course_code,
                    'Credits': int(course_row.iloc[0]['Credit_Hours']),
                    'Status': 'Completed',
                    'Semester_Taken': current_semester
                })

        return pd.DataFrame(transcript_data)

    def track_minor_progress(self, completed_courses: set, minor_name: Optional[str]) -> Optional[Dict]:
        """
        Track progress toward a minor

        Args:
            completed_courses: Set of completed course codes
            minor_name: Name of the minor

        Returns:
            Dictionary with progress info or None if minor not found
        """
        if not minor_name:
            return None

        # Define minor requirements (you can load this from a CSV too)
        minor_requirements = {
            'Minor in Business Administration': {
                'required': ['ACC 221', 'ECO 220', 'BUS 303', 'MGT 201'],
                'electives': 1,  # Choose 1 from business electives
                'total_courses': 5
            },
            'Minor in Mathematics': {
                'required': ['MTH 233', 'MTH 235', 'MTH 331', 'MTH 340', 'MTH 410'],
                'electives': 0,
                'total_courses': 5
            }
        }

        if minor_name not in minor_requirements:
            return {
                'valid': False,
                'minor_name': minor_name,
                'message': 'Minor not found'
            }

        requirements = minor_requirements[minor_name]
        required_courses = requirements['required']
        total_required = requirements['total_courses']

        completed_required = [c for c in required_courses if c in completed_courses]
        remaining = [c for c in required_courses if c not in completed_courses]

        progress_percent = (len(completed_required) / total_required) * 100

        return {
            'valid': True,
            'minor_name': minor_name,
            'total_required': total_required,
            'completed': len(completed_required),
            'remaining_courses': remaining,
            'progress_percent': progress_percent,
            'completed_courses': completed_required
        }


# Test the advisor
if __name__ == "__main__":
    advisor = AcademicAdvisor(
        courses_file='courses_list.csv',
        availability_file='courses_availability.csv',
        spring_2026_file='Spring_2026_Courses.csv'
    )

    # Create sample transcript
    sample_transcript = pd.DataFrame({
        'Course_Code': ['SE 101', 'SE 102', 'MATH 151', 'ENGL 101'],
        'Credits': [3, 3, 4, 3],
        'Status': ['Completed', 'Completed', 'Completed', 'Completed'],
        'Semester_Taken': ['Fall 2024', 'Fall 2024', 'Fall 2024', 'Fall 2024']  # ← Note: space not underscore
    })

    print("Testing next semester recommendations for Spring 2026...")
    result = advisor.recommend_next_semester(sample_transcript, 'Spring_2026', target_credits=15)

    print(f"\nRecommended courses: {len(result['selected_courses'])}")
    for course in result['selected_courses']:
        print(f"  • {course['course_code']} - {course['course_name']} ({course['credits']} cr)")

    print(f"\nCourses not offered this semester: {len(result['courses_not_offered'])}")
    for course in result['courses_not_offered'][:3]:
        print(f"  • {course['course_code']} - {course['course_name']}")

    print("\n\nTesting graduation planning...")
    plan = advisor.plan_to_graduation(sample_transcript, credits_per_semester=15)
    print(f"\nSemesters to graduate: {plan['semesters_to_graduate']}")
    print(f"Final credits: {plan['final_credits']}")

    for semester, data in plan['semester_plan'].items():
        print(f"\n{semester} ({data['total_credits']} credits):")
        for course in data['courses']:
            print(f"  • {course['course_code']} - {course['course_name']}")
