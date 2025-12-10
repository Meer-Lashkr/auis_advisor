"""
api.py

Flask API exposing DegreePlanner functions:

POST /api/plan
  - Input: transcript CSV (as text), optional minor name, credits_per_semester
  - Output: JSON semester plan until graduation

POST /api/summary
  - Input: transcript CSV
  - Output: basic student info (credits, completed courses, current semester)

GET /api/minors
  - Output: available minor programs

Run:
  uvicorn-style not needed; just:

  python api.py

Then frontend can call:
  http://localhost:5000/api/plan
"""

from __future__ import annotations
from flask import Flask, request, jsonify
from flask_cors import CORS
import io
import pandas as pd

from degree_planner import DegreePlanner


app = Flask(__name__)
CORS(app)  # allow requests from browser (for your HTML/JS frontend)

# Single planner instance
planner = DegreePlanner(
    courses_file="courses_list.csv",
    availability_file="courses_availability.csv",
    total_credits_required=120,
)


def _read_transcript_from_request(json_body: dict) -> pd.DataFrame:
    """
    Expect JSON with key 'transcript_csv' containing the CSV text.
    Returns a pandas DataFrame (may be empty if not provided).
    """
    csv_text = json_body.get("transcript_csv", "")
    if not csv_text.strip():
        return pd.DataFrame(
            columns=["Course_Code", "Credits", "Status", "Semester_Taken"]
        )
    buf = io.StringIO(csv_text)
    df = pd.read_csv(buf)
    return df


@app.route("/api/summary", methods=["POST"])
def summary():
    """
    Basic summary of student's progress.

    Request JSON:
    {
      "transcript_csv": "Course_Code,Credits,Status,Semester_Taken\n..."
    }

    Response JSON:
    {
      "completed_courses": [...],
      "total_credits": int,
      "current_semester": "Fall_2024"
    }
    """
    data = request.get_json(force=True) or {}
    transcript_df = _read_transcript_from_request(data)

    info = planner.parse_transcript(transcript_df)
    # sets → lists for JSON
    info["completed_courses"] = sorted(list(info["completed_courses"]))
    return jsonify(info)


@app.route("/api/minors", methods=["GET"])
def minors():
    """
    List available minor programs and their required course codes.

    Response JSON:
    {
      "minors": [
        {
          "name": "Business Administration",
          "total_courses": 6,
          "required_courses": [...]
        },
        ...
      ]
    }
    """
    minors_list = []
    for name, cfg in planner.minor_requirements.items():
        minors_list.append(
            {
                "name": name,
                "total_courses": cfg["total_courses"],
                "required_courses": cfg["required_courses"],
            }
        )
    return jsonify({"minors": minors_list})


@app.route("/api/plan", methods=["POST"])
def plan():
    """
    Full semester-by-semester plan until graduation.

    Request JSON:
    {
      "transcript_csv": "Course_Code,Credits,Status,Semester_Taken\n...",
      "minor_name": "Business Administration",   # optional, or null
      "credits_per_semester": 15,                # optional, default 15
      "max_semesters_ahead": 10                  # optional
    }

    Response JSON:
    {
      "student_info": {...},
      "minor_progress": {...} or null,
      "semester_plan": {
        "Spring_2026": {
          "courses": [
            {
              "course_code": "SE 301",
              "course_name": "...",
              "credits": 3,
              "category": "SE_Major_Required",
              "subcategory": "..."
            },
            ...
          ],
          "total_credits": 15,
          "cumulative_credits": 90
        },
        ...
      },
      "final_credits": 120,
      "semesters_to_graduate": 5
    }
    """
    data = request.get_json(force=True) or {}
    transcript_df = _read_transcript_from_request(data)

    minor_name = data.get("minor_name")
    if isinstance(minor_name, str) and minor_name.strip().lower() == "none":
        minor_name = None

    credits_per_semester = data.get("credits_per_semester", 15)
    max_semesters_ahead = data.get("max_semesters_ahead", 10)

    result = planner.plan_to_graduation(
        transcript_df=transcript_df,
        minor_name=minor_name,
        credits_per_semester=int(credits_per_semester),
        max_semesters_ahead=int(max_semesters_ahead),
    )

    # Convert sets to lists for JSON
    student_info = result["student_info"]
    student_info["completed_courses"] = sorted(
        list(student_info["completed_courses"])
    )
    result["student_info"] = student_info

    # minor_progress is already JSON-safe

    return jsonify(result)


@app.route("/api/next-semester", methods=["POST"])
def next_semester():
    """
    Recommend courses only for a single target semester.

    Request JSON:
    {
      "transcript_csv": "Course_Code,Credits,Status,Semester_Taken\n...",
      "target_semester": "Spring_2026",
      "target_credits": 15,
      "minor_name": "Business Administration"   # optional
    }

    Response JSON:
    {
      "student_info": {...},
      "minor_progress": {...} or null,
      "target_semester": "Spring_2026",
      "selected_courses": [...],
      "total_credits": 15,
      "eligible_pool_size": 20
    }
    """
    data = request.get_json(force=True) or {}
    transcript_df = _read_transcript_from_request(data)

    target_semester = data.get("target_semester", "Spring_2026")
    target_credits = int(data.get("target_credits", 15))
    minor_name = data.get("minor_name")
    if isinstance(minor_name, str) and minor_name.strip().lower() == "none":
        minor_name = None

    result = planner.recommend_next_semester(
        transcript_df=transcript_df,
        target_semester=target_semester,
        target_credits=target_credits,
        minor_name=minor_name,
    )

    # sets → lists
    info = result["student_info"]
    info["completed_courses"] = sorted(list(info["completed_courses"]))
    result["student_info"] = info

    return jsonify(result)


if __name__ == "__main__":
    # Dev server
    app.run(host="0.0.0.0", port=5001, debug=True)
