"""
API for Pure LLM Academic Advisor
Complete version with timeout protection, detailed logging, and error handling
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import json
import traceback
import sys
from io import StringIO

from integrated_advisor import PureLLMAdvisor
from academic_advisor import AcademicAdvisor

app = Flask(__name__)
CORS(app)

# Initialize advisors
llm_advisor = None
planner = None

print("\n🚀 Initializing API...\n")

try:
    llm_advisor = PureLLMAdvisor(
        adapter_path='./academic_advisor_adapter',
        courses_file='courses_list.csv',
        availability_file='courses_availability.csv',
        spring_2026_file='Spring_2026_Courses.csv',
        use_cpu=False
    )
    print("✅ Pure LLM Advisor loaded\n")
except Exception as e:
    print(f"❌ Failed to load LLM Advisor: {e}\n")
    print(traceback.format_exc())

try:
    planner = AcademicAdvisor(
        courses_file='courses_list.csv',
        availability_file='courses_availability.csv',
        spring_2026_file='Spring_2026_Courses.csv'
    )
    print("✅ Planner loaded\n")
except Exception as e:
    print(f"❌ Failed to load Planner: {e}\n")
    print(traceback.format_exc())


# ================================================================
# CHAT ENDPOINT (Pure LLM with Timeout)
# ================================================================

@app.route("/api/chat", methods=["POST"])
def chat():
    """
    Pure LLM chat endpoint with timeout protection
    """
    print("\n📥 CHAT REQUEST RECEIVED")

    if llm_advisor is None:
        print("❌ LLM Advisor not available")
        return jsonify({
            "status": "error",
            "message": "LLM Advisor not available. Check server logs.",
            "data": None
        }), 503

    try:
        data = request.get_json(force=True) or {}
        question = data.get("question", "").strip()

        print(f"   Question: '{question}'")

        if not question:
            print("❌ No question provided")
            return jsonify({
                "status": "error",
                "message": "Please provide a question.",
                "data": None
            }), 400

        # Get context from request
        context_str = data.get("context", "")

        # If transcript provided, convert to context
        if not context_str and "transcript_csv" in data:
            print("   Converting transcript to context...")
            transcript_df = _read_transcript_from_request(data)
            context_str = _create_student_context_from_transcript(transcript_df)
            print(f"   Context created: {len(context_str)} chars")

        print("   🤖 Sending to LLM...")

        # Add timeout protection using threading
        import threading

        response_container = {'response': None, 'error': None}

        def generate_with_timeout():
            try:
                response_container['response'] = llm_advisor.answer_question(question, context_str)
            except Exception as e:
                response_container['error'] = e

        # Start generation in separate thread
        thread = threading.Thread(target=generate_with_timeout)
        thread.daemon = True
        thread.start()

        # Wait for response with timeout (60 seconds)
        thread.join(timeout=60.0)

        if thread.is_alive():
            # Thread is still running - timeout!
            print("   ⏱️ TIMEOUT: Generation took too long")
            return jsonify({
                "status": "timeout",
                "message": "⏱️ Response generation timed out (60 seconds). This question might be too complex. Try:\n\n• Breaking it into smaller questions\n• Asking about specific courses\n• Being more specific\n\nExample: Instead of 'Tell me everything', try 'Can I take SE 301?'",
                "data": None
            }), 200  # Return 200 so frontend doesn't show error

        # Check if error occurred
        if response_container['error']:
            raise response_container['error']

        # Get response
        response = response_container['response']

        if not response:
            print("   ❌ No response generated")
            return jsonify({
                "status": "error",
                "message": "No response was generated. Please try again.",
                "data": None
            }), 500

        print(f"   ✅ Response generated ({len(response.get('message', ''))} chars)")

        # Format for frontend
        if 'message' in response:
            response['message_html'] = response['message'].replace('\n', '<br>')

        return jsonify(response)

    except Exception as e:
        print(f"❌ ERROR in chat endpoint:")
        error_trace = traceback.format_exc()
        print(error_trace)
        return jsonify({
            "status": "error",
            "message": f"Error: {str(e)}",
            "traceback": error_trace
        }), 500


# ================================================================
# PLAN ENDPOINT (Graduation Planning)
# ================================================================

@app.route("/api/plan", methods=["POST"])
def plan():
    """
    Multi-semester graduation planning with timeout protection
    """
    print("\n📋 PLAN REQUEST RECEIVED")

    if planner is None:
        print("❌ Planner not available")
        return jsonify({"error": "Planner not available. Check server logs."}), 503

    try:
        # Get request data
        data = request.get_json(force=True) or {}
        print(f"   Request keys: {list(data.keys())}")

        # Read transcript
        transcript_df = _read_transcript_from_request(data)
        print(f"   Transcript: {len(transcript_df)} courses")

        # Show semester formats (for debugging)
        if not transcript_df.empty and 'Semester_Taken' in transcript_df.columns:
            unique_semesters = transcript_df['Semester_Taken'].unique()
            print(f"   Semester formats: {unique_semesters[:3]}")  # Show first 3

        if transcript_df.empty:
            print("   ⚠️ Empty transcript - returning empty plan")
            return jsonify({
                "semester_plan": {},
                "semesters_to_graduate": 0,
                "final_credits": 0,
                "student_info": {
                    "completed_courses": [],
                    "total_credits": 0,
                    "current_semester": "Fall_2025"
                }
            })

        # Get parameters
        minor_name = data.get("minor_name")
        if isinstance(minor_name, str) and minor_name.strip().lower() in ["none", ""]:
            minor_name = None

        credits_per_semester = int(data.get("credits_per_semester", 15))
        max_semesters_ahead = int(data.get("max_semesters_ahead", 10))

        print(f"   Parameters: {credits_per_semester} cr/sem, max {max_semesters_ahead} semesters")
        if minor_name:
            print(f"   Minor: {minor_name}")

        # Generate plan with timeout
        print("   🗓️ Generating plan...")

        import threading

        result_container = {'result': None, 'error': None}

        def generate_plan_with_timeout():
            try:
                result_container['result'] = planner.plan_to_graduation(
                    transcript_df=transcript_df,
                    minor_name=minor_name,
                    credits_per_semester=credits_per_semester,
                    max_semesters_ahead=max_semesters_ahead,
                )
            except Exception as e:
                result_container['error'] = e

        # Start planning in separate thread
        thread = threading.Thread(target=generate_plan_with_timeout)
        thread.daemon = True
        thread.start()

        # Wait with timeout (30 seconds for planning)
        thread.join(timeout=30.0)

        if thread.is_alive():
            # Timeout
            print("   ⏱️ TIMEOUT: Plan generation took too long")
            return jsonify({
                "error": "Plan generation timed out. Try reducing max_semesters_ahead or simplifying the request."
            }), 500

        # Check if error occurred
        if result_container['error']:
            raise result_container['error']

        result = result_container['result']

        if not result:
            print("   ❌ No plan generated")
            return jsonify({"error": "No plan was generated"}), 500

        print(f"   ✅ Plan generated: {result.get('semesters_to_graduate', 0)} semesters")

        # Fix data types for JSON serialization
        # Convert semester_plan courses to proper format
        if 'semester_plan' in result:
            for semester, sem_data in result['semester_plan'].items():
                if 'courses' in sem_data:
                    # Ensure courses are JSON-serializable
                    sem_data['courses'] = [
                        {
                            'course_code': str(c.get('course_code', '')),
                            'course_name': str(c.get('course_name', '')),
                            'credits': int(c.get('credits', 0)),
                            'category': str(c.get('category', 'Unknown'))
                        }
                        for c in sem_data['courses']
                    ]

                # Ensure integers
                sem_data['total_credits'] = int(sem_data.get('total_credits', 0))
                sem_data['cumulative_credits'] = int(sem_data.get('cumulative_credits', 0))

        # Fix student_info
        if 'student_info' in result:
            student_info = result['student_info']

            # Convert sets to lists
            if 'completed_courses' in student_info:
                if isinstance(student_info['completed_courses'], set):
                    student_info['completed_courses'] = sorted(list(student_info['completed_courses']))
                elif isinstance(student_info['completed_courses'], list):
                    student_info['completed_courses'] = sorted(student_info['completed_courses'])

            # Ensure integers
            if 'total_credits' in student_info:
                student_info['total_credits'] = int(student_info['total_credits'])

            result['student_info'] = student_info

        # Ensure top-level integers
        result['semesters_to_graduate'] = int(result.get('semesters_to_graduate', 0))
        result['final_credits'] = int(result.get('final_credits', 0))

        print(f"   📤 Returning plan with {len(result.get('semester_plan', {}))} semesters")

        return jsonify(result)

    except Exception as e:
        print(f"\n❌ ERROR in plan endpoint:")
        print(f"   Error type: {type(e).__name__}")
        print(f"   Error message: {str(e)}")
        error_trace = traceback.format_exc()
        print(f"   Full traceback:\n{error_trace}")

        return jsonify({
            "error": str(e),
            "error_type": type(e).__name__,
            "traceback": error_trace
        }), 500


# ================================================================
# SUMMARY ENDPOINT
# ================================================================

@app.route("/api/summary", methods=["POST"])
def summary():
    """
    Get student progress summary
    """
    print("\n📊 SUMMARY REQUEST RECEIVED")

    try:
        data = request.get_json(force=True) or {}
        transcript_df = _read_transcript_from_request(data)

        if transcript_df.empty:
            print("   Empty transcript")
            return jsonify({
                "completed_courses": [],
                "total_credits": 0,
                "current_semester": "Not Started"
            })

        completed = transcript_df[transcript_df['Status'].str.lower() == 'completed']

        result = {
            "completed_courses": completed['Course_Code'].tolist(),
            "total_credits": int(completed['Credits'].sum()),
            "current_semester": completed['Semester_Taken'].iloc[-1] if not completed.empty else "Fall_2025"
        }

        print(f"   ✅ Summary: {result['total_credits']} credits, {len(result['completed_courses'])} courses")

        return jsonify(result)

    except Exception as e:
        print(f"❌ ERROR in summary endpoint:")
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


# ================================================================
# MINORS ENDPOINT
# ================================================================

@app.route("/api/minors", methods=["GET"])
def get_minors():
    """
    Get available minors
    """
    print("\n📚 MINORS REQUEST RECEIVED")

    minors = [
        {"id": "none", "name": "No Minor"},
        {"id": "business", "name": "Minor in Business Administration"},
        {"id": "math", "name": "Minor in Mathematics"}
    ]

    print(f"   ✅ Returning {len(minors)} minors")
    return jsonify(minors)


# ================================================================
# HEALTH CHECK ENDPOINT
# ================================================================

@app.route("/api/health", methods=["GET"])
def health():
    """
    Health check endpoint
    """
    status = {
        "status": "healthy",
        "llm_advisor": "loaded" if llm_advisor is not None else "not loaded",
        "planner": "loaded" if planner is not None else "not loaded"
    }

    print(f"\n💚 HEALTH CHECK: {status}")

    return jsonify(status)


# ================================================================
# HELPER FUNCTIONS
# ================================================================

def _read_transcript_from_request(data: dict) -> pd.DataFrame:
    """Parse transcript CSV from request"""
    transcript_csv = data.get("transcript_csv", "")
    if not transcript_csv:
        return pd.DataFrame()

    try:
        return pd.read_csv(StringIO(transcript_csv))
    except Exception as e:
        print(f"   ⚠️ Error parsing transcript CSV: {e}")
        return pd.DataFrame()


def _create_student_context_from_transcript(transcript_df: pd.DataFrame) -> str:
    """Convert transcript DataFrame to JSON context"""
    if transcript_df.empty:
        return ""

    try:
        completed = transcript_df[transcript_df['Status'].str.lower() == 'completed']

        context = {
            "completed_courses": completed['Course_Code'].tolist(),
            "credits_completed": int(completed['Credits'].sum()),
            "current_semester": str(completed['Semester_Taken'].iloc[-1]) if not completed.empty else "Fall_2025",
            "target_semester": "Spring_2026"
        }

        return json.dumps(context)
    except Exception as e:
        print(f"   ⚠️ Error creating context: {e}")
        return ""


# ================================================================
# ERROR HANDLERS
# ================================================================

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    print(f"\n❌ 404 ERROR: {request.path}")
    return jsonify({
        "error": "Endpoint not found",
        "path": request.path,
        "available_endpoints": [
            "/api/chat",
            "/api/plan",
            "/api/summary",
            "/api/minors",
            "/api/health"
        ]
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    print(f"\n❌ 500 INTERNAL SERVER ERROR:")
    print(traceback.format_exc())
    return jsonify({
        "error": "Internal server error",
        "message": str(error)
    }), 500


# ================================================================
# RUN SERVER
# ================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("🚀 PURE LLM ACADEMIC ADVISOR API READY")
    print("="*80 + "\n")
    print("Endpoints:")
    print("  • POST /api/chat      - Chat with LLM advisor (with timeout)")
    print("  • POST /api/plan      - Generate graduation plan (with timeout)")
    print("  • POST /api/summary   - Get student summary")
    print("  • GET  /api/minors    - Get available minors")
    print("  • GET  /api/health    - Health check")
    print("\nTimeouts:")
    print("  • Chat: 60 seconds")
    print("  • Plan: 30 seconds")
    print("\n" + "="*80 + "\n")

    # Run server
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)
