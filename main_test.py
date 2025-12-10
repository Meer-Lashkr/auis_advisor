# """
# PHASE 1: Testing Script
# Run this to verify your integration works
# """
#
# import json
# from integrated_advisor import IntegratedAdvisorPhi2
#
#
# def main():
#     print("\n" + "="*80)
#     print("PHASE 1 INTEGRATION TEST")
#     print("="*80)
#
#     # Initialize
#     print("\n🚀 Initializing system...")
#     advisor = IntegratedAdvisorPhi2()
#
#     # Define test cases
#     test_cases = [
#         {
#             "name": "Course Info",
#             "question": "Tell me about SE 301",
#             "context": ""
#         },
#         {
#             "name": "Course Info - Different Course",
#             "question": "What is ITE 305?",
#             "context": ""
#         },
#         {
#             "name": "Semester Planning",
#             "question": "What should I take next semester?",
#             "context": json.dumps({
#                 "credits_completed": 87,
#                 "completed_courses": ["ITE 202", "ITE 301", "ITE 303", "ITE 305", "SE 301", "SE 311", "ITS 350"],
#                 "major": "SE",
#                 "current_semester": "Fall_2025",
#                 "target_semester": "Spring_2026"
#             })
#         },
#         {
#             "name": "Graduation Planning",
#             "question": "Plan my path to graduation",
#             "context": json.dumps({
#                 "credits_completed": 75,
#                 "completed_courses": ["ITE 202", "ITE 301", "ITE 303", "ITE 305", "SE 301", "SE 311", "ITS 350"],
#                 "major": "SE"
#             })
#         },
#         {
#             "name": "Minor Tracking",
#             "question": "What's my progress in the Business minor?",
#             "context": json.dumps({
#                 "completed_courses": ["ACC 221", "ECO 220"],
#                 "credits_completed": 70
#             })
#         },
#         {
#             "name": "Course Substitution",
#             "question": "Can I take ITE 304 instead of ITE 409?",
#             "context": ""
#         },
#         {
#             "name": "Vague Question",
#             "question": "Help me plan",
#             "context": ""
#         },
#         {
#             "name": "Unknown Course",
#             "question": "Tell me about XYZ 999",
#             "context": ""
#         }
#     ]
#
#     # Run tests
#     passed = 0
#     failed = 0
#
#     print(f"\n📋 Running {len(test_cases)} tests...\n")
#
#     for i, test in enumerate(test_cases, 1):
#         print(f"\nTest {i}: {test['name']}")
#         print("-" * 80)
#
#         try:
#             response = advisor.answer_question(test['question'], test['context'])
#
#             # Check response structure
#             if all(key in response for key in ['intent', 'status', 'message']):
#                 print(f"✅ PASS")
#                 print(f"   Intent: {response['intent']}")
#                 print(f"   Status: {response['status']}")
#                 print(f"   Message preview: {response['message'][:80]}...")
#                 passed += 1
#             else:
#                 print(f"❌ FAIL - Missing keys in response")
#                 failed += 1
#
#         except Exception as e:
#             print(f"❌ FAIL - Exception: {str(e)}")
#             failed += 1
#
#     # Summary
#     print("\n" + "="*80)
#     print("TEST SUMMARY")
#     print("="*80)
#     print(f"Passed: {passed}/{len(test_cases)}")
#     print(f"Failed: {failed}/{len(test_cases)}")
#     print(f"Success Rate: {(passed/len(test_cases)*100):.1f}%")
#
#     if passed == len(test_cases):
#         print("\n✅ ALL TESTS PASSED - SYSTEM READY FOR PHASE 2!")
#     else:
#         print(f"\n⚠️ {failed} tests failed - Check errors above")
#
#     print("="*80 + "\n")
#
#
# if __name__ == "__main__":
#     main()



# main_test.py
from integrated_advisor import IntegratedAdvisorPhi2
import pandas as pd

advisor = IntegratedAdvisorPhi2(
    base_model_name="microsoft/phi-2",
    adapter_path="./academic_advisor_adapter",
    courses_file="courses_list.csv",
    availability_file="courses_availability.csv",
)

transcript = pd.read_csv("sample_student_transcript.csv")

# Example: next semester recommendations (rule-based)
plan = advisor.recommend_next_semester(transcript, "Spring_2025")
print("\nRule-based recommended major courses:")
for c in plan["major_available"][:3]:
    print(f"  {c['course_code']} - {c['course_name']}")

# Example: natural-language answer using Phi‑2
question = "Given my transcript, what should I take next semester?"
print("\nQ:", question)
print("A:", advisor.answer_question(question, transcript)[:600])
