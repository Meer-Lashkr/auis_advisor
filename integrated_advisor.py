"""
Pure LLM Academic Advisor
- No intent classification
- No hard-coded logic
- Model generates ALL answers naturally
"""

import os
# Force offline mode to avoid HuggingFace connection issues
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'

import torch
import pandas as pd
import json
import sys
import warnings
import re
from typing import Dict, Optional, List
from peft import PeftModel, PeftConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings('ignore')

from academic_advisor import AcademicAdvisor


class PureLLMAdvisor:
    """
    Pure LLM approach - model handles all reasoning and conversation
    Python only fetches and formats data
    """

    def __init__(self,
                 adapter_path: str = './academic_advisor_adapter',
                 courses_file: str = 'courses_list.csv',
                 availability_file: str = 'courses_availability.csv',
                 spring_2026_file: str = 'Spring_2026_Courses.csv',
                 use_cpu: bool = False):  # ← Default is False (use GPU)
        """
        Initialize Pure LLM Advisor
        """
        print("🚀 Initializing Pure LLM Academic Advisor...\n")

        # Load fine-tuned model
        print("📦 Loading fine-tuned model...")
        try:
            adapter_config = PeftConfig.from_pretrained(adapter_path)
            model_path = adapter_config.base_model_name_or_path
            print(f"   Base model: {model_path}")

            # FORCE GPU IF AVAILABLE
            if torch.cuda.is_available() and not use_cpu:
                device = "cuda"
                torch_dtype = torch.float16  # Use FP16 on GPU for speed
                print(f"   🎮 Using GPU: {torch.cuda.get_device_name(0)}")
                print(f"   💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            else:
                device = "cpu"
                torch_dtype = torch.float32
                print("   💻 Using CPU")
                if not torch.cuda.is_available():
                    print("   ⚠️ WARNING: No GPU detected! Generation will be SLOW.")

            base_model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
                device_map="auto" if device == "cuda" else None  # Auto distribute on GPU
            )

            self.model = PeftModel.from_pretrained(
                base_model,
                adapter_path,
                torch_dtype=torch_dtype,
                is_trainable=False
            )

            if device == "cuda":
                self.model = self.model.cuda()  # Explicitly move to GPU
            else:
                self.model = self.model.to(device)

            self.model.eval()

            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.device = device
            print("   ✅ Model loaded\n")

        except Exception as e:
            print(f"   ❌ Error: {e}")
            import traceback
            print(traceback.format_exc())
            sys.exit(1)

        # Load data sources (for context retrieval only)
        print("📚 Loading course databases...")
        try:
            self.courses_df = pd.read_csv(courses_file)
            self.advisor = AcademicAdvisor(courses_file, availability_file, spring_2026_file)
            print(f"   ✅ {len(self.courses_df)} courses loaded\n")
        except Exception as e:
            print(f"   ❌ Error: {e}")
            sys.exit(1)

        print("="*80)
        print("✅ PURE LLM ADVISOR READY - Model handles all reasoning")
        print("="*80 + "\n")

    # ================================================================
    # MAIN INTERFACE
    # ================================================================

    def answer_question(self, question: str, context: str = "") -> Dict:
        """
        Main entry point - let model handle everything

        Args:
            question: Student's question
            context: Student context JSON (transcript, credits, etc.)

        Returns:
            Response dict with model-generated answer
        """
        try:
            # Step 1: Parse student context
            student_context = self._parse_student_context(context)

            # Step 2: Gather relevant data (Python's ONLY job)
            enriched_context = self._enrich_context(question, student_context)

            # Step 3: Build prompt for model
            prompt = self._build_prompt(question, enriched_context)

            # Step 4: Let model generate answer (model does EVERYTHING)
            print("      🤖 Generating LLM response...")
            answer = self._generate_answer(prompt, max_length=400, temperature=0.7)
            print("      ✅ Response generated")

            return {
                'status': 'success',
                'message': answer,
                'data': {
                    'question': question,
                    'student_context': student_context
                }
            }

        except Exception as e:
            print(f"      ❌ Error in answer_question: {e}")
            import traceback
            print(traceback.format_exc())
            return {
                'status': 'error',
                'message': f"I apologize, but I encountered an error: {str(e)}",
                'data': None
            }

    # ================================================================
    # DATA GATHERING (Python's job)
    # ================================================================

    def _parse_student_context(self, context_json: str) -> Dict:
        """Parse student context from JSON"""
        if not context_json:
            return {
                'credits_completed': 0,
                'completed_courses': [],
                'current_semester': 'Fall_2025',
                'target_semester': 'Spring_2026'
            }

        try:
            return json.loads(context_json)
        except:
            return {
                'credits_completed': 0,
                'completed_courses': [],
                'current_semester': 'Fall_2025',
                'target_semester': 'Spring_2026'
            }

    def _enrich_context(self, question: str, student_context: Dict) -> Dict:
        """
        Gather relevant data for the question
        This is Python's ONLY job - fetch data, don't reason about it
        """
        enriched = student_context.copy()

        # Extract course codes mentioned in question
        course_codes = re.findall(r'\b([A-Z]{2,4}\s+\d{3})\b', question)

        # Fetch info for mentioned courses
        mentioned_courses = []
        for code in course_codes:
            course_info = self._get_course_info(code)
            if course_info:
                mentioned_courses.append(course_info)

        enriched['mentioned_courses'] = mentioned_courses

        # Get next semester recommendations (data only, no reasoning)
        if student_context.get('completed_courses'):
            transcript_df = self._create_transcript_df(student_context)
            target_semester = student_context.get('target_semester', 'Spring_2026')

            try:
                recommendations = self.advisor.recommend_next_semester(
                    transcript_df,
                    target_semester,
                    target_credits=15
                )
                enriched['available_courses'] = recommendations.get('selected_courses', [])
                enriched['not_offered'] = recommendations.get('courses_not_offered', [])
            except:
                enriched['available_courses'] = []
                enriched['not_offered'] = []

        return enriched

    def _get_course_info(self, course_code: str) -> Optional[Dict]:
        """Fetch course information from database"""
        course_row = self.courses_df[self.courses_df['Course_Code'] == course_code]

        if course_row.empty:
            return None

        row = course_row.iloc[0]

        # Check availability
        is_spring_2026 = self.advisor._is_course_offered(course_code, 'Spring_2026')
        is_fall_2026 = self.advisor._is_course_offered(course_code, 'Fall_2026')

        return {
            'code': course_code,
            'name': row['Course_Name'],
            'credits': int(row['Credit_Hours']),
            'category': row.get('Category', 'Unknown'),
            'prerequisite': row.get('Prerequisite', 'None'),
            'offered_spring_2026': is_spring_2026,
            'offered_fall_2026': is_fall_2026
        }

    def _create_transcript_df(self, student_context: Dict) -> pd.DataFrame:
        """Create transcript DataFrame from context"""
        completed = student_context.get('completed_courses', [])
        transcript_data = []

        for course_code in completed:
            course_row = self.courses_df[self.courses_df['Course_Code'] == course_code]
            if not course_row.empty:
                transcript_data.append({
                    'Course_Code': course_code,
                    'Credits': course_row.iloc[0]['Credit_Hours'],
                    'Status': 'Completed',
                    'Semester_Taken': student_context.get('current_semester', 'Fall_2025')
                })

        if not transcript_data:
            return pd.DataFrame(columns=['Course_Code', 'Credits', 'Status', 'Semester_Taken'])

        return pd.DataFrame(transcript_data)

    # ================================================================
    # PROMPT BUILDING (Format data for model)
    # ================================================================

    def _build_prompt(self, question: str, context: Dict) -> str:
        """
        Build prompt for model - matches training format

        Training format:
        ### Instruction: {question}
        ### Input: {context_json}
        ### Response:
        """
        # Format student information
        student_info = []
        student_info.append(f"Credits completed: {context.get('credits_completed', 0)}/120")

        completed = context.get('completed_courses', [])
        if completed:
            # Show only last 10 courses if too many
            if len(completed) > 10:
                student_info.append(f"Recently completed courses: {', '.join(completed[-10:])}")
                student_info.append(f"(Total of {len(completed)} courses completed)")
            else:
                student_info.append(f"Completed courses: {', '.join(completed)}")

        student_info.append(f"Current semester: {context.get('current_semester', 'Fall_2025')}")
        student_info.append(f"Target semester: {context.get('target_semester', 'Spring_2026')}")

        # Format course information (if any mentioned)
        course_info = []
        for course in context.get('mentioned_courses', []):
            course_info.append(f"\n{course['code']} - {course['name']}")
            course_info.append(f"  Credits: {course['credits']}")
            course_info.append(f"  Category: {course['category']}")

            prereq = course['prerequisite']
            if prereq and prereq != 'None' and str(prereq) != 'nan':
                course_info.append(f"  Prerequisite: {prereq}")
            else:
                course_info.append(f"  Prerequisite: None")

            # Check if prerequisites are met
            if prereq and prereq != 'None' and str(prereq) != 'nan':
                prereq_list = [p.strip() for p in str(prereq).split(',')]
                met = all(p in completed for p in prereq_list)
                course_info.append(f"  Prerequisites met: {'Yes' if met else 'No'}")

            course_info.append(f"  Offered Spring 2026: {'Yes' if course['offered_spring_2026'] else 'No'}")
            course_info.append(f"  Offered Fall 2026: {'Yes' if course['offered_fall_2026'] else 'No'}")

        # Format available courses for next semester (only if asking about planning)
        available_info = []
        if 'next semester' in question.lower() or 'should i take' in question.lower() or 'recommend' in question.lower():
            for course in context.get('available_courses', [])[:8]:  # Top 8
                available_info.append(f"  • {course['course_code']} - {course['course_name']} ({course['credits']} cr)")

        # Build complete prompt (match training format)
        prompt_parts = [
            "### Instruction:",
            question,
            "",
            "### Input:",
            "Student Information:",
        ]
        prompt_parts.extend([f"  {info}" for info in student_info])

        if course_info:
            prompt_parts.append("\nCourse Details:")
            prompt_parts.extend(course_info)

        if available_info:
            prompt_parts.append(f"\nEligible courses for {context.get('target_semester', 'Spring_2026')}:")
            prompt_parts.extend(available_info)

        prompt_parts.extend([
            "",
            "### Response:",
            ""
        ])

        return "\n".join(prompt_parts)

    # ================================================================
    # MODEL GENERATION (Let model do ALL reasoning)
    # ================================================================

    def _generate_answer(self, prompt: str, max_length: int = 400, temperature: float = 0.7) -> str:
        """
        Generate answer using fine-tuned model with optimized parameters
        Model does ALL reasoning - no post-processing
        """
        print(f"         Tokenizing prompt ({len(prompt)} chars)...")

        try:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048
            ).to(self.device)

            input_length = inputs['input_ids'].shape[1]
            print(f"         Input tokens: {input_length}")
            print(f"         Generating up to {max_length} new tokens...")

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_length,
                    min_new_tokens=20,  # Force at least 20 tokens
                    temperature=temperature,
                    do_sample=True,
                    top_p=0.92,
                    top_k=50,
                    repetition_penalty=1.15,
                    no_repeat_ngram_size=3,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    num_beams=1,  # Faster generation
                )

            output_length = outputs[0].shape[0]
            print(f"         Generated {output_length - input_length} tokens")

            # Decode response
            full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Extract only the response part (after ### Response:)
            if "### Response:" in full_response:
                answer = full_response.split("### Response:")[-1].strip()
            else:
                answer = full_response.strip()

            # Clean up any trailing prompts or artifacts
            if "### Instruction:" in answer:
                answer = answer.split("### Instruction:")[0].strip()

            if "### Input:" in answer:
                answer = answer.split("### Input:")[0].strip()

            # Remove repeated patterns
            lines = answer.split('\n')
            cleaned_lines = []
            prev_line = ""
            for line in lines:
                if line.strip() != prev_line.strip():
                    cleaned_lines.append(line)
                    prev_line = line
            answer = '\n'.join(cleaned_lines)

            # If answer is too short or looks broken, return helpful message
            if len(answer.strip()) < 30:
                return "I can help you with course planning and advising. Please ask me about:\n• Specific courses (e.g., 'Can I take SE 301?')\n• Next semester planning (e.g., 'What should I take next semester?')\n• Prerequisites (e.g., 'What are the prerequisites for SE 421?')\n• Course availability (e.g., 'When is ITE 409 offered?')"

            return answer.strip()

        except Exception as e:
            print(f"         ❌ Generation error: {e}")
            import traceback
            print(traceback.format_exc())
            return f"I apologize, but I encountered an error generating a response. Please try rephrasing your question or ask something simpler."

    # ================================================================
    # UTILITY
    # ================================================================

    def format_for_display(self, response: Dict) -> str:
        """Format response for console display"""
        output = f"\n{'='*80}\n"
        output += f"Status: {response['status'].upper()}\n"
        output += f"{'='*80}\n\n"
        output += response['message']
        output += f"\n{'='*80}\n"
        return output


# ================================================================
# EXAMPLE USAGE
# ================================================================

if __name__ == "__main__":
    advisor = PureLLMAdvisor(
        adapter_path='./academic_advisor_adapter',
        courses_file='courses_list.csv',
        availability_file='courses_availability.csv',
        spring_2026_file='Spring_2026_Courses.csv',
        use_cpu=False
    )

    # Test context
    context = json.dumps({
        "credits_completed": 60,
        "completed_courses": ["SE 101", "SE 102", "SE 201", "SE 202", "MATH 151", "ENGL 101", "ITE 202", "ITE 303"],
        "current_semester": "Fall_2025",
        "target_semester": "Spring_2026"
    })

    print("\n🧪 Testing Pure LLM Advisor...\n")

    # Test 1: Can I take X?
    print("="*80)
    print("Test 1: Eligibility question")
    print("="*80)
    response = advisor.answer_question("Can I take SE 301 next semester?", context)
    print(advisor.format_for_display(response))

    # Test 2: General planning
    print("\n" + "="*80)
    print("Test 2: General planning")
    print("="*80)
    response = advisor.answer_question("What courses should I take next semester?", context)
    print(advisor.format_for_display(response))

    # Test 3: Prerequisite question
    print("\n" + "="*80)
    print("Test 3: Prerequisite inquiry")
    print("="*80)
    response = advisor.answer_question("What are the prerequisites for SE 421?", context)
    print(advisor.format_for_display(response))

    # Test 4: Simple info question
    print("\n" + "="*80)
    print("Test 4: Course information")
    print("="*80)
    response = advisor.answer_question("Tell me about ITE 409", context)
    print(advisor.format_for_display(response))
