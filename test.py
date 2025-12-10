"""
Standalone Chat-based Academic Advisor using Phi-2 + LoRA

Requirements:
- microsoft/Phi-2 (downloaded automatically via HF)
- LoRA adapter folder: ./academic_advisor_adapter
- courses_list.csv, courses_availability.csv in same folder
"""

import os
import re
import torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from academic_advisor import AcademicAdvisor  # your existing class


class Phi2AdvisorChat:
    def __init__(
            self,
            base_model_name: str = "microsoft/phi-2",
            adapter_path: str = "./academic_advisor_adapter",
            courses_file: str = "courses_list.csv",
            availability_file: str = "courses_availability.csv",
    ):
        print("=" * 60)
        print("🚀 STARTING PHI-2 ACADEMIC ADVISOR CHAT")
        print("=" * 60)

        # 1) AcademicAdvisor
        print("\n📚 Loading rule-based AcademicAdvisor...")
        self.advisor = AcademicAdvisor(courses_file, availability_file)
        print("   ✅ AcademicAdvisor ready")

        # 2) Device
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            dtype = torch.float16
            print("\n💻 Device: Apple M1/M2 (MPS, fp16)")
        else:
            self.device = torch.device("cpu")
            dtype = torch.float32
            print("\n💻 Device: CPU (fp32, slower but safe)")

        # 3. Load Phi‑2 base model
        print("\n📦 Loading Phi-2 base model...")
        import os
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
        self.base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            device_map={"": self.device},
            dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            attn_implementation="eager",
        )
        print("   ✅ Base model loaded")

        # 4) Load adapter
        adapter_path = os.path.abspath(adapter_path)
        print(f"\n🔗 Loading LoRA adapter from: {adapter_path}")
        self.model = PeftModel.from_pretrained(
            self.base_model,
            adapter_path,
            local_files_only=True,
        )
        self.model.to(self.device)
        self.model.eval()
        print("   ✅ Adapter applied")

        # 5) Tokenizer
        print("\n🔡 Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_name,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        print("   ✅ Tokenizer ready")

        print("\n✅ SYSTEM READY – type your questions below.")
        print("=" * 60)

    # ---------- helpers ----------

    def _get_course_info(self, code: str):
        df = self.advisor.courses_df
        row = df[df["Course_Code"] == code].head(1)
        if row.empty:
            return None
        row = row.iloc[0]
        return {
            "code": row["Course_Code"],
            "name": row["Course_Name"],
            "credits": int(row["Credit_Hours"]),
            "prerequisite": row["Prerequisite"] if pd.notna(row["Prerequisite"]) else "None",
            "category": row["Category"],
            "subcategory": row["Subcategory"],
        }

    def _build_course_context(self, question: str) -> str:
        codes = re.findall(r"\b[A-Z]{2,4}\s*\d{3}\b", question.upper())
        parts = []

        for raw in codes:
            code = re.sub(r"\s+", " ", raw.strip())
            info = self._get_course_info(code)
            if info:
                parts.append(
                    f"- {info['code']} {info['name']} "
                    f"({info['credits']} credits, prereq: {info['prerequisite']})"
                )

        parts.append(
            f"\nProgram info: {len(self.advisor.courses_df)} total courses, "
            "120 credits required for graduation, program = Software Engineering at AUIS."
        )
        return "\n".join(parts)

    def generate_answer(self, question: str, history: list[str]) -> str:
        """
        history: list of previous user messages (strings)
        """
        context = self._build_course_context(question)

        history_block = ""
        if history:
            history_lines = [f"- {h}" for h in history[-5:]]
            history_block = "Previous questions:\n" + "\n".join(history_lines) + "\n\n"

        prompt = (
            "You are an academic advisor for the Software Engineering program at "
            "the American University of Iraq, Sulaimani (AUIS).\n\n"
            "Use the course information and program rules to answer the student's questions.\n\n"
            f"{history_block}"
            f"Course information:\n{context}\n\n"
            f"Student question: {question}\n\n"
            "Advisor answer:"
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        full = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "Advisor answer:" in full:
            return full.split("Advisor answer:")[-1].strip()
        return full.strip()

    # ---------- chat loop ----------

    def chat(self):
        print("\n💬 Chat started. Type your question.")
        print("   Commands: /quit to exit, /help for tips.\n")

        history: list[str] = []

        while True:
            try:
                user = input("👤 You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n👋 Bye!")
                break

            if not user:
                continue
            if user.lower() in {"/quit", "quit", "exit"}:
                print("👋 Bye!")
                break
            if user.lower() in {"/help", "help"}:
                print("ℹ️  Ask about courses (e.g., 'What is SE 301?'),")
                print("    planning (e.g., 'What should I take next semester?'),")
                print("    or minors (e.g., 'Can I complete the Business minor?').")
                continue

            history.append(user)
            print("🤖 Advisor: (thinking...)")
            answer = self.generate_answer(user, history)
            print("🤖 Advisor:", answer, "\n")


if __name__ == "__main__":
    chat_bot = Phi2AdvisorChat(
        base_model_name="microsoft/phi-2",
        adapter_path="./academic_advisor_adapter",  # your Phi‑2 adapter folder
        courses_file="courses_list.csv",
        availability_file="courses_availability.csv",
    )
    chat_bot.chat()
