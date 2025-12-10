"""
AUIS Smart Academic Advisor - Local Testing Script
Test your fine-tuned model with LoRA adapters in PyCharm
"""

import torch
from unsloth import FastLanguageModel

# ============================================
# CONFIGURATION
# ============================================

# Path to your downloaded adapter weights (unzipped folder)
ADAPTER_PATH = "./auis_lora_adapters"  # Change this to your path

# Model settings
MAX_SEQ_LENGTH = 2048
LOAD_IN_4BIT = True  # Set False if you have enough GPU memory

# Alpaca prompt template (same as training)
ALPACA_PROMPT = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
{}"""


# ============================================
# LOAD MODEL
# ============================================

def load_auis_advisor():
    """Load the base model and apply AUIS-trained adapters"""
    print("🔄 Loading model and adapters...")
    print("=" * 60)

    # Check if CUDA is available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load model with adapters
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = ADAPTER_PATH,  # Your adapter path
        max_seq_length = MAX_SEQ_LENGTH,
        dtype = None,  # Auto-detect
        load_in_4bit = LOAD_IN_4BIT,
    )

    # Set to inference mode
    FastLanguageModel.for_inference(model)

    print("✅ Model loaded successfully!")
    print("=" * 60)

    return model, tokenizer


# ============================================
# QUERY FUNCTION
# ============================================

def ask_advisor(model, tokenizer, question, max_tokens=256, temperature=0.7):
    """
    Ask the AUIS advisor a question

    Args:
        model: Loaded model
        tokenizer: Loaded tokenizer
        question: Student's question
        max_tokens: Maximum response length
        temperature: Creativity (0.1=focused, 1.0=creative)

    Returns:
        str: Model's answer
    """
    # Format with Alpaca template
    prompt = ALPACA_PROMPT.format(
        question,  # instruction
        "",        # input (empty for most cases)
        ""         # output (to be generated)
    )

    # Tokenize
    inputs = tokenizer([prompt], return_tensors="pt")

    # Move to GPU if available
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

    # Generate response
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode response
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract only the answer part
    if "### Response:" in full_response:
        answer = full_response.split("### Response:")[-1].strip()
    else:
        answer = full_response

    return answer


# ============================================
# BATCH TESTING
# ============================================

def run_test_questions(model, tokenizer):
    """Run a batch of test questions"""
    print("\n🧪 TESTING AUIS ADVISOR")
    print("=" * 60)

    test_cases = [
        "What are the prerequisites for SE 421?",
        "How many credits do I need to graduate?",
        "I'm in semester 5 as a Spring intake student. What should I take?",
        "Can I take ITE 407 as an SE elective?",
        "What minors are available for SE students?",
        "Is SE 422 offered in Spring 2026?",
        "I have 102 credits. How many more do I need?",
        "What does SE 355 cover?",
    ]

    for i, question in enumerate(test_cases, 1):
        print(f"\n📝 Question {i}:")
        print(f"Q: {question}")
        print("-" * 60)

        answer = ask_advisor(model, tokenizer, question)

        print(f"A: {answer}")
        print("=" * 60)


# ============================================
# INTERACTIVE CHAT MODE
# ============================================

def interactive_chat(model, tokenizer):
    """Interactive chat with the advisor"""
    print("\n💬 INTERACTIVE CHAT MODE")
    print("=" * 60)
    print("Type your questions (or 'quit' to exit)")
    print("=" * 60)

    while True:
        # Get user input
        question = input("\n🎓 You: ").strip()

        # Exit commands
        if question.lower() in ['quit', 'exit', 'q', 'bye']:
            print("👋 Goodbye! Good luck with your studies!")
            break

        # Skip empty input
        if not question:
            continue

        # Get answer
        print("🤖 Advisor: ", end="", flush=True)
        answer = ask_advisor(model, tokenizer, question)
        print(answer)


# ============================================
# MAIN EXECUTION
# ============================================

def main():
    """Main execution function"""
    print("\n" + "=" * 60)
    print("  AUIS SMART ACADEMIC ADVISOR - LOCAL TEST")
    print("=" * 60)

    try:
        # Load model
        model, tokenizer = load_auis_advisor()

        # Choose mode
        print("\nSelect mode:")
        print("1. Run test questions")
        print("2. Interactive chat")
        print("3. Both")

        choice = input("\nEnter choice (1/2/3): ").strip()

        if choice == "1":
            run_test_questions(model, tokenizer)
        elif choice == "2":
            interactive_chat(model, tokenizer)
        elif choice == "3":
            run_test_questions(model, tokenizer)
            print("\n" + "=" * 60)
            interactive_chat(model, tokenizer)
        else:
            print("❌ Invalid choice. Running test questions by default.")
            run_test_questions(model, tokenizer)

        print("\n✅ Testing complete!")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nTroubleshooting:")
        print("1. Check ADAPTER_PATH points to your unzipped adapters folder")
        print("2. Ensure all dependencies are installed")
        print("3. If GPU memory error, set LOAD_IN_4BIT = True")


# ============================================
# RUN
# ============================================

if __name__ == "__main__":
    main()
