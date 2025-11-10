import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL_PATH = "outputs/mistral7b_fair_dpo"   # change if you saved somewhere else

def build_bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

def load_model():
    print("Loading model...")
    bnb_config = build_bnb_config()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        device_map="auto",
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
    )
    model.eval()
    return model, tokenizer

def format_prompt(user_msg):
    return f"### Instruction:\n{user_msg}\n\n### Response:\n"

def chat():
    model, tokenizer = load_model()
    print("\nqLoRA DPO model loaded. Type 'exit' to quit.\n")

    while True:
        user_msg = input("User: ").strip()
        if user_msg.lower() in ["exit","quit","bye"]:
            break

        prompt = format_prompt(user_msg)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=True,
                top_p=0.9,
                temperature=0.7,
            )

        decoded = tokenizer.decode(output[0], skip_special_tokens=True)
        # remove the prompt part
        reply = decoded.split("### Response:")[-1].strip()
        print("\nAssistant:", reply, "\n")

if __name__ == "__main__":
    chat()
