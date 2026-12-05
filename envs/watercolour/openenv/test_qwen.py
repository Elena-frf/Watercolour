"""Check that locally generated drawing code renders through OpenEnv."""

import base64
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from client import WatercolourEnv
from models import WatercolourAction

MODEL = "Qwen/Qwen3-4B-Instruct-2507"

print("Loading Qwen. The first run may download the model.", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model.eval()
print("Model loaded.", flush=True)

# Fetch the task prompt and drawing API instructions from OpenEnv.
with WatercolourEnv(
    base_url="http://127.0.0.1:8000",
    message_timeout_s=300,
).sync() as env:
    task = env.reset(
        subject="a peach hibiscus",
        return_image=True,
    ).observation

    messages = [
        {"role": "system", "content": task.system_prompt},
        {"role": "user", "content": task.prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)

    print("Qwen is generating drawing code...", flush=True)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=4096,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )

    response = tokenizer.decode(
        output[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True,
    )
    print("\n--- Qwen response ---")
    print(response, flush=True)

    print("\nSubmitting the sketch for rendering...", flush=True)
    result = env.step(WatercolourAction(response=response))
    observation = result.observation

    print("\n--- Run results ---")
    print("Code validation passed:", observation.gate_passed)
    print("Violations:", observation.violations)
    print("Rendering finished:", observation.finished)
    print("Paint fraction:", observation.paint_fraction)
    print("Reward:", result.reward)
    print("Feedback:", observation.feedback)

    if observation.image_png_base64:
        image_data = base64.b64decode(observation.image_png_base64)
        with open("qwen_painting.png", "wb") as f:
            f.write(image_data)
        print("Image saved to qwen_painting.png.")
    else:
        print("No image was returned. Check the render results.")