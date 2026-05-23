import base64
import requests
import json
import sys
from PIL import Image

OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"
MODEL_NAME = "gemma3:4b"  # Change if you're using a different name

def show_image(image_path):
    img = Image.open(image_path)
    img.show()

def encode_image_to_base64(image_path):
    """Encodes an image file to base64 string."""
    with open(image_path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("utf-8")
    return encoded

def query_gemma3_vision(image_path, prompt=\
    "Evaluate this classroom image based on the following criteria: \
        1. Student attentiveness \
        2. Participation level \
        3. Classroom organization \
        4. Teacher engagement \
        5. Learning distractions \
    For each criterion: \
        - Give a score from 1 to 5 \
        - Explain the reason briefly \
    Then: \
        - Compute the overall classroom engagement level \
        - Classify the classroom as: \
            Highly Engaging \
            Moderately Engaging \
            Poor Learning Environment \
    Finally: \
    - Provide recommendations for improvement. \
    Do not simply identify objects. Analyze the overall learning environment and interactions in the classroom."):
    
    image_base64 = encode_image_to_base64(image_path)

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "images": [image_base64],
        "stream": False
    }

    try:
        response = requests.post(OLLAMA_ENDPOINT, json=payload)
        response.raise_for_status()
        result = response.json()
        return result.get("response", "No response text returned.")

    except requests.RequestException as e:
        return f"Request failed: {e}"

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python gemma3_vision_insight.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]
    show_image(image_path)
    insights = query_gemma3_vision(image_path)
    print("=== Classroom Evaluation ===")
    print(insights)