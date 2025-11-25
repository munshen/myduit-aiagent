import os
import google.generativeai as genai

def list_available_models():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: GOOGLE_API_KEY not set.")
        return
    
    genai.configure(api_key=api_key)
    
    try:
        models = genai.list_models()
        print("=== AVAILABLE MODELS ===")
        for model in models:
            print(f"Name: {model.name}")
            print(f"Supported Generation Methods: {model.supported_generation_methods}")
            print(f"Description: {model.description}")
            print("---")
    except Exception as e:
        print(f"Error listing models: {e}")

if __name__ == "__main__":
    list_available_models()