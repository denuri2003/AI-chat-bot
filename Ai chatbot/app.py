from flask import Flask, render_template, request, jsonify
from flask import send_from_directory
from transformers import pipeline
import pandas as pd
import os
import requests
import traceback

app = Flask(__name__)

# Load the fashion products CSV and ensure string columns are not NaN to avoid .str operations failing
df = pd.read_csv("fashion_ai_chatbot.csv").fillna("")

# Lazy-load the AI chatbot model. Loading large transformer models at import
# time can cause long startup times or failures if dependencies aren't ready.
chatbot = None

def get_chatbot():
    """Return a loaded chatbot pipeline or None on failure.

    This function loads the model on first use and caches it in the module-level
    `chatbot` variable. If loading fails (missing packages, download issues),
    it returns None so the app can provide a safe fallback reply.
    """
    global chatbot
    if chatbot is not None:
        return chatbot
    try:
        # Lazy import and load the model
        from transformers import pipeline as _pipeline
        chatbot = _pipeline("text-generation", model="facebook/blenderbot-400M-distill")
        print("[INFO] Loaded chatbot model successfully.")
        return chatbot
    except Exception as e:
        # Print error to console for debugging and return None to signal fallback
        print("[WARN] Failed to load chatbot model:", e)
        return None


def generate_via_openai(system_prompt: str, user_message: str) -> str:
    """Call OpenAI Chat Completions API using the OPENAI_API_KEY env var."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return None
    url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "gpt-3.5-turbo",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        "max_tokens": 150,
        "temperature": 0.7
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        return data['choices'][0]['message']['content'].strip()
    except Exception as e:
        print("[ERROR] OpenAI API call failed:", e)
        return None


def generate_via_huggingface(system_prompt: str, user_message: str) -> str:
    """Call Hugging Face Inference API using HUGGINGFACE_API_KEY env var.

    This uses text-generation style models. Returns None on failure.
    """
    key = os.environ.get("HUGGINGFACE_API_KEY")
    if not key:
        return None
    # Use a reasonable small model for quick responses if available
    model = "google/flan-t5-small"
    url = f"https://api-inference.huggingface.co/models/{model}"
    headers = {"Authorization": f"Bearer {key}"}
    payload = {"inputs": system_prompt + " " + user_message}
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        # HF returns different shapes depending on model; handle common ones
        if isinstance(data, dict) and "error" in data:
            print("[ERROR] HF inference error:", data.get("error"))
            return None
        if isinstance(data, list) and len(data) > 0:
            if isinstance(data[0], dict) and "generated_text" in data[0]:
                return data[0]["generated_text"].strip()
            # some models return plain text in the first element
            if isinstance(data[0], str):
                return data[0].strip()
        if isinstance(data, str):
            return data.strip()
        return None
    except Exception as e:
        print("[ERROR] HuggingFace API call failed:", e)
        return None

# Home route
@app.route("/")
def home():
    # Return index.html from project root
    return send_from_directory('.', 'index.html')


@app.route('/style.css')
def style():
    return send_from_directory('.', 'style.css')


@app.errorhandler(Exception)
def handle_exception(e):
    """Return JSON instead of HTML for uncaught exceptions and print traceback to console."""
    tb = traceback.format_exc()
    # Log the traceback to the server console (helpful during development)
    print(tb)
    # Return a JSON response so the frontend can parse it
    try:
        return jsonify({"reply": "Server error", "error": str(e), "trace": tb}), 500
    except Exception:
        # As a last resort, return a simple JSON string
        return jsonify({"reply": "Server error", "error": "Unknown error"}), 500

# Helper functions for product queries
def search_products_by_category(category):
    results = df[df['category'].str.lower() == category.lower()]
    if results.empty:
        return "Sorry, no products found in this category."
    else:
        response = ""
        for _, row in results.iterrows():
            response += f"{row['product_name']} - ${row['price']} - Color: {row['color']}\n"
        return response

def recommend_product(color=None, category=None):
    results = df
    if color:
        results = results[results['color'].str.lower() == color.lower()]
    if category:
        results = results[results['category'].str.lower() == category.lower()]
    
    if results.empty:
        return "No matching products found."
    
    # Return the first 3 results
    return results.head(3)[['product_name', 'price', 'color']].to_string(index=False)

# Chat route
@app.route("/get", methods=["POST"])
def chat():
    # Safely get the user message (avoid KeyError) and normalize
    user_message = request.form.get("msg", "").strip()
    user_message_lower = user_message.lower() if user_message else ""

    # Check if the user wants to search products
    if "show me" in user_message_lower or "recommend" in user_message_lower or "find" in user_message_lower:
        # Simple logic to extract category or color (can be improved with NLP)
        category_keywords = df['category'].str.lower().unique()
        color_keywords = df['color'].str.lower().unique()

        category = next((cat for cat in category_keywords if cat in user_message_lower), None)
        color = next((col for col in color_keywords if col in user_message_lower), None)

        product_response = recommend_product(color=color, category=category)
        # Return a consistent JSON object (frontend expects a JSON response)
        return jsonify({"reply": product_response})

    # Otherwise, general AI fashion advice
    # Quick canned replies for greetings or simple requests so the UI stays responsive
    greetings = ["hi", "hello", "hey", "good morning", "good afternoon", "good evening"]
    if any(user_message_lower == g or user_message_lower.startswith(g + " ") for g in greetings):
        return jsonify({"reply": "Hi there! I'm FashionAI. I can recommend products or answer fashion questions. Try: 'recommend red dress' or 'show me jackets'."})

    # Prefer remote inference APIs if API keys are provided. Order: OpenAI -> HuggingFace -> local model
    system_prompt = "You are FashionAI, a friendly fashion and clothing business assistant. Give stylish, confident, and helpful replies about clothing and fashion."

    # 1) Try OpenAI if OPENAI_API_KEY is set
    try:
        openai_reply = generate_via_openai(system_prompt, user_message)
        if openai_reply:
            return jsonify({"reply": openai_reply})
    except Exception as e:
        print("[WARN] OpenAI generation failed:", e)

    # 2) Try Hugging Face Inference API if HUGGINGFACE_API_KEY is set
    try:
        hf_reply = generate_via_huggingface(system_prompt, user_message)
        if hf_reply:
            return jsonify({"reply": hf_reply})
    except Exception as e:
        print("[WARN] HuggingFace generation failed:", e)

    # 3) Fall back to local model if available
    model = get_chatbot()
    if model is not None:
        try:
            response = model(system_prompt + " " + user_message, max_length=100, num_return_sequences=1)
            bot_reply = response[0].get('generated_text', '') if isinstance(response, list) and response else ""
            if not bot_reply:
                bot_reply = "Sorry, I couldn't generate a reply."
        except Exception as e:
            print("[ERROR] Model inference failed:", e)
            bot_reply = "Sorry, I'm having trouble generating a response right now."
        return jsonify({"reply": bot_reply})

    # 4) If nothing is available, return deterministic fallback
    fallback = (
        "I'm temporarily unable to generate AI replies (no API key or local model). "
        "I can still search products — try 'show me [category]' or 'recommend [color]'."
    )
    return jsonify({"reply": fallback})

if __name__ == "__main__":
    # Disable the reloader to avoid multiple reloads while we're editing files.
    # The reloader can cause concurrent imports and confusing traceback output
    # during development edits on Windows. Turn it off for a more stable debug run.
    app.run(debug=True, use_reloader=False)

