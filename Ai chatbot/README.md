# FashionAI Chatbot

A small Flask-based chatbot that can answer fashion questions and search a CSV of products.

Quick start

1. Create a virtual environment and activate it (Windows PowerShell):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run the app:

```powershell
python app.py
```

4. Open http://127.0.0.1:5000 in your browser.

Notes and troubleshooting

- The app uses the Hugging Face `transformers` pipeline and will download model weights the first time it runs. This can be large and may require a GPU for reasonable speed.
- If you prefer not to download model weights locally, consider using the Hugging Face Inference API or OpenAI API and update `app.py` to call those endpoints instead.
- If you get errors importing `torch` on Windows, try installing a compatible build from https://pytorch.org/get-started/locally/.
- The `fashion_ai_chatbot.csv` file must exist in the project root and contain at least `product_name`, `category`, `price`, and `color` columns.

Using a remote inference API (recommended)
----------------------------------------
To avoid downloading large model weights locally, the app can call a remote inference API.
The app now checks for these environment variables and uses them in this order:

- `OPENAI_API_KEY` — if present, the app will call OpenAI's Chat Completions API (gpt-3.5-turbo).
- `HUGGINGFACE_API_KEY` — if present, the app will call the Hugging Face Inference API (a small FlanT5 model by default).

Set your API key in PowerShell like this (temporary for the session):

```powershell
$env:OPENAI_API_KEY = "sk-..."
# or
$env:HUGGINGFACE_API_KEY = "hf_..."
```

Then run the app as before. If neither key is present the app will attempt to use a local transformers model (lazy-loaded). If that also fails, the server returns a deterministic fallback reply so the chat UI still works for product searches.

Security note: don't commit your API keys to source control. For a persistent environment variable set on Windows, use `setx` or store keys in a `.env` file and load them safely.

If you'd like, I can:
- Replace the local model with an API-based approach (Hugging Face Inference API or OpenAI) and show how to store the API key safely.
- Add better NLP parsing for colors and categories (spaCy or simple regex) and more robust conversation context.
- Add unit tests for the product search functions.
