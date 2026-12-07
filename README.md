# OmniStudio AI (Python FastAPI + Google Gemini)

Full-stack starter project supporting:
1. **Text -> Image** (`imagen-4.0-generate-001`)
2. **Image -> Video** (`veo-3.1-generate-preview`)
3. **Text -> Audio** (`gTTS` - English, Marathi, Hindi)

## Setup Instructions

1. Install Python 3.10+ and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Create a `.env` file from `.env.example` and add your Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey):
   ```bash
   cp .env.example .env
   ```

3. Run the server:
   ```bash
   uvicorn app:app --reload --port 8000
   ```

4. Open `http://127.0.0.1:8000` in your browser!
