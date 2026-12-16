# Gemini Handwritten Answer Evaluator

This Streamlit app sends handwritten answer images to the Gemini API for
transcription and rubric-based grading. The uploaded image and extracted
answer text are sent to Google Gemini.

## Requirements

- Python 3.10 or newer
- A Gemini API key

## Windows setup

Run these commands from the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Add your Gemini API key to .env
python -m streamlit run app.py
```

Gemini handles both handwriting transcription and answer scoring; no local
OCR or scoring model needs to be downloaded or trained.

## Using the app

1. Enter the question and maximum marks.
2. Enter one rubric criterion per line, such as `Scalability - 2 marks`.
   Criterion marks must add up to the maximum and use half-mark increments.
3. Optionally enter a model answer as an additional grading reference.
4. Upload a clear PNG, JPEG, or WebP image of the handwritten answer.
5. Review and correct Gemini's transcription, then use the re-evaluation
   button if needed.

Gemini scores are provisional and require human verification. Review the
transcription, evidence, and criterion scores before using any result.

## Verify the integration

```powershell
python test_logic.py
```

This offline test checks rubric parsing and Gemini response handling with a
mock client. It does not need a Gemini API key.

## Troubleshooting

- **Gemini API key missing or request failed:** set `GEMINI_API_KEY` in `.env`
  and check network access and Gemini API availability.
- **Unclear transcription:** retake the photo with even lighting, the entire
  answer in frame, and the page as flat as possible. Correct the extracted
  text before scoring when necessary.
- **Rubric total mismatch:** the sum of criterion marks must equal Maximum
  Marks. Each criterion maximum must be a multiple of 0.5.
