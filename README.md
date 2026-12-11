# Structured AI Query Processor

A small Python 3.12+ command-line pipeline that validates a user's question,
sends it to the OpenAI Chat Completions API, and validates the returned JSON
with Pydantic.

## Setup

1. Create and activate a virtual environment.

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies.

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Open the local `.env` file and paste your authorized API key after
   `OPENAI_API_KEY=`:

   ```dotenv
   OPENAI_API_KEY=your-api-key-here
   OPENAI_MODEL=gpt-6-luna
   ```

   Save the file after adding the key. `OPENAI_MODEL` is optional; if omitted,
   the application uses `gpt-6-luna`. Never commit `.env` or share its contents.

## Run

```powershell
python main.py
```

Enter one question when prompted. The application sends only the system
instruction and current question; it does not retain conversation history.
Questions are limited to 4,000 characters, and completions are capped at 700
tokens. This character limit is a basic input guard, not an exact token
counter.

## Validation

The application rejects blank questions, questions over 4,000 characters, and
model responses that are not valid JSON or do not match the exact
`topic`, `answer`, and `key_points` structure.

## Offline checks

```powershell
python -m py_compile main.py
python -c "from main import QueryRequest, QueryResponse, parse_query_response; QueryRequest(question='What is Pydantic?'); parse_query_response('{\"topic\":\"Pydantic\",\"answer\":\"A data validation library.\",\"key_points\":[\"Typed models\"]}')"
```
