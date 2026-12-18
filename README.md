# Study assistant

## Run locally
    pip install -r requirements.txt
    export OPENAI_API_KEY=your-key
    export APP_USERS="demo:choose-a-password"
    uvicorn app:app --reload

Open http://localhost:8000, log in and attach a PDF. API docs are at /docs.

## API
    curl -N -u demo:choose-a-password -H "Content-Type: application/json" \
      -d '{"question":"What is overfitting?"}' http://localhost:8000/api/chat

## Deploy (Railway or any Docker host)
Set OPENAI_API_KEY and APP_USERS as secrets. Attach a persistent volume and set DATA_DIR
to its mount path, or documents and usage stats are lost on redeploy.

## Limits
Accounts come from an environment variable (no sign-up). Scanned PDFs need OCR, which is not included.
The usage page shows tokens; multiply by your model's current prices for cost.
