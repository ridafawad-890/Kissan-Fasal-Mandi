# Kissan Fasal & Mandi
A RAG assistant for farmers in Urdu, Pashto and English, with voice input and output
and disease reference images.

## Run locally
```
pip install -r requirements.txt
python ingest.py
streamlit run app.py
```
Set `GROQ_API_KEY` in `.env` or `.streamlit/secrets.toml`. Never commit either file.

## Update the knowledge base
Add files to `data/`, run `python ingest.py`, then commit `data/` and `vectorstore/`.

## Note
Answers and images are guidance only. Confirm with a local agriculture officer.
