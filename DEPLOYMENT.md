# Deployment Notes

## Local Production-Style Run

Use Waitress instead of Flask's built-in development server:

```powershell
.\.venv\Scripts\activate
python -m waitress --listen=0.0.0.0:8000 wsgi:app
```

Then open:

```text
http://127.0.0.1:8000
```

## Render

1. Push the project to GitHub.
2. Create a new Web Service on Render.
3. Use these settings:

```text
Build Command: pip install -r requirements.txt
Start Command: python -m waitress --listen=0.0.0.0:$PORT wsgi:app
```

4. Make sure the `artifacts/` folder with the trained full model is available in the deployed project.

## Railway

Use the same install and start commands:

```text
pip install -r requirements.txt
python -m waitress --listen=0.0.0.0:$PORT wsgi:app
```

## Hugging Face Spaces

This project can also run on a Docker or static Python Space, but model files are large. If Space storage becomes a problem, record a short demo video or deploy on Render/Railway instead.

## Important Notes

- The webpage needs the trained full artifacts in `artifacts/`.
- CPU-only deployment is slower on first caption generation.
- The first request takes longer because both the caption model and InceptionV3 encoder need to warm up.
