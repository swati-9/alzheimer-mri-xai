# ── Base image ────────────────────────────────────────────────────────────────
FROM python:3.11-slim

# HuggingFace Spaces runs containers as non-root UID 1000
RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /home/user/app

# ── Python dependencies ───────────────────────────────────────────────────────
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# ── Application files ─────────────────────────────────────────────────────────
COPY --chown=user app.py                      .
COPY --chown=user index.html                  .
COPY --chown=user neuroscan_clinical_ui.html  .

# ── Model weights ─────────────────────────────────────────────────────────────
COPY --chown=user best_model.pth              ./best_model.pth

# ── HuggingFace Spaces port ───────────────────────────────────────────────────
EXPOSE 7860

# ── Launch via gunicorn (production-grade) ────────────────────────────────────
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--timeout", "120", "app:app"]
