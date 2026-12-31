FROM python:3.12.11-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    XDG_CACHE_HOME=/tmp

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 perimeter \
    && useradd --system --uid 10001 --gid perimeter --home-dir /nonexistent --shell /usr/sbin/nologin perimeter

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY assets ./assets
COPY config/perimeter.example.yaml ./config/perimeter.example.yaml

RUN pip install --no-cache-dir ".[lpr-ocr]" \
    && python -c "from pathlib import Path; from fast_plate_ocr.inference.hub import download_model; d = Path('/app/models/fast-plate-ocr/cct-s-v1-global-model'); download_model('cct-s-v1-global-model', save_directory=d)" \
    && chmod -R a+rX /app/models

ENV PLATE_OCR_CACHE_DIR=/app/models/fast-plate-ocr

USER 10001:10001

EXPOSE 8191

CMD ["python", "-m", "home_perimeter_agent.main"]
