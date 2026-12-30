FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    XDG_CACHE_HOME=/tmp

RUN apt-get update && apt-get install -y --no-install-recommends \
      libavcodec60 \
      libavformat60 \
      libavutil58 \
      libswresample4 \
      libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 perimeter \
    && useradd --system --uid 10001 --gid perimeter --home-dir /nonexistent --shell /usr/sbin/nologin perimeter

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY assets ./assets
COPY config/perimeter.example.yaml ./config/perimeter.example.yaml

RUN pip install --no-cache-dir .

USER 10001:10001

EXPOSE 8191

CMD ["python", "-m", "home_perimeter_agent.main"]
