# VizDoom needs SDL2 + a handful of audio/image libs at runtime. We use
# slim-bookworm to keep the image small and pip-install the wheel.
FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        libsdl2-2.0-0 \
        libopenal1 \
        libjpeg62-turbo \
        libpng16-16 \
        libsndfile1 \
        libgl1 \
        libglib2.0-0 \
        zlib1g \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY actions.py /app/actions.py
COPY server.py /app/server.py
COPY scenarios /app/scenarios

EXPOSE 5555

CMD ["python", "-u", "server.py"]
