FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# The package; config.yaml and prompts/ sit at /app (the working dir) where the
# composition root resolves them. Compose also bind-mounts the latter two so
# tweaks apply on `restart` without an image rebuild.
COPY doomma /app/doomma
COPY config.yaml /app/config.yaml
COPY prompts /app/prompts

RUN mkdir -p /app/logs

CMD ["python", "-u", "-m", "doomma"]
