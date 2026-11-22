FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PRIMER_STATE=/data/last_prefix.json LOG_DIR=/data/logs
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY primer.py qwen35_prefix.py logsetup.py ./

RUN useradd --system app && mkdir /data && chown app /data
USER app
VOLUME /data
EXPOSE 11435
CMD ["python", "primer.py"]