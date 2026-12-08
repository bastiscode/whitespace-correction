FROM python:3.12-slim

WORKDIR /wsc

COPY . .

RUN pip install --no-cache-dir -c constraints.txt ".[server]"

ENV WHITESPACE_CORRECTION_DOWNLOAD_DIR=/wsc/download
ENV WHITESPACE_CORRECTION_CACHE_DIR=/wsc/cache
ENV PYTHONWARNINGS="ignore"

ENTRYPOINT ["wsc"]
