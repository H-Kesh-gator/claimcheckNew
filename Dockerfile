FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY claimcheck ./claimcheck
COPY data ./data
RUN pip install --no-cache-dir . && useradd --create-home app && mkdir /data && chown app /data
USER app
ENV CLAIMCHECK_DB=/data/claimcheck.db
VOLUME /data
EXPOSE 8000
CMD ["sh", "-c", "python -m claimcheck.ingest --sample && exec uvicorn claimcheck.api:app --host 0.0.0.0 --port 8000"]
