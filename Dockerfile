FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000
WORKDIR /app

# 1) dependencies first (cached unless requirements change)
COPY requirements-api.txt models/requirements-model.txt ./reqs/
RUN pip install --no-cache-dir -r reqs/requirements-api.txt -r reqs/requirements-model.txt

# 2) code + trained model
COPY apartment_price ./apartment_price
COPY api ./api
COPY models/model.joblib ./models/model.joblib

# run as a non-root user
RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import os,urllib.request as u; u.urlopen('http://localhost:%s/health' % os.environ['PORT'])"

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
