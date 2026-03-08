FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    flask \
    kafka-python \
    numpy \
    scikit-learn \
    joblib

COPY app.py .
COPY templates/ templates/

CMD ["python", "app.py"]
