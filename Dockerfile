FROM python:3.11-slim

WORKDIR /app

# Install dependencies
RUN pip install --no-cache-dir \
    numpy \
    pandas \
    scikit-learn \
    joblib

# Copy training script
COPY train_model.py .

# Run trainer on container start — saves artifacts to /app/model_artifacts/
CMD ["python", "train_model.py"]
