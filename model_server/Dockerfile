FROM python:3.10-slim

WORKDIR /app

# Copy wheels if exist (optional but speeds up build)
COPY wheels /wheels

# Install pip + all heavy libraries IN ONE RUN COMMAND
RUN pip install --upgrade pip && \
    pip install numpy==1.26.4 scikit-learn==1.7.2 xgboost==3.1.1 tensorflow-cpu==2.16.1 --no-cache-dir --find-links=/wheels

# Install your extra dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt --no-cache-dir

COPY . .

CMD ["uvicorn", "model_server.app:app", "--host", "0.0.0.0", "--port", "8000"]
