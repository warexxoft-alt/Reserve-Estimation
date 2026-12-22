FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libgl1 libosmesa6 xvfb default-jre-headless && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV SOKU_WORKDIR=/data/work
VOLUME ["/data", "/app/data/inbox"]
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.maxUploadSize=10240"]
