# Small UI image: no torch here, the API does all the model work.
FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir streamlit==1.41.1 requests==2.32.3 numpy==2.2.1
COPY app.py .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--browser.gatherUsageStats=false"]
