FROM python:3.12-slim
WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY jar ./jar
COPY data ./data
RUN useradd --no-create-home app
USER app
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "gunicorn --workers 2 --bind 0.0.0.0:$PORT 'jar.app:create_app()'"]
