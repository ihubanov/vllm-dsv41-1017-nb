FROM python:3.12-slim
RUN pip install --no-cache-dir "aiohttp==3.12.15"
COPY proxy.py /app/proxy.py
ENV HOME=/tmp USER=runner LOGNAME=runner PORT=8080
EXPOSE 8080
CMD ["python", "/app/proxy.py"]
