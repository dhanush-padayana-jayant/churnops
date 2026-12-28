FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY churnops ./churnops
# train at build time so the image ships with a model
RUN python -m churnops train --out /tmp/results --registry /tmp/runs
EXPOSE 5000
CMD ["gunicorn", "-b", "0.0.0.0:5000", "churnops.api:app"]
