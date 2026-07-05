FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ ./src/
WORKDIR /app/src
# real invocation at submission time:
#   docker run --env-file .env -v $(pwd)/tasks.jsonl:/app/src/tasks.jsonl app \
#     python3 eval.py --tasks tasks.jsonl --out answers.jsonl
CMD ["python3", "eval.py", "--dry-run"]
