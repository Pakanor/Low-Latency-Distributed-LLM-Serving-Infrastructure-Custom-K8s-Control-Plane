# From the repository root (the build context is only this directory):
#   docker build -t llm-controlplane:dev controlplane
# Runs the router; the autoscaler Deployment overrides the command.
FROM python:3.13-slim

WORKDIR /srv

# Same versions as requirements.txt.
RUN pip install --no-cache-dir fastapi==0.141.1 httpx==0.28.1 uvicorn==0.53.0

COPY *.py chat.html controlplane/

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

USER 10001

EXPOSE 8080

CMD ["uvicorn", "--factory", "controlplane.router:create_app", "--host", "0.0.0.0", "--port", "8080"]
