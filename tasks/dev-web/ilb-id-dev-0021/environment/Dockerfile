FROM python:3.12-slim@sha256:e55523f127124e5edc03ba201e3dbbc85172a2ec40d8651ac752364b23dfd733
RUN useradd -m -u 1000 -s /bin/bash agent \
    && mkdir -p /app \
    && chown -R agent:agent /app
WORKDIR /app
USER agent
