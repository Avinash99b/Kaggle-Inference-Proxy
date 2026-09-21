# ============================================================
# Stage 1: Build the frontend (Vite/React dashboard)
# ============================================================
FROM node:24-bookworm AS builder

WORKDIR /workspace

# Install pnpm
RUN corepack enable && corepack prepare pnpm@latest --activate

# Copy Orchestrator UI workspace files
COPY Orchestrator/ui/package.json Orchestrator/ui/pnpm-workspace.yaml Orchestrator/ui/pnpm-lock.yaml ./
COPY Orchestrator/ui/tsconfig.base.json Orchestrator/ui/tsconfig.json ./

# Copy packages required for the dashboard build
COPY Orchestrator/ui/lib/ lib/
COPY Orchestrator/ui/artifacts/dashboard/ artifacts/dashboard/

# Install dependencies and build
RUN pnpm install --frozen-lockfile

WORKDIR /workspace/lib/api-spec
RUN pnpm run codegen || true

WORKDIR /workspace
ENV BASE_PATH=/
ENV PORT=23183
RUN pnpm --filter @workspace/dashboard run build

# ============================================================
# Stage 2: Python Backend (Proxy + Orchestrator)
# ============================================================
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PLAYWRIGHT_BROWSERS_PATH=/app/.cache/ms-playwright \
    DASHBOARD_PATH=/app/dashboard/dist/public \
    ORCHESTRATOR_CONFIG_PATH=/app/orchestrator_config.json \
    KAGGLE_SESSIONS_PATH=/app/kaggle_sessions.json

WORKDIR /app

# Install system dependencies including supervisor, nginx, and curl
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl supervisor nginx \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies for both services
COPY Orchestrator/requirements.txt /tmp/orch_reqs.txt
COPY Proxy-Server/requirements.txt /tmp/proxy_reqs.txt
RUN pip install -r /tmp/orch_reqs.txt -r /tmp/proxy_reqs.txt
RUN pip install -r /tmp/orch_reqs.txt -r /tmp/proxy_reqs.txt \
 && python -m playwright install chromium \
 && python -m playwright install-deps chromium \
 && python -m playwright install --list \
 && ls -R /app/.cache/ms-playwright

# Copy application files
COPY Orchestrator/ ./Orchestrator/
COPY Proxy-Server/ ./Proxy-Server/
# Worker scripts (inferece_client.py / inference_runner_proc.py) are
# embedded into generated Kaggle notebooks via %%writefile cells, so they
# must be present in the image -- no URLs are fetched at deploy time.
COPY Proxy-Client/ ./Proxy-Client/

# Copy the built dashboard from Stage 1
COPY --from=builder /workspace/artifacts/dashboard/dist/public ./dashboard/dist/public

# Copy supervisord config
COPY supervisord.conf /etc/supervisor/conf.d/supervisord.conf

# Copy nginx config
COPY nginx.conf /etc/nginx/nginx.conf

# Setup non-root user
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/logs /app/.cache/ms-playwright /var/log/nginx /var/lib/nginx \
    && chown -R appuser:appuser /app /etc/supervisor/conf.d/supervisord.conf \
    && chown -R appuser:appuser /var/log/nginx /var/lib/nginx /etc/nginx \
    && chown -R appuser:appuser /app/.cache
USER appuser

EXPOSE 8080

# supervisord runs nginx, the proxy server, and the orchestrator
CMD ["/usr/bin/supervisord", "-c", "/etc/supervisor/conf.d/supervisord.conf"]
