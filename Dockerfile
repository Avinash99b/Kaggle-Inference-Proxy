# ============================================================
# Stage 1: Build the frontend (Vite/React dashboard)
# ============================================================
FROM node:24-bookworm AS builder

WORKDIR /workspace

# Install pnpm
RUN corepack enable && corepack prepare pnpm@latest --activate

# Copy Orchestrator-UI workspace files
COPY Orchestrator-UI/package.json Orchestrator-UI/pnpm-workspace.yaml Orchestrator-UI/pnpm-lock.yaml ./
COPY Orchestrator-UI/tsconfig.base.json Orchestrator-UI/tsconfig.json ./

# Copy packages required for the dashboard build
COPY Orchestrator-UI/lib/ lib/
COPY Orchestrator-UI/artifacts/dashboard/ artifacts/dashboard/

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

# Install system dependencies including supervisor and curl
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl supervisor \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies for both services
COPY Orchestrator/requirements.txt /tmp/orch_reqs.txt
COPY Proxy-Server/requirements.txt /tmp/proxy_reqs.txt
RUN pip install -r /tmp/orch_reqs.txt -r /tmp/proxy_reqs.txt && \
    playwright install chromium --with-deps

# Copy application files
COPY Orchestrator/ ./Orchestrator/
COPY Proxy-Server/ ./Proxy-Server/

# Copy the built dashboard from Stage 1
COPY --from=builder /workspace/artifacts/dashboard/dist/public ./dashboard/dist/public

# Copy supervisord config
COPY supervisord.conf /etc/supervisor/conf.d/supervisord.conf

# Setup non-root user
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/logs /app/.cache/ms-playwright \
    && chown -R appuser:appuser /app /etc/supervisor/conf.d/supervisord.conf
USER appuser

EXPOSE 8000
EXPOSE 5000

# uvicorn is used inside supervisord.conf but we set supervisord as the entrypoint
CMD ["/usr/bin/supervisord", "-c", "/etc/supervisor/conf.d/supervisord.conf"]
