FROM python:3.11-slim

WORKDIR /app

# install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# copy lockfile and project metadata first (layer cache)
COPY pyproject.toml uv.lock ./

# install deps into system python, no venv needed in container
RUN uv sync --frozen --no-dev --no-install-project

# copy source
COPY backend/ ./backend/
COPY frontend/ ./frontend/

ENV PORT=7860

EXPOSE 7860

CMD ["uv", "run", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
