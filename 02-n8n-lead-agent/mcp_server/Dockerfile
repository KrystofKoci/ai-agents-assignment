# MCP helper tools for the n8n Lead Agent (Streamable HTTP on port 8000, endpoint /mcp).
FROM python:3.13-slim

WORKDIR /app
RUN pip install --no-cache-dir uv

# Install the locked dependencies first, so this layer is cached between code changes.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev

COPY server.py ./

# Run as an unprivileged user.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["/app/.venv/bin/python", "server.py", "--http", "--host", "0.0.0.0", "--port", "8000"]
