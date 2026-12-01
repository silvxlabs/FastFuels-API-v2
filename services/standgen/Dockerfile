FROM python:3.13-slim

RUN apt-get update && apt-get install -y \
    libexpat1

RUN pip install uv

COPY services/lib/ /app/lib/
COPY services/standgen/ /app/standgen/

WORKDIR /app/standgen

ENV UV_COMPILE_BYTECODE=1
RUN uv sync --locked

ENV PYTHONPATH=/app/standgen
ENV FUNCTION_TARGET=process_inventory_request
ENV FUNCTION_SOURCE=standgen/main.py
ENV FUNCTION_SIGNATURE_TYPE=http
ENV CPL_MACHINE_IS_GCE=YES

ENTRYPOINT ["uv", "run", "--no-sync", "functions-framework"]
