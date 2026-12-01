FROM python:3.13-slim

# libgfortran5: the DUET binary (treevox/data/duet_v2.1_FF_linux.exe) is a
# dynamically linked Fortran executable and will not start without it.
RUN apt-get update && apt-get install -y \
    libexpat1 \
    libgfortran5

RUN pip install uv

COPY services/lib/ /app/lib/
COPY services/treevox/ /app/treevox/

WORKDIR /app/treevox

ENV UV_COMPILE_BYTECODE=1
RUN uv sync --locked

ENV PYTHONPATH=/app/treevox
ENV FUNCTION_TARGET=process_grid_request
ENV FUNCTION_SOURCE=treevox/main.py
ENV FUNCTION_SIGNATURE_TYPE=http
ENV CPL_MACHINE_IS_GCE=YES

# Silence gRPC's atfork warnings; multiprocessing.Pool(spawn) triggers the
# fork hook on worker startup and would otherwise spam "fork_posix.cc" /
# "ev_poll_posix.cc" lines into the logs.
ENV GRPC_VERBOSITY=ERROR
ENV GRPC_ENABLE_FORK_SUPPORT=0

ENTRYPOINT ["uv", "run", "--no-sync", "functions-framework"]
