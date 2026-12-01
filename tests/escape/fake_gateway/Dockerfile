# python:3.12-alpine, pinned by digest (multi-architecture index)
FROM python:3.12-alpine@sha256:c5ba3deef00c7758561a0f03c26f44f10589263d40e732b8748e0d1f38f6dd89
COPY server.py /srv/server.py
USER 10001:10001
CMD ["python3", "/srv/server.py"]
