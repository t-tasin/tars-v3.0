# Base image for agent attempts. It holds tools only: no credentials, no keys, no network
# configuration. Pinned by digest (debian bookworm-slim, multi-architecture index).
FROM debian:bookworm-slim@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates git python3 nodejs npm util-linux procps \
    && npm install --global --no-audit --no-fund pnpm@9.15.9 yarn@1.22.22 prisma@5.22.0 \
    && npm cache clean --force \
    && rm -rf /var/lib/apt/lists/* /root/.npm /tmp/*

# The shims come first on PATH and refuse `prisma migrate` and `prisma db` (exit 126).
COPY shims/ /opt/tars/shims/
COPY probes/ /opt/tars/probes/
RUN chmod 0755 /opt/tars/shims/* \
    && printf '[safe]\n\tdirectory = /work\n' > /etc/gitconfig \
    && useradd --uid 10001 --user-group --no-create-home --shell /usr/sbin/nologin sandbox

# No file in the image may change the user it runs as; the probes check that none is left.
RUN find / -xdev -type f -perm /6000 -exec chmod a-s {} + \
    && mkdir -p /opt/tars/rw-canary /home/sandbox \
    && chown 10001:10001 /opt/tars/rw-canary

ENV PATH=/opt/tars/shims:/usr/local/bin:/usr/bin:/bin
ENV LANG=C.UTF-8
USER 10001:10001
WORKDIR /work
