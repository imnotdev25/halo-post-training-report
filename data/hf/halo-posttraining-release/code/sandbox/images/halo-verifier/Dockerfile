FROM docker.io/library/golang:1.25-bookworm AS go
FROM docker.io/library/rust:1.89-slim-bookworm AS rust
FROM docker.io/library/eclipse-temurin:21-jdk-jammy AS java
FROM docker.io/library/node:22-bookworm-slim
COPY --from=go /usr/local/go /usr/local/go
COPY --from=rust /usr/local/cargo /usr/local/cargo
COPY --from=rust /usr/local/rustup /usr/local/rustup
COPY --from=java /opt/java/openjdk /opt/java/openjdk
ENV CARGO_HOME=/usr/local/cargo RUSTUP_HOME=/usr/local/rustup JAVA_HOME=/opt/java/openjdk
ENV PATH=/usr/local/go/bin:/usr/local/cargo/bin:/opt/java/openjdk/bin:/usr/lib/postgresql/15/bin:$PATH
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      bash ca-certificates fish gcc git libc6-dev make postgresql-15 postgresql-client-15 python3 shellcheck sqlite3 tar \
 && rm -rf /var/lib/apt/lists/* \
 && npm install -g --ignore-scripts typescript@5.9.3 \
 && npm cache clean --force
RUN node --version && tsc --version && python3 --version && go version \
 && rustc --version && cargo --version && javac -version \
 && sqlite3 --version && postgres --version && psql --version \
 && git --version && fish --version && shellcheck --version
