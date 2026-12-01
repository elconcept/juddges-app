FROM debian:bookworm-slim@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl libgomp1 && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL --retry 3 'https://github.com/meilisearch/meilisearch/releases/download/v1.49.0/meilisearch-linux-amd64' -o /usr/local/bin/meilisearch \
    && echo '4b9733aedbfa9a6dc0c2b07e38a58369f713a3603a27f409e6cb40081a180e26  /usr/local/bin/meilisearch' | sha256sum -c - \
    && chmod 755 /usr/local/bin/meilisearch && meilisearch --version
WORKDIR /meili_data
ENV MEILI_HTTP_ADDR=0.0.0.0:7700 MEILI_ENV=production MEILI_NO_ANALYTICS=true
# The NAS provisioning command assigns this dedicated directory to UID/GID 1000.
USER 1000:1000
CMD ["meilisearch"]
