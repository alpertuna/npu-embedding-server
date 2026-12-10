# opencode-mem integration

`config.jsonc` shows the settings for using this server as opencode-mem's
embedding endpoint.

After changing the embedding model, pooling, or task prefixes, opencode-mem
detects the embedding-fingerprint change and shows a migration banner in its
Web UI. Use the UI's re-embed action; it is the supported path. No helper script
is included here on purpose: opencode-mem's migration HTTP API is internal and
may change between versions.
