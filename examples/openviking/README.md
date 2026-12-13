# OpenViking integration

`embedding.json` is the `embedding` block for `ov.conf`. Merge it into your
OpenViking config; `api_key` is required by OpenViking but ignored by this
server.

`query_param` / `document_param` make OpenViking send `input_type`, so the
server prepends the Nomic task prefixes. Do not prefix the text in OpenViking.
