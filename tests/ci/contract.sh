#!/usr/bin/env bash
# Sends generated requests to every documented /v1 route and checks: no 5xx, documented status codes and
# shapes. Key changes, deletes of keys and research are left out: they would remove the key in use.
set -euo pipefail
URL=${URL:-http://127.0.0.1:8771}
KEY=$(python -m rag keys create contract-"$RANDOM" -c tests/ci/config.yaml --scopes query,search,documents:read,documents:write,embeddings,webhooks | head -1)
schemathesis run "$URL/v1/openapi.json" -H "Authorization: Bearer $KEY" \
  --checks not_a_server_error,status_code_conformance,content_type_conformance,response_schema_conformance \
  --max-examples "${EXAMPLES:-20}" --exclude-path-regex '/(keys|research)' --no-color
