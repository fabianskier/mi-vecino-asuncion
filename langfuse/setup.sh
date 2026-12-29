#!/bin/sh
# Writes langfuse/.env with new random secrets. It starts nothing.
set -eu
cd "$(dirname "$0")"
if [ -e .env ]; then
  echo "langfuse/.env already exists, nothing was changed" >&2
  exit 1
fi
umask 077
secret() { openssl rand -hex "$1"; }
postgres_password=$(secret 24)
minio_password=$(secret 24)
cat > .env <<EOF
LANGFUSE_IMAGE_TAG=4.107.0
TELEMETRY_ENABLED=false
SALT=$(secret 32)
ENCRYPTION_KEY=$(secret 32)
NEXTAUTH_SECRET=$(secret 32)
POSTGRES_PASSWORD=$postgres_password
DATABASE_URL=postgresql://postgres:$postgres_password@postgres:5432/postgres
CLICKHOUSE_PASSWORD=$(secret 24)
REDIS_AUTH=$(secret 24)
MINIO_ROOT_PASSWORD=$minio_password
LANGFUSE_S3_EVENT_UPLOAD_SECRET_ACCESS_KEY=$minio_password
LANGFUSE_S3_MEDIA_UPLOAD_SECRET_ACCESS_KEY=$minio_password
LANGFUSE_S3_BATCH_EXPORT_SECRET_ACCESS_KEY=$minio_password
LANGFUSE_INIT_ORG_ID=mi-vecino
LANGFUSE_INIT_ORG_NAME=mi-vecino
LANGFUSE_INIT_PROJECT_ID=mi-vecino-asuncion
LANGFUSE_INIT_PROJECT_NAME=mi-vecino-asuncion
LANGFUSE_INIT_PROJECT_PUBLIC_KEY=pk-lf-$(secret 16)
LANGFUSE_INIT_PROJECT_SECRET_KEY=sk-lf-$(secret 16)
LANGFUSE_INIT_USER_EMAIL=admin@example.com
LANGFUSE_INIT_USER_NAME=admin
LANGFUSE_INIT_USER_PASSWORD=$(secret 12)
EOF
echo "langfuse/.env written. The login is LANGFUSE_INIT_USER_EMAIL and LANGFUSE_INIT_USER_PASSWORD."
