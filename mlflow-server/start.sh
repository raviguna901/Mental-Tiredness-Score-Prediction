#!/bin/sh
set -eu

mkdir -p /mlflow-data/artifacts

cat > /tmp/basic_auth.ini <<EOF
[mlflow]
default_permission = READ
database_uri = sqlite:////mlflow-data/basic_auth.db
admin_username = admin
admin_password = ${MLFLOW_ADMIN_PASSWORD}
EOF

export MLFLOW_AUTH_CONFIG_PATH=/tmp/basic_auth.ini

exec mlflow server \
  --app-name basic-auth \
  --host 0.0.0.0 \
  --port "${PORT:-8080}" \
  --backend-store-uri sqlite:////mlflow-data/mlflow.db \
  --artifacts-destination /mlflow-data/artifacts