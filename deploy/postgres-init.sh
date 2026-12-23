#!/bin/sh
# The assistant's own role: owns the support database and reaches nothing else.
set -e
: "${SUPPORT_DB_PASSWORD:?}"
# A psql variable, so the password is quoted by psql and never spliced into SQL.
psql -v ON_ERROR_STOP=1 -v pw="$SUPPORT_DB_PASSWORD" --username "$POSTGRES_USER" --dbname postgres <<'SQL'
CREATE ROLE support LOGIN PASSWORD :'pw';
CREATE DATABASE support OWNER support;
REVOKE CONNECT ON DATABASE support FROM PUBLIC;
REVOKE CONNECT ON DATABASE postgres FROM PUBLIC;
SQL
