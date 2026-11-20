#!/bin/bash
# Creates the two least-privilege roles used by the n8n agent.
#   leads_reader - SELECT only. Used by the tool that runs SQL written by the LLM,
#                  so a hallucinated or injected DELETE/DROP is rejected by Postgres itself.
#   leads_writer - may INSERT companies/leads/activities and UPDATE leads.
#                  Used only by tools whose SQL is fixed and parameterised.
# Runs once, when the Postgres data volume is first initialised.
set -e

psql -v ON_ERROR_STOP=1 \
     -v reader_password="$LEADS_READER_PASSWORD" \
     -v writer_password="$LEADS_WRITER_PASSWORD" \
     --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<'SQL'
CREATE ROLE leads_reader LOGIN PASSWORD :'reader_password';
CREATE ROLE leads_writer LOGIN PASSWORD :'writer_password';

GRANT USAGE ON SCHEMA public TO leads_reader, leads_writer;
GRANT SELECT ON companies, leads, activities TO leads_reader, leads_writer;
GRANT INSERT ON companies, leads, activities TO leads_writer;
GRANT UPDATE ON leads TO leads_writer;
SQL
