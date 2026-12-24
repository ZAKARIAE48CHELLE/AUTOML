# AI Studio database schemas (structure only)

Schema-only dumps of the 5 Postgres databases of the Docker stack (`postgres:16-alpine`, one database per service),
exported on 2026-12-23 with `pg_dump --schema-only --no-owner --no-privileges`. **No rows, no users, no passwords.**

| File | Service | Tables |
|---|---|---|
| `ai_studio_e1.sql` | E1 data service | 9 |
| `ai_studio_e2.sql` | E2 training service | 7 |
| `ai_studio_e3.sql` | E3 assistant service | 9 |
| `ai_studio_e4.sql` | E4 studio service | 9 |
| `ai_studio_admin.sql` | admin service | 1 |

The services create their own tables at startup, so these files are a reference for the structure; you only need to
load them to inspect the schema without running the services.

Load into the running stack (each database must exist and be empty):

```sh
docker compose -p ai-studio up -d postgres
for d in ai_studio_e1 ai_studio_e2 ai_studio_e3 ai_studio_e4 ai_studio_admin; do
  docker compose -p ai-studio exec -T postgres createdb -U postgres "$d" 2>/dev/null
  docker compose -p ai-studio exec -T postgres psql -U postgres -d "$d" < "db/schema/$d.sql"
done
```
