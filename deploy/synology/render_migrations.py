"""Compile the trusted, versioned psql files into one locked, restartable install."""
import hashlib
from pathlib import Path
import re
import sys


def render(paths):
    script = [r"""\set ON_ERROR_STOP on
SELECT pg_advisory_lock(hashtextextended('juddges_deploy_migrate', 0));
SET juddges.deployment_profile = 'synology-vertex';
CREATE TEMP TABLE expected (name text PRIMARY KEY, sha text NOT NULL);"""]
    blocks = []
    versions = set()
    for p in sorted(paths):
        match = re.fullmatch(r"(\d{14})_[a-zA-Z0-9_]+\.sql", p.name)
        if not match or match[1] in versions:
            raise ValueError(f"Invalid or duplicate migration version: {p.name}")
        versions.add(match[1])
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        script.append(f"INSERT INTO expected VALUES ('{p.name}', '{sha}');")
        sql = p.read_text()
        # Only accept a single explicit outer transaction. Preserve SQL and
        # psql metacommands verbatim; the ledger entry shares the transaction.
        controls = list(re.finditer(r"(?im)^[ \t]*(BEGIN|COMMIT|ROLLBACK)(?:\s+TRANSACTION)?[ \t]*;[ \t]*(?:--.*)?$", sql))
        if controls:
            trivia = lambda s: all(not x.strip() or x.lstrip().startswith('--') for x in s.splitlines())
            if ([m[1].upper() for m in controls] != ['BEGIN', 'COMMIT'] or
                    not trivia(sql[:controls[0].start()]) or not trivia(sql[controls[1].end():])):
                raise ValueError(f"Unsupported transaction boundary in {p.name}")
            sql = sql[controls[0].end():controls[1].start()]
        blocks.append(f"""SELECT NOT EXISTS (SELECT FROM juddges_deploy.migrations WHERE name='{p.name}') AS pending \\gset
\\if :pending
BEGIN;
{sql}
;
INSERT INTO juddges_deploy.migrations(name, sha) VALUES ('{p.name}', '{sha}');
COMMIT;
\\endif""")
    if not blocks:
        raise ValueError("No migrations")
    script.append("""DO $$ BEGIN
 IF EXISTS (SELECT FROM juddges_deploy.migrations m LEFT JOIN expected e USING(name) WHERE e.sha IS DISTINCT FROM m.sha) THEN
  RAISE EXCEPTION 'Applied migration removed or modified';
 END IF;
 IF to_regclass('auth.users') IS NULL THEN RAISE EXCEPTION 'GoTrue schema missing'; END IF;
END $$;""")
    return "\n".join(script + blocks) + "\n"


if __name__ == '__main__':
    print(render(Path(sys.argv[1]).glob('*.sql')), end='')
