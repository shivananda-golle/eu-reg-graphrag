"""
Keep the free-tier AuraDB instance from being paused (and eventually deleted) for
inactivity. Run daily by .github/workflows/keepalive.yml.

Writes a single heartbeat node. It has no `id` and no text, so it is invisible to
retrieval (seed lookups match on `id`; the full-text index covers only
Article/Annex/Paragraph/Recital).

Run:  python src/graph/keepalive.py      (needs only the `neo4j` package + NEO4J_* env)
"""

import os

from neo4j import GraphDatabase

try:  # local runs read .env; CI passes secrets as env vars
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def main() -> None:
    with GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
    ) as driver:
        driver.verify_connectivity()
        records = driver.execute_query(
            "MERGE (h:Heartbeat {name: 'keepalive'}) SET h.at = datetime() "
            "WITH h MATCH (a:Article) RETURN h.at AS at, count(a) AS articles"
        ).records
        print(f"heartbeat at {records[0]['at']} — graph holds {records[0]['articles']} articles")


if __name__ == "__main__":
    main()
