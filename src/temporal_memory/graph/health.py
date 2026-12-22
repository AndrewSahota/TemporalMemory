from __future__ import annotations

from neo4j import AsyncGraphDatabase


async def check_neo4j(uri: str, user: str, password: str) -> bool:
    """Return True when the local graph is reachable. Never logs the password."""
    driver = AsyncGraphDatabase.driver(uri, auth=(user, password))
    try:
        await driver.verify_connectivity()
        return True
    except Exception:  # noqa: BLE001 - any connectivity failure means unhealthy
        return False
    finally:
        await driver.close()
