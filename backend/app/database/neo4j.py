from neo4j import GraphDatabase

from app.config.settings import settings


driver = None


def connect():
    global driver

    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(
            settings.neo4j_username,
            settings.neo4j_password,
        ),
    )

    driver.verify_connectivity()


def close():
    global driver

    if driver is not None:
        driver.close()


def get_driver():
    return driver

