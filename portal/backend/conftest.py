import os
import pytest_asyncio

TEST_MONGODB_URI = "mongodb://127.0.0.1:27017"
TEST_DATABASE_NAME = "lignin_predictor_test"

os.environ["MONGODB_URL"] = TEST_MONGODB_URI
os.environ["MONGODB_URI"] = TEST_MONGODB_URI
os.environ["RESEARCH_MONGODB_URI"] = TEST_MONGODB_URI
os.environ["DATABASE_NAME"] = TEST_DATABASE_NAME
os.environ["RESEARCH_DATABASE_NAME"] = TEST_DATABASE_NAME
os.environ["LIGNIN_TEST_MODE"] = "1"


@pytest_asyncio.fixture(scope="session", autouse=True, loop_scope="session")
async def manage_test_database():
    from database import connect_db, disconnect_db

    await connect_db()
    try:
        yield
    finally:
        await disconnect_db()
