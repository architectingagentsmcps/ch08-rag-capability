from .mcp_client import RemoteTools
from .retrieval import AnswerOut, ChunkList, QueryIn, answer, ingest, inspect, search_chunks, FACTS
from .schemas import ErrorOut, StrictModel


MCP_TOOLS = [search_chunks]


class Empty(StrictModel):
    pass


def initialize(store):
    ingest(store)


def register(app, database, compare_handler, feature_tools):
    errors = {503: {"model": ErrorOut}}

    @app.get("/retrieval/chunks", response_model=ChunkList, responses=errors)
    def chunks():
        """Inspect actual indexed source text, offsets, provenance and draft status."""
        return {"chunks": inspect(database()), "questions": [q for q, _, _ in FACTS],
                "method": "bounded-lexical-cosine-no-embeddings"}

    @app.post("/retrieval/ingest", response_model=ChunkList, responses=errors)
    def reingest(request: Empty):
        """Atomically index only the bundled original corpus, never arbitrary uploaded instructions."""
        return ingest(database())

    @app.post("/retrieval/answer", response_model=AnswerOut, responses=errors)
    async def grounded_answer(request: QueryIn):
        """Run the actual LangChain/MCP extractive pipeline; previews do not imply content approval."""
        return await answer(database(), feature_tools or RemoteTools(), request)
