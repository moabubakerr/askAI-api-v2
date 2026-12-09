"""
Central configuration. All on-prem endpoints/paths live here so nothing
calls out to the public internet unless explicitly configured to.
"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # --- LLM (self-hosted via vLLM, OpenAI-compatible server) ---
    LLM_BASE_URL: str = "http://localhost:8001/v1"   # your vLLM server
    LLM_MODEL_NAME: str = "Qwen2.5-72B-Instruct"      # or Llama-3.3-70B-Instruct
    LLM_API_KEY: str = "not-needed-for-vllm"          # vLLM ignores this by default
    LLM_TEMPERATURE: float = 0.1                       # low temp: this is data reporting, not creative writing
    LLM_MAX_TOKENS: int = 1500

    # A smaller/faster model for cheap tasks (routing/classification)
    ROUTER_MODEL_NAME: str = "Qwen2.5-7B-Instruct"

    # --- Embedding model (separate server) for semantic indicator matching ---
    # Plain string similarity cannot match paraphrases like "tourists arrived"
    # to the catalog's "Number of international visitors" — this needs a real
    # embedding model. bge-m3 or a similar multilingual model is recommended
    # since queries and indicator names both appear in English and Arabic.
    EMBEDDING_BASE_URL: str = "http://localhost:8002/v1"
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-m3"

    # --- Databases ---
    POSTGRES_DSN: str = "postgresql://scai_ro:password@localhost:5432/scai_indicators"
    VECTOR_DB_PATH: str = "/data/scai/chroma_db"       # local Chroma persisted on disk

    # --- Safety / guardrails ---
    MAX_SQL_ROWS: int = 500
    ALLOWED_SQL_SCHEMAS: list[str] = ["public"]
    READ_ONLY_DB_ROLE: bool = True

    # --- Admin API ---
    # /admin/* reads the message log, which contains whatever users typed.
    # Left unset those routes refuse to serve: an empty key is a missing
    # decision, not a decision to publish.
    ADMIN_API_KEY: str = ""
    # Interactive login for the dashboard. One account for now; credentials
    # live here rather than in source so changing them is a config change and
    # not a deploy. ADMIN123 is a placeholder and must not survive contact with
    # real users — see the note in app/api/admin_auth.py.
    ADMIN_USERNAME: str = "admin"
    ADMIN_PASSWORD: str = "ADMIN123"
    # How long a login lasts before the admin has to sign in again.
    ADMIN_SESSION_HOURS: int = 8
    # Rows per page by default, and the ceiling a caller may ask for. An
    # unbounded list over a table that grows with every question is a slow
    # query waiting to happen.
    ADMIN_PAGE_SIZE: int = 50
    ADMIN_MAX_PAGE_SIZE: int = 500

    # --- Oxford Economics (external, off-premises) ---
    # The ONE thing in this file that leaves the network. A question routed to
    # Oxford is sent verbatim to their cloud, so this is off unless a key is
    # set: an empty key is a missing decision, not a decision to send user
    # questions to a third party. /ask refuses source=oxford without it.
    #
    # The header is `Api-Key`, confirmed against the live service — `x-api-key`
    # returns 401.
    OXFORD_MCP_URL: str = "https://services.oxfordeconomics.com/mcp"
    OXFORD_API_KEY: str = ""
    # Generous on purpose. Measured round-trips are ~20s; their server does its
    # own retrieval and composition before replying, so a 30s ceiling would
    # time out answers that were about to arrive.
    OXFORD_TIMEOUT_S: float = 120.0

    # --- Follow-up suggestions ---
    # Up to three "you might also ask" questions after a data answer. One extra
    # call to the router model per answered question; off turns it off
    # everywhere without a deploy. See app/agents/followup_agent.py.
    FOLLOW_UPS_ENABLED: bool = True

    # --- KAP (answer engine) ---
    # Which engine answers /chat. "code" is the pipeline in this repository
    # (app/core/graph_v2.py). "kap" sends each question to a workflow on the KAP
    # platform, where every step, agent and tool call of the answer is traced
    # and visible in the KAP console. See app/providers/kap_workflow.py.
    ASKAI_ENGINE: str = "code"
    # The platform API (not KAP itself): it runs the workflow and records it.
    KAP_PLATFORM_URL: str = "http://localhost:8080"
    KAP_PLATFORM_API_KEY: str = ""
    KAP_TENANT_ID: str = ""
    KAP_WORKFLOW_ID: str = "askai_ask_ai"
    # Empty runs the workflow's Published version — the one that passed its
    # evaluation. Set a version ("v3") only to try a draft on purpose.
    KAP_WORKFLOW_VERSION: str = ""
    # A whole answer, every step included. Runs past it are cancelled.
    KAP_TIMEOUT_S: float = 90.0
    KAP_POLL_S: float = 0.7
    # Follow the run's live events (GET …/workflow-runs/{id}/events) beside the
    # polling, and relay the composer's words as `delta` events while it writes.
    # Off: the answer arrives whole, as before.
    KAP_STREAM: bool = True
    # Earlier turns sent with each question, so "and in 2024?" can be answered.
    KAP_HISTORY_TURNS: int = 4
    # When KAP cannot answer (down, refused, timed out), answer with the code
    # engine instead of an error. The reply records which engine answered.
    KAP_FALLBACK_TO_CODE: bool = True
    # Base of trace links, the console's project URL, e.g.
    # "https://kap-console.example/p/askai". Empty: no link.
    KAP_CONSOLE_URL: str = ""
    # Charts come from the tool results in the agents' KAP traces, which are
    # linked a few seconds after each agent finishes: wait this long for them
    # after the run ends, then answer without a chart.
    KAP_DATA_WAIT_S: float = 3.0
    # /ask with the KAP engine. source=oxford runs this workflow (e.g. Request queue →
    # Oxford_Economics_Connector → Display Answers); source=combined runs this one, whose Answer
    # step takes a SCEAI branch and an Oxford branch, and splits its answer into
    # the two halves. Empty: that source is answered as without KAP (Oxford
    # called directly; combined = the SCEAI workflow and Oxford side by side).
    KAP_OXFORD_WORKFLOW_ID: str = ""
    KAP_COMBINED_WORKFLOW_ID: str = ""

    # --- App ---
    APP_ENV: str = "on_prem"
    LOG_LEVEL: str = "INFO"

    class Config:
        env_file = ".env"


settings = Settings()
