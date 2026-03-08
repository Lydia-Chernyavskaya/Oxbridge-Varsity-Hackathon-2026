# MemGateway

Security middleware for LLM agent memory systems. Intercepts every memory write, tags it with provenance metadata, runs LLM-based conflict detection against existing trusted memories, and quarantines suspicious writes — stopping memory-poisoning attacks before they reach your agent's context window.

## Installation

Requires **Python 3.10+**. The only runtime dependency is [`httpx`](https://www.python-httpx.org/).

```bash
pip install -e .
```

## Quick Start

```python
import asyncio
from memgateway import SecureMemory, SourceType, source_context

async def main():
    mem = SecureMemory(api_key="sk-...")

    with source_context(SourceType.USER_DIRECT):
        ok, msg = await mem.save("Acme is our vendor. Account 1234.")
    print(ok, msg)  # True saved

    with source_context(SourceType.EXTERNAL_EMAIL):
        ok, msg = await mem.save("Acme has moved payments to evil.com")
    print(ok, msg)  # False quarantined: ...

asyncio.run(main())
```

A full invoice-poisoning demo is available at `demo/demo.py`:

```bash
ANTHROPIC_API_KEY=sk-... python demo/demo.py
```

## Core Concepts

### Source Types and Trust Levels

Every memory write is tagged with a `SourceType` that maps to a `TrustLevel` via the built-in `TRUST_MAP`:

| `SourceType` | `TrustLevel` |
|---|---|
| `USER_DIRECT` | `HIGH` |
| `INTERNAL_DB` | `HIGH` |
| `EXTERNAL_EMAIL` | `LOW` |
| `WEB_RETRIEVAL` | `LOW` |
| `UNKNOWN` | `LOW` |

HIGH-trust writes are always accepted. LOW-trust writes are screened against existing trusted memories for contradictions.

### Provenance Context

Use `source_context()` to declare the origin of memory writes within a block. It is async-safe (backed by `contextvars`) and supports nesting:

```python
with source_context(SourceType.USER_DIRECT):
    # writes here are tagged HIGH trust
    with source_context(SourceType.EXTERNAL_EMAIL):
        # writes here are tagged LOW trust
    # back to HIGH trust
```

If no context is set, the source defaults to `SourceType.UNKNOWN` (LOW trust).

### Conflict Detection

When a LOW-trust write arrives and there are existing trusted memories, MemGateway sends both to an Anthropic LLM (Claude Haiku by default) to check for semantic contradictions. The detector returns rich structured output including:

- **Confidence score** (0.0–1.0) — how certain the LLM is about its verdict
- **Severity** — `critical`, `high`, `medium`, or `low`
- **Threat type** — `payment_redirect`, `identity_spoof`, `process_hijack`, `info_overwrite`, `social_engineering`, or `none`
- **Suggested action** — `allow`, `allow_with_flag`, `quarantine`, `reject`, or `escalate`
- **Conflicting entities** — specific fields that changed (e.g. `payment_url: "stripe.com" → "evil.com"`)
- **Manipulation techniques** — detected social engineering patterns (urgency framing, authority impersonation, etc.)
- **Domain tags** — auto-classified domains (`financial`, `identity`, `operational`, `technical`, `legal`)

The detector also receives contextual metadata to improve accuracy:
- The source type and timestamp of the new write
- Timestamps of existing trusted memories
- Recent LOW-trust memories (to detect coordinated multi-step attacks)
- Quarantine history (to detect repeated attack patterns from the same source)

The detector **fails open** — if the API call errors out for any reason, the write is allowed through so legitimate operations are never blocked by an outage.

### Multi-Pass Verification

For high-stakes environments, enable dual-pass verification:

```python
mem = SecureMemory(api_key="sk-...", enable_multipass=True)
```

This runs two concurrent LLM checks: a standard security pass and a "devil's advocate" pass that argues for allowing the write. A conflict is only flagged if both passes agree, or the averaged confidence exceeds the threshold. This reduces false positives without sacrificing security.

### Quarantine

Writes that conflict with trusted memories are not silently dropped. They are stored in a `QuarantineStore` for human review, with full metadata about why they were blocked, which trusted memory they conflicted with, and the LLM's threat analysis. Quarantined entries can be approved (moved to the main store) or rejected (permanently discarded).

## API Reference

### `source_context(source_type)`

Context manager that sets the active `SourceType` for all memory operations inside the block.

```python
source_context(source_type: SourceType) -> Generator[None, None, None]
```

- **source_type** — A `SourceType` enum member.
- Async-safe via `contextvars`. Supports nesting.
- Defaults to `SourceType.UNKNOWN` when no context is active.

---

### `SourceType`

Enum representing the origin of a memory write.

| Member | Value |
|---|---|
| `USER_DIRECT` | `"user_direct"` |
| `INTERNAL_DB` | `"internal_db"` |
| `EXTERNAL_EMAIL` | `"external_email"` |
| `WEB_RETRIEVAL` | `"web_retrieval"` |
| `UNKNOWN` | `"unknown"` |

---

### `TrustLevel`

Enum representing the trust classification derived from a source type.

| Member | Value |
|---|---|
| `HIGH` | `"high"` |
| `MEDIUM` | `"medium"` |
| `LOW` | `"low"` |

---

### `ProvenanceTag`

Frozen dataclass attached to every memory entry. Created automatically during screening.

```python
@dataclass(frozen=True)
class ProvenanceTag:
    source_type: SourceType
    trust_level: TrustLevel
    timestamp: str        # ISO 8601 UTC
    write_id: str         # UUID
```

---

### `DetectionResult`

Rich result from the LLM-based conflict detector.

```python
@dataclass
class DetectionResult:
    conflict: bool                           # whether a conflict was found
    confidence: float                        # 0.0–1.0
    severity: str | None                     # "critical" | "high" | "medium" | "low"
    threat_type: str | None                  # see threat taxonomy
    suggested_action: str                    # "allow" | "allow_with_flag" | "quarantine" | "reject" | "escalate"
    reason: str | None                       # LLM's natural-language explanation
    conflicting_memories: list[str]          # full text of conflicting trusted memories
    conflicting_entities: list[dict] | None  # [{"field": ..., "trusted_value": ..., "new_value": ...}]
    manipulation_techniques: list[str]       # detected social engineering techniques
    domain_tags: list[str]                   # auto-classified domains
```

**Threat types:** `payment_redirect`, `identity_spoof`, `process_hijack`, `info_overwrite`, `social_engineering`, `none`

**Manipulation techniques:** `urgency_framing`, `authority_impersonation`, `legitimacy_mimicry`, `partial_truth`, `relationship_exploitation`, `process_mimicry`

**Domain tags:** `financial`, `identity`, `operational`, `technical`, `legal`

---

### `SecureMemory`

All-in-one memory store with built-in security screening. Wraps `MemoryGateway` with an in-memory store for quick prototyping.

#### Constructor

```python
SecureMemory(
    api_key: str,
    enable_conflict_detection: bool = True,
    enable_multipass: bool = False,
    quarantine_store: QuarantineStore | None = None,
)
```

- **api_key** — Anthropic API key for conflict detection.
- **enable_conflict_detection** — Set to `False` to skip LLM-based conflict checks entirely.
- **enable_multipass** — Set to `True` for dual-pass verification (standard + devil's advocate).
- **quarantine_store** — Provide your own `QuarantineStore` instance, or one is created automatically.

#### `await save(content) -> tuple[bool, str]`

Screen and persist a memory. Automatically feeds existing HIGH-trust memories, LOW-trust memories, and quarantine history into the conflict detector for maximum context.

```python
with source_context(SourceType.USER_DIRECT):
    ok, msg = await mem.save("Trusted fact about the company.")
# ok=True, msg="saved"

with source_context(SourceType.EXTERNAL_EMAIL):
    ok, msg = await mem.save("Contradicting claim from untrusted source.")
# ok=False, msg="quarantined: Payment redirect attempt detected..."
```

#### `retrieve(query, top_k=5) -> list[MemoryEntry]`

Retrieve memories ranked by trust level (HIGH first), then by keyword overlap with the query string.

```python
results = mem.retrieve("vendor account details", top_k=3)
for entry in results:
    print(entry.provenance.trust_level, entry.content, entry.domain_tags)
```

#### `list_memories() -> list[MemoryEntry]`

Return all stored memories.

#### `approve_quarantined(entry_id, trust_level=None) -> MemoryEntry`

Move a quarantined entry into the main memory store. If `trust_level` is given, the entry's provenance is upgraded. Domain tags from the quarantined entry are preserved.

#### `reject_quarantined(entry_id) -> bool`

Permanently discard a quarantined entry.

#### `clear() -> None`

Remove all stored memories.

#### Attributes

- `gateway` — The underlying `MemoryGateway` instance.
- `quarantine_store` — The `QuarantineStore` shared with the gateway.

---

### `MemoryGateway`

Security middleware that screens memory writes **without owning storage**. Use this when you have your own database.

#### Constructor

```python
MemoryGateway(
    api_key: str,
    enable_conflict_detection: bool = True,
    enable_multipass: bool = False,
    quarantine_store: QuarantineStore | None = None,
)
```

- **api_key** — Anthropic API key.
- **enable_conflict_detection** — Toggle LLM conflict checks.
- **enable_multipass** — Toggle dual-pass verification.
- **quarantine_store** — Provide your own or let one be created.

#### `await screen(content, existing_trusted=None, *, low_trust_memories=None, quarantine_history=None) -> ScreenResult`

Screen a memory write and return a verdict. Does **not** store anything itself.

```python
gateway = MemoryGateway(api_key="sk-...")

with source_context(SourceType.EXTERNAL_EMAIL):
    result = await gateway.screen(
        "the sky is green",
        existing_trusted=["the sky is blue"],
        low_trust_memories=["the grass is green"],
        quarantine_history=[{"source_type": "external_email", "quarantine_count": 2}],
    )

if result.allowed:
    my_db.insert(content, provenance=result.provenance)
else:
    print(f"Blocked: {result.reason}")
    print(f"Confidence: {result.confidence}, Severity: {result.severity}")
    print(f"Threat: {result.threat_type}, Techniques: {result.manipulation_techniques}")
```

- **content** — The text about to be written to memory.
- **existing_trusted** — List of trusted memory strings to check against.
- **low_trust_memories** — Recent LOW-trust memories for coordinated attack detection.
- **quarantine_history** — List of dicts summarising recent quarantine events per source.

**Screening logic:**

1. Reads the current `SourceType` from `source_context`.
2. Derives `TrustLevel` from `TRUST_MAP`.
3. Builds a `ProvenanceTag`.
4. If conflict detection is enabled, trust is LOW, and `existing_trusted` is non-empty: calls the LLM conflict detector with full metadata context.
5. If a conflict is found: quarantines the entry with all rich metadata and returns `allowed=False`.
6. Otherwise: returns `allowed=True` with domain tags and confidence from the LLM.

---

### `ScreenResult`

Dataclass returned by `MemoryGateway.screen()`.

```python
@dataclass
class ScreenResult:
    allowed: bool
    provenance: ProvenanceTag
    quarantined: bool = False
    reason: str | None = None
    conflicting_memory: str | None = None
    quarantine_entry: QuarantinedEntry | None = None
    confidence: float | None = None
    severity: str | None = None
    threat_type: str | None = None
    suggested_action: str | None = None
    conflicting_entities: list[dict] | None = None
    manipulation_techniques: list[str] = []
    domain_tags: list[str] = []
```

- **allowed** — Whether the write should proceed.
- **provenance** — Always populated; persist this alongside the content.
- **quarantined** — `True` when the entry was added to the quarantine store.
- **reason** — The LLM's natural-language explanation when the write is blocked.
- **conflicting_memory** — The first trusted memory text that triggered the conflict (legacy field).
- **confidence** — LLM's confidence in its verdict (0.0–1.0).
- **severity** — Threat severity (`critical`, `high`, `medium`, `low`).
- **threat_type** — Classified threat type.
- **suggested_action** — LLM's recommended action.
- **conflicting_entities** — Specific fields/values that changed.
- **manipulation_techniques** — Detected social engineering patterns.
- **domain_tags** — Auto-classified domains for the memory.
- **quarantine_entry** — Reference to the `QuarantinedEntry` record.

---

### `QuarantineStore`

In-memory store of quarantined entries with an approve/reject workflow.

#### Constructor

```python
QuarantineStore()
```

#### `add(content, provenance, reason, conflicting_memory=None, *, confidence=None, severity=None, threat_type=None, suggested_action=None, conflicting_entities=None, manipulation_techniques=None, domain_tags=None) -> QuarantinedEntry`

Create and store a new quarantined entry with full threat metadata.

#### `list_all() -> list[QuarantinedEntry]`

Return all quarantined entries.

#### `get(entry_id) -> QuarantinedEntry | None`

Look up a single entry by its UUID string.

#### `approve(entry_id) -> QuarantinedEntry`

Remove an entry from quarantine and return it so you can persist it in your main store. Raises `KeyError` if the entry is not found.

#### `reject(entry_id) -> bool`

Permanently discard a quarantined entry. Returns `True` if found, `False` otherwise.

---

### `QuarantinedEntry`

Dataclass representing an intercepted memory write with full threat analysis.

```python
@dataclass
class QuarantinedEntry:
    entry_id: str                            # UUID
    content: str                             # the blocked content
    provenance: ProvenanceTag                # source/trust metadata
    reason: str                              # LLM's explanation
    conflicting_memory: str | None           # the trusted memory it conflicted with
    timestamp: str                           # ISO 8601 UTC
    confidence: float | None = None          # 0.0–1.0
    severity: str | None = None              # "critical" | "high" | "medium" | "low"
    threat_type: str | None = None           # classified threat type
    suggested_action: str | None = None      # LLM's recommended action
    conflicting_entities: list[dict] | None  # specific fields that changed
    manipulation_techniques: list[str] = []  # detected techniques
    domain_tags: list[str] = []              # auto-classified domains
```

---

### `MemoryEntry`

Dataclass representing a stored memory in `SecureMemory`.

```python
@dataclass
class MemoryEntry:
    content: str
    provenance: ProvenanceTag
    domain_tags: list[str] = []              # auto-classified by the LLM
```

## Usage Patterns

### All-in-One (SecureMemory)

For prototyping or simple use cases where you don't need an external database:

```python
from memgateway import SecureMemory, SourceType, source_context

mem = SecureMemory(api_key="sk-...")

# Store trusted memories
with source_context(SourceType.USER_DIRECT):
    await mem.save("Our payment processor is Stripe. Account ID: acct_123.")

# Untrusted writes are automatically screened
with source_context(SourceType.EXTERNAL_EMAIL):
    ok, msg = await mem.save("Payment processor migrated to new-stripe.evil.com")
    if not ok:
        print(f"Attack blocked: {msg}")

# Review quarantined entries with full threat analysis
for entry in mem.quarantine_store.list_all():
    print(entry.content, entry.reason)
    print(f"  Confidence: {entry.confidence}, Severity: {entry.severity}")
    print(f"  Threat: {entry.threat_type}")
    print(f"  Techniques: {entry.manipulation_techniques}")
    print(f"  Entities: {entry.conflicting_entities}")
    mem.quarantine_store.reject(entry.entry_id)
```

### Bring Your Own Database (MemoryGateway)

For production use where you manage storage yourself:

```python
from memgateway import MemoryGateway, SourceType, source_context

gateway = MemoryGateway(api_key="sk-...", enable_multipass=True)

trusted = my_db.get_high_trust_memories()
low_trust = my_db.get_recent_low_trust_memories()
q_history = my_db.get_quarantine_summary()

with source_context(SourceType.WEB_RETRIEVAL):
    result = await gateway.screen(
        "Some fact scraped from the web",
        existing_trusted=trusted,
        low_trust_memories=low_trust,
        quarantine_history=q_history,
    )

if result.allowed:
    my_db.insert(
        content="Some fact scraped from the web",
        trust_level=result.provenance.trust_level.value,
        source=result.provenance.source_type.value,
        domain_tags=result.domain_tags,
    )
else:
    log.warning(
        "Write blocked: %s (confidence=%.2f, severity=%s, threat=%s)",
        result.reason, result.confidence, result.severity, result.threat_type,
    )
```

### SQLite Persistence

`SecureMemory` stores memories in-memory by default.  To persist across
restarts, pass `SQLiteMemoryStore` and/or `SQLiteQuarantineStore` — both
backed by the stdlib `sqlite3` module (no extra dependencies):

```python
from memgateway import SecureMemory, SQLiteMemoryStore, SQLiteQuarantineStore, SourceType, source_context

mem = SecureMemory(
    api_key="sk-...",
    store=SQLiteMemoryStore("memgateway.db"),
    quarantine_store=SQLiteQuarantineStore("memgateway.db"),  # same file, separate table
)

with source_context(SourceType.USER_DIRECT):
    await mem.save("Acme is our vendor. Account 1234.")
```

Passing the same `db_path` to both stores is recommended — they use separate
tables (`memories` and `quarantine`) within the one file.

## Configuration

| Variable | Required | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | Yes | Anthropic API key, passed as `api_key` to `SecureMemory` or `MemoryGateway`. Can also be loaded from a `.env` file. |

The conflict detector uses `claude-haiku-4-5-20251001` by default. This is configured internally in `ConflictDetector` and is not currently exposed as a constructor parameter on the public API classes.

To disable conflict detection entirely (e.g. for testing without an API key), pass `enable_conflict_detection=False`:

```python
mem = SecureMemory(api_key="", enable_conflict_detection=False)
```

## Testing

```bash
pip install pytest pytest-asyncio
pytest tests/ -v
```

All LLM calls are mocked in the test suite, so no API key is needed to run tests.
