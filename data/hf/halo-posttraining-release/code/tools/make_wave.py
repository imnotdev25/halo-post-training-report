"""Generate wave assignments for the scale-up corpus.

Usage:
  python3 make_wave.py --wave 1 --train 10 --eval 3 \
      --coding python:2 javascript:2 go:2 rust:2 sql:2

Writes corpus2/assignments/<agent>.json per agent and updates
corpus2/state.json. Agent ids and row id prefixes are globally unique.
"""

import argparse
import json
import random
import re
from pathlib import Path

RUN_DIR = Path(__file__).resolve().parent.parent
CATALOG_DIR = RUN_DIR / "archive" / "batch.aU7kQv2m" / "inputs"
OUT_DIR = RUN_DIR / "corpus2"
ASSIGN_DIR = OUT_DIR / "assignments"
STATE_PATH = OUT_DIR / "state.json"

EVAL_PRIMARIES = [
    "https://stripe.com/blog/online-migrations",
    "https://slack.engineering/real-time-messaging/",
    "https://learn.microsoft.com/en-us/azure/architecture/patterns/queue-based-load-leveling",
    "https://builder.aws.com/content/3Ev0BENTyBr0XxzRk5FDZzgNYos/making-retries-safe-with-idempotent-apis",
    "https://jepsen.io/analyses",
    "https://softwareengineering.stackexchange.com/questions/368598/alert-system-architecture",
    "https://learn.microsoft.com/en-us/azure/architecture/patterns/leader-election",
    "https://aws.amazon.com/caching/database-caching/",
    "https://cs.fyi/guide/consistency-patterns-week-strong-eventual/",
    "https://github.com/donnemartin/system-design-primer#content-delivery-network",
    "https://robertgreiner.com/cap-theorem-revisited/",
    "https://learn.microsoft.com/en-us/azure/architecture/patterns/materialized-view",
    "https://blog.bytebytego.com/p/ep20-how-sql-works-under-the-hood",
    "https://blog.bytebytego.com/p/the-life-of-a-database-row-what-really",
    "https://www.cloudflare.com/learning/performance/types-of-load-balancing-algorithms/",
    "https://www.f5.com/glossary/layer-4-load-balancing",
    "https://blog.bytebytego.com/p/doordash-dispatch-building-a-lightning",
    "https://netflixtechblog.com/how-and-why-netflix-built-a-real-time-distributed-graph-part-1-ingesting-and-processing-data-80113e124acc",
    "https://www.canva.dev/blog/engineering/from-zero-to-50-million-uploads-per-day-scaling-media-at-canva/",
    "https://blog.twitch.tv/en/2022/03/30/breaking-the-monolith-at-twitch/",
    "https://www.crispy-engineering.com/p/why-test-diamond-model-makes-sense",
    "https://www.enjoyalgorithms.com/blog/introduction-to-database-replication-system-design",
    "https://bytebytego.com/guides/how-discord-stores-trillions-of-messages/",
    "https://blog.bytebytego.com/p/a-deep-dive-into-amazon-dynamodb",
]

TOPICS = [
    "migrations and reconciliation", "multi-tenant authorization",
    "queues and backpressure", "caching and partitioning",
    "session delivery and fan-out", "observability and incident response",
    "API compatibility", "regional failover",
]

PYTHON_SOURCE_IDS = [
    ("synthetic-python-instruction-response-0002", "validate device telemetry"),
    ("synthetic-python-instruction-response-0009", "evaluate feature-flag rollout rules"),
    ("synthetic-python-instruction-response-0010", "reconcile inventory/event streams"),
    ("synthetic-python-instruction-response-0018", "merge layered application configuration"),
]

DOMAINS = [
    "healthcare appointments", "telemedicine", "clinical trials", "pharmacy fulfillment",
    "wearables", "veterinary clinics", "dental networks", "medical imaging",
    "airline operations", "airline loyalty", "airport ground handling", "cruise operations",
    "rail signaling", "public transit", "ride-hailing", "car sharing",
    "EV charging networks", "fuel retail", "freight brokerage", "maritime shipping",
    "customs clearance", "warehouse robotics", "last-mile delivery", "vending networks",
    "grocery delivery", "restaurant kitchens", "food safety audits", "coffee roasters",
    "water utilities", "energy grid", "solar farms", "wind farms",
    "smart buildings", "construction telemetry", "agriculture IoT", "vertical farming",
    "seismic networks", "weather data", "climate monitoring", "satellite imagery",
    "space launch telemetry", "drone traffic", "emergency dispatch", "disaster response",
    "public safety alerts", "defense logistics (fictional)", "border simulators (fictional)",
    "esports tournaments", "game matchmaking", "AR mobile games", "game mod platforms",
    "music streaming", "podcast hosting", "live theater ticketing", "museum digitization",
    "film post-production", "photography storage", "video conferencing", "webinar platforms",
    "education exams", "language tutoring", "student housing", "school bus routing",
    "insurance claims", "mortgage processing", "payroll", "treasury operations",
    "loyalty programs", "gift card systems", "invoice factoring", "expense auditing",
    "hotel group inventory", "real-estate listings", "property management", "parking",
    "toll systems", "fleet telematics", "car rental", "driving schools",
    "legal e-discovery", "court scheduling", "notary services", "elections civics",
    "nonprofit donations", "volunteer coordination", "library systems", "government permits",
    "waste management", "recycling chains", "cold chain logistics", "lab supply chains",
    "genomics pipelines", "wine cellars", "brewery taprooms", "florist networks",
    "pet grooming", "aquariums", "zoos", "amusement parks",
    "ski resorts", "golf clubs", "fitness coaching", "sports leagues",
]

CODING_TOPICS = [
    "payload validation", "idempotency keys", "rate-limit accounting",
    "quota enforcement", "expiry and TTL", "deduplication", "sequence gap checks",
    "checksum and parity", "allowlist and denylist", "permission bitset checks",
    "config layering", "feature flag rules", "schema guardrails",
    "unit conversion safety", "range clamping", "ordering invariants",
    "budget caps", "retry budgets", "token buckets", "wire framing",
    "cache key safety", "tenant scoping", "epoch fencing", "rounding policy",
    "log redaction", "time window bucketing", "cardinality caps",
    "inventory reconciliation",
]

CODING_ROWS = {"python": 42, "javascript": 42, "go": 24, "rust": 24, "sql": 24}
TRAIN_ROWS = 42
EVAL_ROWS = 29


def catalog_urls():
    catalogs = "\n".join(
        (CATALOG_DIR / f"{name}.md").read_text()
        for name in ("REFERENCES", "ENGINEERING_BLOGS", "ROADMAP_RESOURCES"))
    return sorted(set(re.findall(r"https?://[^\s)>]+", catalogs)))


def load_state():
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"next_agent": {"train": 0, "eval": 0, "coding": {}},
            "totals": {"design_train": 0, "design_eval": 0, "coding": {}}}


def topic_quota(rows, offset):
    base, extra = divmod(rows, len(TOPICS))
    quota = {}
    for index, topic in enumerate(TOPICS):
        quota[topic] = base + (1 if (offset + index) % len(TOPICS) < extra else 0)
    return quota


def rotate_pool(pool, start, size):
    return [pool[(start + i) % len(pool)] for i in range(size)]


def write_assignment(assignment):
    path = ASSIGN_DIR / ("%s.json" % assignment["agent"])
    path.write_text(json.dumps(assignment, indent=2) + "\n")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wave", type=int, required=True)
    parser.add_argument("--train", type=int, default=10)
    parser.add_argument("--eval", type=int, default=3)
    parser.add_argument("--coding", default="python:2,javascript:2,go:2,rust:2,sql:2")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    ASSIGN_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    state = load_state()
    rng = random.Random(args.seed * 1000 + args.wave)
    urls = [u for u in catalog_urls() if u not in EVAL_PRIMARIES]
    assert len(urls) == 124, "expected 124 train-eligible URLs, got %d" % len(urls)
    cursor = state["next_agent"]
    paths = []

    for i in range(args.train):
        number = cursor["train"] + 1
        cursor["train"] = number
        agent = "t%03d" % number
        start = (number - 1) * 16
        assignment = {
            "agent": agent, "wave": args.wave, "role": "design_train",
            "rows": TRAIN_ROWS, "id_prefix": "s2t-%s-" % agent,
            "domains": rotate_pool(DOMAINS, (number - 1) * 6, 6),
            "topic_quota": topic_quota(TRAIN_ROWS, number),
            "source_urls": rotate_pool(urls, start, 16),
            "output_files": ["corpus2/agents/%s_p%d.jsonl" % (agent, part)
                             for part in range(1, 1 + (TRAIN_ROWS + 14) // 15)],
        }
        state["totals"]["design_train"] += TRAIN_ROWS
        paths.append(write_assignment(assignment))

    for i in range(args.eval):
        number = cursor["eval"] + 1
        cursor["eval"] = number
        agent = "e%03d" % number
        start = (number - 1) * 8
        assignment = {
            "agent": agent, "wave": args.wave, "role": "design_eval",
            "rows": EVAL_ROWS, "id_prefix": "s2e-%s-" % agent,
            "domains": rotate_pool(DOMAINS, (number - 1) * 4, 4),
            "topic_quota": topic_quota(EVAL_ROWS, number + 3),
            "source_urls": rotate_pool(EVAL_PRIMARIES, start, 8),
            "output_files": ["corpus2/agents/%s_p%d.jsonl" % (agent, part)
                             for part in range(1, 1 + (EVAL_ROWS + 14) // 15)],
        }
        state["totals"]["design_eval"] += EVAL_ROWS
        paths.append(write_assignment(assignment))

    for spec in args.coding.split(","):
        language, count = spec.split(":")
        count = int(count)
        rows = CODING_ROWS[language]
        for i in range(count):
            cursor["coding"]["_global"] = cursor["coding"].get("_global", 0) + 1
            number = cursor["coding"]["_global"]
            cursor["coding"][language] = cursor["coding"].get(language, 0) + 1
            lang_index = cursor["coding"][language]
            agent = "c%03d" % number
            assignment = {
                "agent": agent, "wave": args.wave, "role": "coding",
                "language": language, "rows": rows,
                "id_prefix": "s2c-%s-" % agent,
                "domains": rng.sample(DOMAINS, 10),
                "coding_topics": rng.sample(CODING_TOPICS, 10),
                "source_ids": ([sid for sid, _ in PYTHON_SOURCE_IDS]
                               if language == "python"
                               else ["vibe-scaleup-original"]),
                "python_topics": [topic for _, topic in PYTHON_SOURCE_IDS]
                if language == "python" else [],
                "output_files": ["corpus2/agents/%s_p%d.jsonl" % (agent, part)
                                 for part in range(1, 1 + (rows + 11) // 12)],
            }
            state["totals"]["coding"][language] = (
                state["totals"]["coding"].get(language, 0) + rows)
            paths.append(write_assignment(assignment))

    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n")
    print("Wave %d: %d assignments written (train=%d eval=%d coding=%s)" % (
        args.wave, len(paths), args.train, args.eval, args.coding))
    print("Planned totals so far: " + json.dumps(state["totals"], sort_keys=True))
    for path in paths:
        print("  " + str(path.relative_to(RUN_DIR)))


if __name__ == "__main__":
    main()