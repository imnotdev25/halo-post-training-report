"""Plan Harbor concurrency against the Halo Daytona allocation."""

import json
import os
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

TOTAL = {"cpu": 20, "memory": 40, "disk": 50}
PER_SANDBOX = {"cpu": 4, "memory": 8, "disk": 10}
TRIAL_RESERVATION = {**PER_SANDBOX, "disk": 2}
RELEASED_COMPUTE = {"stopped", "paused", "archived", "destroyed"}
RELEASED_DISK = {"archived", "destroyed"}


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def list_sandboxes():
    api_url = os.environ.get("DAYTONA_API_URL") or os.environ.get("DAYTONA_SERVER_URL") or "https://app.daytona.io/api"
    key = os.environ.get("DAYTONA_API_KEY")
    if not key:
        raise RuntimeError("Set DAYTONA_API_KEY to check Daytona sandbox allocations")
    opener = build_opener(NoRedirects())
    cursor = None
    seen = set()
    while True:
        query = {"limit": 100}
        if cursor:
            query["cursor"] = cursor
        request = Request(f"{api_url.rstrip('/')}/sandbox?{urlencode(query)}",
                          headers={"Authorization": f"Bearer {key}", "Accept": "application/json"})
        try:
            with opener.open(request, timeout=10) as response:
                page = json.load(response)
        except (URLError, TimeoutError) as exc:
            detail = f"HTTP {exc.code}" if hasattr(exc, "code") else type(exc).__name__
            raise RuntimeError(f"Could not check Daytona sandbox allocations ({detail})") from None
        yield from page["items"]
        cursor = page.get("nextCursor")
        if not cursor:
            break
        if cursor in seen:
            raise RuntimeError("Daytona repeated a sandbox inventory cursor")
        seen.add(cursor)


def capacity_plan(requested, sandboxes, target=None):
    reserved = dict.fromkeys(TOTAL, 0)
    seen = set()
    for sandbox in sandboxes:
        if sandbox["id"] in seen or sandbox.get("gpu", 0) or (target and sandbox["target"] != target):
            continue
        seen.add(sandbox["id"])
        state = sandbox.get("state")
        if state not in RELEASED_DISK:
            reserved["disk"] += sandbox["disk"]
        if state not in RELEASED_COMPUTE:
            reserved["cpu"] += sandbox["cpu"]
            reserved["memory"] += sandbox["memory"]
    available = {resource: max(0, total - reserved[resource]) for resource, total in TOTAL.items()}
    slots = min(available[resource] // amount for resource, amount in TRIAL_RESERVATION.items())
    return dict(total=TOTAL, per_sandbox=PER_SANDBOX, per_trial_reservation=TRIAL_RESERVATION,
                units={"cpu": "vCPU", "memory": "GiB", "disk": "GiB"}, region=target,
                reserved=reserved, available=available, requested_concurrency=requested,
                concurrency=min(requested, slots))


def check_capacity(requested, folder, *, previous=None):
    plan = capacity_plan(requested, list_sandboxes(), os.environ.get("DAYTONA_TARGET"))
    if previous is not None:
        plan["concurrency"] = min(plan["concurrency"], previous["concurrency"])
    (folder / "daytona-capacity.json").write_text(json.dumps(plan, indent=2))
    print(f"Daytona capacity: {json.dumps(plan)}", flush=True)
    if plan["concurrency"] < 1:
        raise RuntimeError("Daytona has no capacity for a 4 vCPU, 8 GiB RAM, 2 GiB disk trial reservation")
    return plan
