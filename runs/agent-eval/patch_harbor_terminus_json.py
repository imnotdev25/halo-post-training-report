"""Constrain terminal action replies in the pinned Harbor 0.28.0 runner."""

from pathlib import Path
from pprint import pformat
from sysconfig import get_path

from eval_server import TERMINUS_ACTION_SCHEMA

COMMAND_CALLS = (
    "                prompt,\n                **self._llm_call_kwargs,\n",
    "                    summary_prompt,\n                    **self._llm_call_kwargs,\n",
)
QUERY_START = "    ) -> LLMResponse:\n        try:\n            start_time = time.time()\n"
FORMAT_SETUP = '''    ) -> LLMResponse:
        command_kwargs = self._llm_call_kwargs.copy()
        if self.options.parser_name == "json":
            extra_body = dict(command_kwargs.get("extra_body") or {})
            extra_body["structured_outputs"] = {"json": _HALO_TERMINUS_ACTION_SCHEMA}
            command_kwargs["extra_body"] = extra_body
        try:
            start_time = time.time()
'''


if __name__ == "__main__":
    path = Path(get_path("purelib")) / "harbor/agents/terminus_2/terminus_2.py"
    source = path.read_text()
    if FORMAT_SETUP not in source:
        before, signature, query = source.partition("    async def _query_llm(")
        query, boundary, after = query.partition("    async def _handle_llm_interaction(")
        if not signature or not boundary or query.count(QUERY_START) != 1:
            raise RuntimeError("Harbor's Terminus-2 query changed. Check the structured command patch.")
        query = query.replace(QUERY_START, FORMAT_SETUP)
        for pattern in COMMAND_CALLS:
            if query.count(pattern) != 1:
                raise RuntimeError("Harbor's Terminus-2 command call changed. Check the structured command patch.")
            query = query.replace(pattern, pattern.replace("self._llm_call_kwargs", "command_kwargs"))
        schema = f"\n\n_HALO_TERMINUS_ACTION_SCHEMA = {pformat(TERMINUS_ACTION_SCHEMA, sort_dicts=False)}\n"
        path.write_text(before + signature + query + boundary + after + schema)
