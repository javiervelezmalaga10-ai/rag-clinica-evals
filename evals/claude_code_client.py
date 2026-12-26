"""Adapter that runs the eval through the Claude Code CLI (`claude -p`) instead of the API.

It mimics the tiny subset of `anthropic.Anthropic().messages.create` that app.generator uses, so the
same prompt and grading run unchanged. Useful for running the eval on a Claude subscription without API
credits. Production code always uses the official SDK."""

import json
import os
import shutil
import subprocess
from types import SimpleNamespace


class ClaudeCodeClient:
    def __init__(self, binary: str | None = None, timeout: int = 120):
        self.binary = binary or os.getenv("CLAUDE_BIN") or shutil.which("claude") or "claude"
        self.timeout = timeout
        self.messages = self
        self.last_model: str | None = None

    def create(self, *, model: str, max_tokens: int, system: str, messages: list[dict]) -> SimpleNamespace:
        prompt = messages[-1]["content"]
        cmd = [self.binary, "-p", "--model", model, "--output-format", "json", "--tools", "", "--system-prompt", system]
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        proc = subprocess.run(
            cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", timeout=self.timeout, env=env
        )
        if proc.returncode != 0:
            raise RuntimeError(f"claude CLI failed: {proc.stderr[:500] or proc.stdout[:500]}")
        data = json.loads(proc.stdout)
        self.last_model = next(iter(data.get("modelUsage", {})), model)
        usage = data.get("usage", {})
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=data.get("result", ""))],
            usage=SimpleNamespace(
                input_tokens=usage.get("input_tokens", 0)
                + usage.get("cache_read_input_tokens", 0)
                + usage.get("cache_creation_input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
            ),
        )
