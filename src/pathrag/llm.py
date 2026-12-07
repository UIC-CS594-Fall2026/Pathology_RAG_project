import hashlib
import json
import os
import time
from pathlib import Path

import requests


class LLMCache:

    def __init__(self, path):
        self.path = Path(path) if path else None
        self.data = {}
        if self.path and self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                        self.data[row["key"]] = row["response"]
                    except (json.JSONDecodeError, KeyError):
                        continue  # half-written last line after a crash

    @staticmethod
    def make_key(*parts):
        return hashlib.sha256("\x1f".join(map(str, parts)).encode()).hexdigest()

    def get(self, key):
        return self.data.get(key)

    def put(self, key, response):
        self.data[key] = response
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "response": response}) + "\n")


class BaseLLM:
    name = "base"

    def __init__(self, model, temperature=0.0, max_tokens=300, cache_path=None):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.cache = LLMCache(cache_path)
        self.last_call_cached = False

    def chat(self, system, user, json_mode=True):
        key = LLMCache.make_key(self.name, self.model, self.temperature, json_mode, system, user)
        hit = self.cache.get(key)
        if hit is not None:
            self.last_call_cached = True
            return hit
        self.last_call_cached = False
        out = self._chat(system, user, json_mode)
        self.cache.put(key, out)
        return out

    def _chat(self, system, user, json_mode):
        raise NotImplementedError


class OllamaLLM(BaseLLM):
    name = "ollama"

    def __init__(self, model, url="http://localhost:11434", **kw):
        super().__init__(model, **kw)
        self.url = url.rstrip("/")

    def _chat(self, system, user, json_mode):
        body = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens,
                        "seed": 42},
        }
        if json_mode:
            body["format"] = "json"
        for attempt in range(3):
            try:
                r = requests.post(f"{self.url}/api/chat", json=body, timeout=300)
                r.raise_for_status()
                return r.json()["message"]["content"]
            except requests.RequestException as e:
                if attempt == 2:
                    raise RuntimeError(
                        f"Ollama call failed ({e}). Is Ollama running and is "
                        f"'{self.model}' pulled? Try: ollama pull {self.model}") from e
                time.sleep(2)


class OpenAILLM(BaseLLM):

    name = "openai"

    def __init__(self, model, base_url="https://api.openai.com/v1", **kw):
        super().__init__(model, **kw)
        from dotenv import load_dotenv
        load_dotenv()
        self.key = os.environ.get("OPENAI_API_KEY")
        if not self.key:
            raise RuntimeError("OPENAI_API_KEY not set (copy .env.example to .env)")
        self.base_url = base_url.rstrip("/")

    def _chat(self, system, user, json_mode):
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        r = requests.post(f"{self.base_url}/chat/completions", json=body, timeout=120,
                          headers={"Authorization": f"Bearer {self.key}"})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class EchoLLM(BaseLLM):
    name = "echo"

    def __init__(self, model="echo", response=None, **kw):
        super().__init__(model, **kw)
        self.response = response or json.dumps(
            {"answer": "yes", "description": "Looks like [1].", "citations": [1]})
        self.calls = []

    def _chat(self, system, user, json_mode):
        self.calls.append((system, user))
        return self.response


def get_llm(cfg, backend=None, model=None):
    c = cfg["llm"]
    backend = backend or c["backend"]
    model = model or c["model"]
    cache = cfg["paths"]["artifacts"] / "llm_cache.jsonl"
    kw = {"temperature": c["temperature"], "max_tokens": c["max_tokens"], "cache_path": cache}
    if backend == "ollama":
        return OllamaLLM(model, url=c.get("ollama_url", "http://localhost:11434"), **kw)
    if backend == "openai":
        return OpenAILLM(model, base_url=c.get("openai_base_url", "https://api.openai.com/v1"), **kw)
    if backend == "echo":
        return EchoLLM(model, **kw)
    raise ValueError(f"unknown llm backend: {backend}")
