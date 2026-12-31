"""JSONL Harbor task catalog provider with the same native task lock contract."""
from harborrl.tasks.provider import NativeTaskProvider


class JsonlTaskProvider(NativeTaskProvider):
    provider_id = "harbor_jsonl"
    jsonl = True
