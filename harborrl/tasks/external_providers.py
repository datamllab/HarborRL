"""Discover installed lock producers without loading their entry points.

In harborrl.task_providers.v1 the entry name is the provider ID and the
value is a dotted module followed by :main. A v1 producer accepts tasks_dir,
revision and output and writes a native JSON or JSONL lock. Only the user
runs the producer, outside HarborRL.
"""
from __future__ import annotations

import re
from collections import Counter
from importlib import metadata

from harborrl.math_registry import MATH_REGISTRY

_GROUP = re.compile(r"harborrl\.task_providers\.v([1-9][0-9]{0,3})")
_ID = re.compile(r"[a-z][a-z0-9_-]{0,63}")
_TARGET = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:main", re.ASCII)
_PACKAGE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,126}[A-Za-z0-9])?")
_VERSION = re.compile(r"[0-9][A-Za-z0-9.!+_-]{0,63}")
_METADATA_ERRORS = (AttributeError, KeyError, OSError, TypeError, ValueError)


def _distribution(point):
    # Only expose dependency names. Requirements can contain URLs and markers.
    info = point.dist.metadata
    package, version = info["Name"], info["Version"]
    if not _PACKAGE.fullmatch(package) or not _VERSION.fullmatch(version):
        raise ValueError("Invalid distribution identity")
    dependencies = set()
    for requirement in info.get_all("Requires-Dist", []):
        name = re.split(r"[\s\[(@;<>!=~]", requirement, maxsplit=1)[0]
        if _PACKAGE.fullmatch(name):
            dependencies.add(name)
    return package, version, sorted(dependencies)


def _declarations():
    points = metadata.entry_points()
    for group in points.groups:
        match = _GROUP.fullmatch(group)
        if not match:
            continue
        protocol = int(match[1])
        for point in points.select(group=group):
            if not _ID.fullmatch(point.name):
                continue
            try:
                package, version, dependencies = _distribution(point)
            except _METADATA_ERRORS:
                package, version, dependencies = None, None, []
            valid = package is not None and _TARGET.fullmatch(point.value) is not None
            known = valid and protocol == 1
            yield {
                "id": point.name, "protocol_version": protocol,
                "package": package, "package_version": version, "dependencies": dependencies,
                "status": "declared" if valid else "invalid", "trainable": False,
                "capabilities": ["write_native_json", "write_native_jsonl"] if known else [],
                "required_fields": ["tasks_dir", "revision", "output"] if known else [],
            }


def _scan():
    rows = list(_declarations())
    reserved = {spec.id for spec in MATH_REGISTRY.tasks.items()}
    counts = Counter((row["id"], row["protocol_version"]) for row in rows)
    for row in rows:
        key = row["id"], row["protocol_version"]
        if row["id"] in reserved or counts[key] > 1:
            row["status"] = "conflict"
        elif row["protocol_version"] != 1:
            row["status"] = "unsupported_protocol"
    return sorted(rows, key=lambda row: (row["id"], row["protocol_version"], row["package"] or "",
                                         row["package_version"] or "", row["dependencies"], row["capabilities"]))


def discover_providers() -> list[dict]:
    """Return fresh, JSON-safe declarations. Never register an execution backend."""
    try:
        return _scan()
    except _METADATA_ERRORS:
        # Broken installed entry point metadata must not disable built-in tasks.
        return []


def resolve_provider(provider_id: str, protocol_version: int) -> dict:
    """Check an exact, unambiguous declaration. This grants no trust in its code."""
    if not isinstance(provider_id, str) or not _ID.fullmatch(provider_id):
        raise ValueError("Use a provider ID from 'harborrl options providers'")
    if type(protocol_version) is not int or protocol_version != 1:
        raise ValueError("Unsupported provider protocol. Request protocol version 1.")
    try:
        rows = [row for row in _scan() if row["id"] == provider_id]
    except _METADATA_ERRORS:
        raise ValueError("Cannot read installed entry points. Repair the package metadata and retry.") from None
    if not rows:
        raise ValueError(f"Provider {provider_id} not found. Install a trusted package declaring it for protocol v1.")
    for row in rows:
        if row["protocol_version"] != protocol_version:
            continue
        if row["status"] == "conflict":
            raise ValueError(f"Provider ID conflict for {provider_id}. Remove duplicate packages or rename a reserved ID.")
        if row["status"] != "declared":
            raise ValueError(f"Invalid metadata for {provider_id}. Check the package and its module:main entry point.")
        return row
    raise ValueError(f"Provider {provider_id} has no matching protocol. Install a release declaring protocol v1.")
