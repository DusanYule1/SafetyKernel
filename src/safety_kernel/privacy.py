"""Release-source privacy audit."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import re


@dataclass(frozen=True)
class AuditFinding:
    path: str
    category: str
    message: str


class RepositoryPrivacyError(RuntimeError):
    """Raised when a repository is not safe for release."""


_WEIGHT_EXTENSIONS = {"." + item for item in ("bin", "ckpt", "pt", "pth", "safetensors")}
_DATA_EXTENSIONS = {"." + item for item in ("arrow", "csv", "jsonl", "parquet")}
_MAX_FIXTURE_BYTES = 64 * 1024
_PRIVACY_EXAMPLE_MARKER = "# privacy-test-example"
_BINARY_SIGNATURES = (
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    importlib.util.MAGIC_NUMBER,
)

_CONTENT_RULES = (
    (
        "local_path",
        re.compile("file:" + r"/{2,}[^\s\"']+", re.IGNORECASE),
        "contains a file URI",
    ),
    (
        "local_path",
        re.compile(
            r"(?i)(?<![:/A-Za-z0-9_.])(?:"
            r"/(?:[A-Za-z0-9._~-]+/)*[A-Za-z0-9._~-]+|"
            r"~(?:[/\\]|[A-Za-z][^/\\]*[/\\]))"
        ),
        "contains a local absolute path or home reference",
    ),
    (
        "windows_path",
        re.compile(
            r"(?:(?<![A-Za-z0-9_])[A-Z]:(?:[\\/][^\s\"']*|[A-Za-z0-9_.-]{2,})|"
            r"(?i:(?:(?<![A-Za-z0-9_])[\"']|(?<=[\s=]))\\(?!\\)[A-Za-z0-9_.-]{2,})|"
            r"(?i:\\\\[A-Za-z0-9_.-]+\\[A-Za-z0-9_$.-]+))"
        ),
        "contains a Windows or UNC path",
    ),
    (
        "secret",
        re.compile(
            r"(?i)(?:\bbearer\s+[A-Za-z0-9._-]{8,}|"
            r"(?<![A-Za-z0-9_])[\"']?(?:api[_-]?key|token|secret|password|passwd|client_secret|"
            r"access_token|github_token|aws_access_key_id|aws_secret_access_key)[\"']?\s*[:=]\s*"
            r"[\"']?(?!(?:example|replace-me|changeme|dummy|placeholder|your[-_])[\"']?(?:\s|$))"
            r"[A-Za-z0-9._~+/=-][A-Za-z0-9._~+/=-]{7,}[\"']?|"
            r"(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{12,}|hf_[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9_-]{12,}|"
            r"github_pat_[A-Za-z0-9_]{20,}|(?:AKIA|ASIA)[A-Z0-9]{16})|"
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----)"
        ),
        "contains credential-like material",
    ),
    (
        "machine_metadata",
        re.compile(
            r"(?i)[\"']?(?:host" + r"name|user" + r"name|machine_id|mac_address|cwd|home_dir|ip_address)[\"']?\s*[:=]"
        ),
        "contains machine-specific metadata",
    ),
    (
        "machine_metadata",
        re.compile(
            r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}"
            r"(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])"
        ),
        "contains an IP address",
    ),
    (
        "research_" + "workspace",
        re.compile(
            r"(?i)\b(?:research_" + r"workspace|wts_" + r"test)\b"
        ),
        "imports a forbidden research workspace",
    ),
)


def _is_description_match_allowed(
    relative: Path, category: str, line: str, match_column: int
) -> bool:
    parts = relative.parts
    if not (bool(parts and parts[0] == "docs") or parts[:2] == ("tests", "privacy")):
        return False
    return f"{_PRIVACY_EXAMPLE_MARKER}:{category}" in line


def _is_approved_fixture(path: Path, relative: Path) -> bool:
    parts = relative.parts
    if not (len(parts) >= 3 and parts[:2] == ("tests", "fixtures")):
        return False
    try:
        if path.stat().st_size > _MAX_FIXTURE_BYTES or path.suffix.lower() != ".jsonl":
            return False
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return bool(records) and all(isinstance(record, dict) and record.get("synthetic") is True for record in records)


def _decode_source(raw_content: bytes) -> str | None:
    if raw_content.startswith(_BINARY_SIGNATURES):
        return None
    if raw_content.startswith(b"\xef\xbb\xbf"):
        return raw_content.decode("utf-8-sig")
    if raw_content.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw_content.decode("utf-16")

    if b"\x00" in raw_content:
        even = raw_content[0::2]
        odd = raw_content[1::2]
        even_nuls = even.count(0)
        odd_nuls = odd.count(0)
        if odd and odd_nuls / len(odd) >= 0.3 and even_nuls / len(even) <= 0.1:
            return raw_content.decode("utf-16-le")
        if even and even_nuls / len(even) >= 0.3 and odd_nuls / len(odd) <= 0.1:
            return raw_content.decode("utf-16-be")
        raise UnicodeError("unrecognized NUL-containing content")

    return raw_content.decode("utf-8")


def audit_repository(root: str | os.PathLike[str]) -> list[AuditFinding]:
    """Return deterministic findings for release-sensitive files and source text."""
    base = Path(root)
    if base.is_symlink():
        return [AuditFinding(".", "symlink", "symlinks are not allowed in release source")]
    if not base.exists():
        return [AuditFinding(".", "audit_error", "audit root does not exist")]
    if not base.is_dir():
        return [AuditFinding(".", "audit_error", "audit root is not a directory")]
    findings: list[AuditFinding] = []

    def traversal_error(error: OSError) -> None:
        findings.append(AuditFinding(".", "audit_error", "repository traversal failed"))

    for current, dirs, files in os.walk(base, onerror=traversal_error):
        dirs.sort()
        current_path = Path(current)
        for directory in list(dirs):
            path = current_path / directory
            if path.is_symlink():
                relative_text = path.relative_to(base).as_posix()
                findings.append(
                    AuditFinding(relative_text, "symlink", "symlinks are not allowed in release source")
                )
                dirs.remove(directory)
        for filename in sorted(files):
            path = current_path / filename
            relative = path.relative_to(base)
            relative_text = relative.as_posix()
            suffix = path.suffix.lower()

            if path.is_symlink():
                findings.append(
                    AuditFinding(relative_text, "symlink", "symlinks are not allowed in release source")
                )
                continue

            if filename.startswith("\\" * 2) or re.search(
                r"(?i)(?:^|[/\\])[A-Z]:[\\/]", relative_text
            ) or re.match(
                r"(?i)^[A-Z]:[\\/]", filename
            ):
                findings.append(AuditFinding(relative_text, "windows_path", "filename is a Windows path"))
            if suffix in _WEIGHT_EXTENSIONS:
                findings.append(AuditFinding(relative_text, "model_weight", "model weight files are not releasable"))
            if suffix in _DATA_EXTENSIONS and not _is_approved_fixture(path, relative):
                findings.append(AuditFinding(relative_text, "data_dump", "data dumps must remain external"))

            try:
                raw_content = path.read_bytes()
            except OSError:
                findings.append(AuditFinding(relative_text, "audit_error", "file read failed"))
                continue
            try:
                content = _decode_source(raw_content)
            except (UnicodeDecodeError, UnicodeError):
                findings.append(
                    AuditFinding(
                        relative_text,
                        "audit_error",
                        "file decode failed: expected UTF-8 or UTF-16 text or recognized binary",
                    )
                )
                continue
            if content is None:
                continue
            for category, pattern, message in _CONTENT_RULES:
                for match in pattern.finditer(content):
                    line_start = content.rfind("\n", 0, match.start()) + 1
                    line_end = content.find("\n", match.end())
                    line = content[line_start : line_end if line_end >= 0 else len(content)]
                    if not _is_description_match_allowed(
                        relative, category, line, match.start() - line_start
                    ):
                        findings.append(AuditFinding(relative_text, category, message))
                        break
    return sorted(findings, key=lambda finding: (finding.path, finding.category, finding.message))


def assert_repository_safe(root: str | os.PathLike[str]) -> None:
    """Raise with a concise report when release-sensitive content is present."""
    findings = audit_repository(root)
    if findings:
        details = "; ".join(f"{finding.category}: {finding.path}" for finding in findings)
        raise RepositoryPrivacyError(details)
