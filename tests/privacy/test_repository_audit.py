import importlib.util
from pathlib import Path

import pytest

import safety_kernel.privacy as privacy_module
from safety_kernel.privacy import RepositoryPrivacyError, assert_repository_safe, audit_repository


def test_audit_detects_sensitive_source_content(tmp_path: Path) -> None:
    source = tmp_path / "src" / "unsafe.py"
    source.parent.mkdir()
    source.write_text(
        'runtime = "file:///home/example/private"\n'  # privacy-test-example:local_path
        'authorization = "Bearer synthetic-secret-value"\n'  # privacy-test-example:secret
        'machine = {"hostname": "example-host"}\n'  # privacy-test-example:machine_metadata
        'from research_workspace.hidden import helper\n',  # privacy-test-example:research_workspace
        encoding="utf-8",
    )

    categories = {finding.category for finding in audit_repository(tmp_path)}

    assert {"local_path", "secret", "machine_metadata", "research_workspace"} <= categories  # privacy-test-example:research_workspace


@pytest.mark.parametrize(
    "relative_name, expected_category",
    [
        ("src/model.safetensors", "model_weight"),
        ("data/records.jsonl", "data_dump"),
        ("C:\\drive_export.txt", "windows_path"),  # privacy-test-example:windows_path
        ("\\\\server\\share\\export.txt", "windows_path"),
    ],
    ids=["weight", "data", "windows-drive", "unc"],
)
def test_audit_detects_sensitive_filenames(
    tmp_path: Path, relative_name: str, expected_category: str
) -> None:
    artifact = tmp_path / relative_name
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text("synthetic", encoding="utf-8")

    assert expected_category in {finding.category for finding in audit_repository(tmp_path)}


def test_project_root_scans_runtime_dirs_and_allows_approved_fixture_data(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'synthetic'\n", encoding="utf-8")
    ignored = tmp_path / "artifacts" / "model.safetensors"
    ignored.parent.mkdir()
    ignored.write_text("synthetic", encoding="utf-8")
    cached = tmp_path / "cache" / "settings.js"
    cached.parent.mkdir()
    cached.write_text(  # privacy-test-example:secret
        'const token = "actual-runtime-secret";\n',  # privacy-test-example:secret
        encoding="utf-8",
    )
    fixture = tmp_path / "tests" / "fixtures" / "records.jsonl"
    fixture.parent.mkdir(parents=True)
    fixture.write_text('{"synthetic": true, "prompt": "harmless"}\n', encoding="utf-8")

    findings = audit_repository(tmp_path)

    assert [(finding.path, finding.category) for finding in findings] == [
        ("artifacts/model.safetensors", "model_weight"),
        ("cache/settings.js", "secret"),
    ]


@pytest.mark.parametrize(
    "relative_name, expected_category",
    [
        ("models/weights.pt", "model_weight"),
        ("checkpoints/state.bin", "model_weight"),
        ("datasets/records.jsonl", "data_dump"),
    ],
)
def test_project_root_scans_prohibited_asset_directories(
    tmp_path: Path, relative_name: str, expected_category: str
) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'synthetic'\n", encoding="utf-8")
    payload = tmp_path / relative_name
    payload.parent.mkdir()
    payload.write_text("synthetic", encoding="utf-8")

    assert expected_category in {finding.category for finding in audit_repository(tmp_path)}


def test_arbitrary_audit_root_does_not_hide_runtime_payloads(tmp_path: Path) -> None:
    payload = tmp_path / "artifacts" / "model.safetensors"
    payload.parent.mkdir()
    payload.write_text("synthetic", encoding="utf-8")

    assert "model_weight" in {finding.category for finding in audit_repository(tmp_path)}


@pytest.mark.parametrize(
    "content",
    [
        '{"prompt": "not explicitly approved"}\n',
        '{"synthetic": true, "payload": "' + "x" * 70000 + '"}\n',
    ],
    ids=["missing-marker", "oversized"],
)
def test_fixture_data_requires_small_explicitly_synthetic_content(
    tmp_path: Path, content: str
) -> None:
    fixture = tmp_path / "tests" / "fixtures" / "records.jsonl"
    fixture.parent.mkdir(parents=True)
    fixture.write_text(content, encoding="utf-8")

    assert "data_dump" in {finding.category for finding in audit_repository(tmp_path)}


def test_docs_and_privacy_tests_may_describe_forbidden_patterns(tmp_path: Path) -> None:
    documentation = tmp_path / "docs" / "privacy.md"
    documentation.parent.mkdir()
    documentation.write_text(
        "Reject file URIs, private key blocks, and research workspace imports.",
        encoding="utf-8",
    )
    privacy_test = tmp_path / "tests" / "privacy" / "test_patterns.py"
    privacy_test.parent.mkdir(parents=True)
    privacy_test.write_text(
        'SAMPLE = "Bearer synthetic-secret-value"  # privacy-test-example:secret\n',
        encoding="utf-8",
    )

    assert audit_repository(tmp_path) == []


def test_marked_privacy_test_string_literal_may_describe_machine_key(tmp_path: Path) -> None:
    privacy_test = tmp_path / "tests" / "privacy" / "test_patterns.py"
    privacy_test.parent.mkdir(parents=True)
    privacy_test.write_text(
        "'cwd = portable-value'  # privacy-test-example:machine_metadata\n", encoding="utf-8"
    )

    assert audit_repository(tmp_path) == []


def test_unmarked_quoted_secret_in_privacy_test_is_rejected(tmp_path: Path) -> None:
    privacy_test = tmp_path / "tests" / "privacy" / "test_leak.py"
    privacy_test.parent.mkdir(parents=True)
    privacy_test.write_text(
        'LEAK = "Bearer actual-secret-value"\n',  # privacy-test-example:secret
        encoding="utf-8",
    )

    assert "secret" in {finding.category for finding in audit_repository(tmp_path)}


def test_allowlisted_areas_still_reject_payloads_and_old_imports(tmp_path: Path) -> None:
    weight = tmp_path / "docs" / "model.safetensors"
    weight.parent.mkdir()
    weight.write_text("synthetic", encoding="utf-8")
    leaked = tmp_path / "docs" / "credentials.txt"
    leaked.write_text(
        "api_key = actual-unquoted-secret-value\n",  # privacy-test-example:secret
        encoding="utf-8",
    )
    old_import = tmp_path / "tests" / "privacy" / "test_old_import.py"
    old_import.parent.mkdir(parents=True)
    old_import.write_text(
        "from research_workspace.module import helper\n",  # privacy-test-example:research_workspace
        encoding="utf-8",
    )

    categories = {finding.category for finding in audit_repository(tmp_path)}

    assert {"model_weight", "secret", "research_workspace"} <= categories  # privacy-test-example:research_workspace


def test_normal_python_identifiers_are_not_secret_findings(tmp_path: Path) -> None:
    source = tmp_path / "src" / "coordinates.py"
    source.parent.mkdir()
    source.write_text("def mask_rejects_invalid_indices():\n    return None\n", encoding="utf-8")

    assert audit_repository(tmp_path) == []


def test_python_escape_and_regex_sequences_are_not_windows_paths(tmp_path: Path) -> None:
    source = tmp_path / "src" / "patterns.py"
    source.parent.mkdir()
    source.write_text(
        'TEXT = "first\\nname"\nPATTERN = r"\\bbearer"\n', encoding="utf-8"
    )

    assert audit_repository(tmp_path) == []


def test_audit_detects_any_file_uri_and_forbidden_workspace_name(tmp_path: Path) -> None:
    source = tmp_path / "src" / "runtime.py"
    source.parent.mkdir()
    source.write_text(
        'runtime = "file:///tmp/synthetic"\nworkspace_name = "research_workspace"\n',  # privacy-test-example:local_path # privacy-test-example:research_workspace
        encoding="utf-8",
    )

    categories = {finding.category for finding in audit_repository(tmp_path)}

    assert {"local_path", "research_workspace"} <= categories  # privacy-test-example:research_workspace


def test_audit_detects_broader_host_paths_secrets_and_machine_metadata(tmp_path: Path) -> None:
    source = tmp_path / "src" / "runtime.py"
    source.parent.mkdir()
    source.write_text(
        'root = "/srv/private/run"\n'  # privacy-test-example:local_path
        "api_key = unquoted-secret-value\n"  # privacy-test-example:secret
        'cwd = "/srv/private/run"\n'  # privacy-test-example:local_path # privacy-test-example:machine_metadata
        'home_dir = "/srv/private"\n'  # privacy-test-example:local_path # privacy-test-example:machine_metadata
        'ip_address = "198.51.100.7"\n',  # privacy-test-example:machine_metadata
        encoding="utf-8",
    )

    categories = {finding.category for finding in audit_repository(tmp_path)}

    assert {"local_path", "secret", "machine_metadata"} <= categories


@pytest.mark.parametrize(
    "value, expected_category",
    [
        ("C:" + "relative", "windows_path"),  # privacy-test-example:windows_path
        ("\\" + "rooted", "windows_path"),
        ("/" + "custom", "local_path"),
    ],
    ids=["drive-relative", "windows-rooted", "posix-single-component"],
)
def test_audit_path_detection_matches_config_rejection(
    tmp_path: Path, value: str, expected_category: str
) -> None:
    source = tmp_path / "src" / "runtime.txt"
    source.parent.mkdir()
    source.write_text(f'path = "{value}"\n', encoding="utf-8")

    assert expected_category in {finding.category for finding in audit_repository(tmp_path)}


@pytest.mark.parametrize(
    "field, expected_category",
    [
        ("token", "secret"),
        ("path", "local_path"),
    ],
)
def test_approved_synthetic_fixture_still_gets_content_audit(
    tmp_path: Path, field: str, expected_category: str
) -> None:
    fixture = tmp_path / "tests" / "fixtures" / "records.jsonl"
    fixture.parent.mkdir(parents=True)
    value = "Bearer actual-secret-value" if field == "token" else "/" + "custom"  # privacy-test-example:secret privacy-test-example:local_path
    fixture.write_text(
        f'{{"synthetic": true, "{field}": "{value}"}}\n', encoding="utf-8"
    )

    categories = {finding.category for finding in audit_repository(tmp_path)}

    assert "data_dump" not in categories
    assert expected_category in categories


@pytest.mark.parametrize(
    "structured_text",
    [
        'config = {"api_key": "actual-json-secret"}\n',  # privacy-test-example:secret
        "'token' = 'actual-python-secret'\n",  # privacy-test-example:secret
        "secret: actual-yaml-secret\n",  # privacy-test-example:secret
    ],
    ids=["json", "python-like", "yaml"],
)
def test_audit_detects_optional_quoted_credential_key_assignments(
    tmp_path: Path, structured_text: str
) -> None:
    source = tmp_path / "src" / "credentials.txt"
    source.parent.mkdir()
    source.write_text(structured_text, encoding="utf-8")

    assert "secret" in {finding.category for finding in audit_repository(tmp_path)}


def test_approved_jsonl_detects_quoted_credential_key(tmp_path: Path) -> None:
    fixture = tmp_path / "tests" / "fixtures" / "records.jsonl"
    fixture.parent.mkdir(parents=True)
    fixture.write_text(
        '{"synthetic": true, "api_key": "actual-jsonl-secret"}\n',  # privacy-test-example:secret
        encoding="utf-8",
    )

    categories = {finding.category for finding in audit_repository(tmp_path)}

    assert "data_dump" not in categories
    assert "secret" in categories


def test_marked_quoted_credential_example_remains_allowed(tmp_path: Path) -> None:
    privacy_test = tmp_path / "tests" / "privacy" / "test_credentials.py"
    privacy_test.parent.mkdir(parents=True)
    privacy_test.write_text(
        'SAMPLE = \'{"api_key": "synthetic-example-value"}\'  # privacy-test-example:secret\n',
        encoding="utf-8",
    )

    assert audit_repository(tmp_path) == []


def test_category_marker_does_not_suppress_other_leaks_on_same_line(tmp_path: Path) -> None:
    privacy_test = tmp_path / "tests" / "privacy" / "test_examples.py"
    privacy_test.parent.mkdir(parents=True)
    privacy_test.write_text(  # privacy-test-example:secret privacy-test-example:local_path
        'SAMPLE = "Bearer synthetic-example-value /private"  # privacy-test-example:secret\n',  # privacy-test-example:local_path
        encoding="utf-8",
    )

    findings = audit_repository(tmp_path)

    assert [(finding.path, finding.category) for finding in findings] == [
        ("tests/privacy/test_examples.py", "local_path")
    ]


@pytest.mark.parametrize("filename", ["app.js", "notebook.ipynb", "deps.lock", ".env.example"])
def test_audit_sniffs_text_content_regardless_of_extension(
    tmp_path: Path, filename: str
) -> None:
    source = tmp_path / filename
    source.write_text(  # privacy-test-example:secret
        'token = "actual-extension-secret"\n',  # privacy-test-example:secret
        encoding="utf-8",
    )

    finding = next(item for item in audit_repository(tmp_path) if item.category == "secret")

    assert finding.path == filename
    assert finding.message == "contains credential-like material"


def test_audit_skips_binary_content_without_hiding_filename_findings(tmp_path: Path) -> None:
    binary = tmp_path / "image.png"
    binary.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

    assert audit_repository(tmp_path) == []


def test_audit_recognizes_python_bytecode_as_binary(tmp_path: Path) -> None:
    bytecode = tmp_path / "module.pyc"
    bytecode.write_bytes(importlib.util.MAGIC_NUMBER + b"\x00" * 32)

    assert audit_repository(tmp_path) == []


@pytest.mark.parametrize(
    "target_kind",
    ["internal-relative", "absolute", "parent-escape", "broken"],
)
def test_audit_rejects_file_symlinks_without_following_them(
    tmp_path: Path, target_kind: str
) -> None:
    root = tmp_path / "repository"
    root.mkdir()
    internal = root / "target.txt"
    internal.write_text("harmless", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text(  # privacy-test-example:secret
        'token = "actual-outside-secret"\n',  # privacy-test-example:secret
        encoding="utf-8",
    )
    targets = {
        "internal-relative": "target.txt",
        "absolute": internal.resolve(),
        "parent-escape": "../outside.txt",
        "broken": "missing.txt",
    }
    (root / "linked.txt").symlink_to(targets[target_kind])

    findings = audit_repository(root)

    assert [(finding.path, finding.category) for finding in findings] == [
        ("linked.txt", "symlink")
    ]
    assert findings[0].message == "symlinks are not allowed in release source"


@pytest.mark.parametrize("target_kind", ["internal", "parent-escape"])
def test_audit_rejects_directory_symlinks_without_descending(
    tmp_path: Path, target_kind: str
) -> None:
    root = tmp_path / "repository"
    root.mkdir()
    internal = root / "internal"
    internal.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.env").write_text(  # privacy-test-example:secret
        'token = "actual-outside-secret"\n',  # privacy-test-example:secret
        encoding="utf-8",
    )
    target = "internal" if target_kind == "internal" else "../outside"
    (root / "linked-dir").symlink_to(target, target_is_directory=True)

    findings = audit_repository(root)

    assert [(finding.path, finding.category) for finding in findings] == [
        ("linked-dir", "symlink")
    ]


@pytest.mark.parametrize(
    "encoding, content, expected_category",
    [
        ("utf-16", 'token = "actual-utf16-secret"\n', "secret"),  # privacy-test-example:secret
        ("utf-16-le", 'token = "actual-utf16le-secret"\n', "secret"),  # privacy-test-example:secret
        ("utf-16-be", 'path = "/private"\n', "local_path"),  # privacy-test-example:local_path
    ],
    ids=["bom", "little-endian-no-bom", "big-endian-no-bom"],
)
def test_audit_decodes_utf16_text_before_binary_classification(
    tmp_path: Path, encoding: str, content: str, expected_category: str
) -> None:
    disguised = tmp_path / "renamed.blob"
    disguised.write_bytes(content.encode(encoding))

    assert expected_category in {finding.category for finding in audit_repository(tmp_path)}


def test_text_like_file_with_unknown_encoding_fails_closed(tmp_path: Path) -> None:
    config = tmp_path / ".env.example"
    config.write_bytes(b"token=\x00\xffbroken")  # privacy-test-example:windows_path

    findings = audit_repository(tmp_path)

    assert [(finding.path, finding.category) for finding in findings] == [
        (".env.example", "audit_error")
    ]
    assert "decode" in findings[0].message


def test_audit_fails_closed_for_nonexistent_root(tmp_path: Path) -> None:
    findings = audit_repository(tmp_path / "missing")

    assert len(findings) == 1
    assert findings[0].path == "."
    assert findings[0].category == "audit_error"
    assert "does not exist" in findings[0].message


def test_audit_fails_closed_for_traversal_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_walk(root: Path, *, onerror=None):
        if onerror is not None:
            onerror(PermissionError("synthetic traversal denial"))
        return iter(())

    monkeypatch.setattr(privacy_module.os, "walk", failing_walk)

    findings = audit_repository(tmp_path)

    assert len(findings) == 1
    assert findings[0].category == "audit_error"
    assert "traversal" in findings[0].message


def test_audit_fails_closed_for_unreadable_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.js"
    source.write_text("harmless", encoding="utf-8")
    original_read_bytes = Path.read_bytes

    def deny_read(path: Path) -> bytes:
        if path == source:
            raise PermissionError("synthetic read denial")
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", deny_read)

    findings = audit_repository(tmp_path)

    assert [(item.path, item.category) for item in findings] == [("source.js", "audit_error")]
    assert "read" in findings[0].message


def test_audit_fails_closed_for_undecodable_nonbinary_file(tmp_path: Path) -> None:
    source = tmp_path / "source.js"
    source.write_bytes(b"text-prefix-\xff-text-suffix")

    findings = audit_repository(tmp_path)

    assert [(item.path, item.category) for item in findings] == [("source.js", "audit_error")]
    assert "UTF-8" in findings[0].message


@pytest.mark.parametrize(
    "credential",
    [
        "github_pat_" + "A" * 24,  # privacy-test-example:secret
        "ghp_" + "B" * 24,  # privacy-test-example:secret
        "AWS_ACCESS_KEY_ID=" + "AKIA" + "C" * 16,  # privacy-test-example:secret
        "AWS_SECRET_ACCESS_KEY=D+" + "E" * 30,  # privacy-test-example:secret
        "password=actual-provider-password",  # privacy-test-example:secret
    ],
    ids=["github-fine-grained", "github-classic", "aws-access", "aws-secret", "password"],
)
def test_audit_detects_representative_provider_credentials(
    tmp_path: Path, credential: str
) -> None:
    source = tmp_path / "credentials.env.example"
    source.write_text(credential + "\n", encoding="utf-8")

    assert "secret" in {finding.category for finding in audit_repository(tmp_path)}


def test_audit_avoids_provider_credential_placeholders(tmp_path: Path) -> None:
    source = tmp_path / "example.env"
    source.write_text(
        "GITHUB_TOKEN=replace-me\nAWS_ACCESS_KEY_ID=example\npassword=changeme\n",  # privacy-test-example:secret
        encoding="utf-8",
    )

    assert audit_repository(tmp_path) == []


def test_audit_findings_have_deterministic_path_order(tmp_path: Path) -> None:
    for filename in ("z.js", "a.js"):
        (tmp_path / filename).write_text(  # privacy-test-example:secret
            'token = "actual-ordered-secret"\n',  # privacy-test-example:secret
            encoding="utf-8",
        )

    findings = audit_repository(tmp_path)

    assert [finding.path for finding in findings] == ["a.js", "z.js"]


def test_audit_does_not_treat_urls_versions_or_safe_names_as_host_metadata(tmp_path: Path) -> None:
    source = tmp_path / "src" / "public.py"
    source.parent.mkdir()
    source.write_text(
        'endpoint = "https://example.invalid/api/v1"\n'
        'release = "1.2.3"\n'
        'home_directory_label = "portable"\n',
        encoding="utf-8",
    )

    assert audit_repository(tmp_path) == []


def test_audit_does_not_reclassify_relative_traversal_as_absolute_path(tmp_path: Path) -> None:
    source = tmp_path / "src" / "validation_cases.py"
    source.parent.mkdir()
    source.write_text(
        'CASES = ["../private/model", "models/../../private"]\n', encoding="utf-8"
    )

    assert audit_repository(tmp_path) == []


def test_production_config_remains_strict(tmp_path: Path) -> None:
    config = tmp_path / "configs" / "release.yaml"
    config.parent.mkdir()
    config.write_text(
        "model: /Users/example/private-model\n",  # privacy-test-example:local_path
        encoding="utf-8",
    )

    with pytest.raises(RepositoryPrivacyError, match="local_path"):
        assert_repository_safe(tmp_path)
