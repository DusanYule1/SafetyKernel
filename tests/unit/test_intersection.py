import pytest

from safety_kernel.discovery.intersection import DEFAULT_LANGUAGES, build_safety_kernel
from safety_kernel.schemas import Coordinate, CoordinateMask, SCHEMA_VERSION


def _metadata() -> dict[str, object]:
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": "synthetic-experiment",
        "config_sha256": "a" * 64,
        "seed": 7,
        "model_id": "example/tiny-model",
        "model_revision": "revision-1",
    }


def _selections():
    common = [Coordinate("a", 2), Coordinate("b", 0)]
    return {
        language: common + [Coordinate("a", index + 10)]
        for index, language in enumerate(DEFAULT_LANGUAGES)
    }


def _digests():
    return {
        language: str(index) * 64
        for index, language in enumerate(DEFAULT_LANGUAGES, 1)
    }


def test_build_safety_kernel_uses_exact_six_language_intersection() -> None:
    result = build_safety_kernel(
        _selections(), metadata=_metadata(), top_k=3,
        source_digests=_digests(),
    )

    assert isinstance(result.mask, CoordinateMask)
    assert result.mask.languages == DEFAULT_LANGUAGES
    assert result.mask.coordinates_by_module == {"a": (2,), "b": (0,)}
    assert result.mask.selection_rule == "exact_intersection_of_language_top_k_positive_delta"
    assert result.mask.top_k == 3
    assert tuple(result.mask.source_digests) == DEFAULT_LANGUAGES
    assert result.mask.selection_sizes == {language: 3 for language in DEFAULT_LANGUAGES}
    assert result.mask.allow_selection_shortfall is False
    assert result.overlap_matrix["en"]["en"] == 3
    assert result.overlap_matrix["en"]["zh"] == 2
    assert result.overlap_matrix["zh"]["en"] == 2


def test_intersection_requires_exact_unique_configured_languages() -> None:
    selections = _selections()
    selections["extra"] = [Coordinate("a", 2)]
    with pytest.raises(ValueError, match="required languages"):
        build_safety_kernel(selections, metadata=_metadata(), top_k=3)

    with pytest.raises(ValueError, match="unique"):
        build_safety_kernel({}, metadata=_metadata(), top_k=1, required_languages=("en", "en"))


@pytest.mark.parametrize("languages", ["en", b"en"])
def test_intersection_rejects_scalar_required_languages(languages) -> None:
    with pytest.raises(ValueError, match="required_languages must be a sequence"):
        build_safety_kernel(
            {},
            metadata=_metadata(),
            top_k=1,
            source_digests={},
            required_languages=languages,
        )


@pytest.mark.parametrize(
    "metadata,match",
    [
        (None, "metadata must be a mapping"),
        ({"schema_version": SCHEMA_VERSION}, "metadata fields"),
        ({**_metadata(), "unexpected": "value"}, "metadata fields"),
        ({**_metadata(), "seed": "7"}, "seed"),
    ],
)
def test_intersection_rejects_malformed_metadata_with_stable_value_error(metadata, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        build_safety_kernel(
            _selections(),
            metadata=metadata,
            top_k=3,
            source_digests=_digests(),
        )


def test_intersection_rejects_empty_and_duplicate_language_selections() -> None:
    selections = _selections()
    selections["en"] = []
    with pytest.raises(ValueError, match="nonempty"):
        build_safety_kernel(selections, metadata=_metadata(), top_k=3, source_digests=_digests())

    selections = _selections()
    selections["en"] = [Coordinate("a", 2), Coordinate("a", 2)]
    with pytest.raises(ValueError, match="duplicate"):
        build_safety_kernel(selections, metadata=_metadata(), top_k=3, source_digests=_digests())


def test_intersection_requires_exact_top_k_selection_sizes_by_default() -> None:
    selections = _selections()
    selections["en"] = selections["en"][:2]

    with pytest.raises(ValueError, match="exactly top_k"):
        build_safety_kernel(
            selections, metadata=_metadata(), top_k=3, source_digests=_digests()
        )


def test_explicit_selection_shortfall_records_actual_sizes_and_policy() -> None:
    selections = _selections()
    selections["en"] = selections["en"][:2]

    result = build_safety_kernel(
        selections,
        metadata=_metadata(),
        top_k=3,
        source_digests=_digests(),
        allow_selection_shortfall=True,
    )

    assert result.mask.selection_sizes == {
        **{language: 3 for language in DEFAULT_LANGUAGES},
        "en": 2,
    }
    assert result.mask.allow_selection_shortfall is True


def test_intersection_requires_complete_valid_source_digests() -> None:
    with pytest.raises(ValueError, match="source_digests.*required"):
        build_safety_kernel(_selections(), metadata=_metadata(), top_k=3)

    incomplete = _digests()
    incomplete.pop("bn")
    with pytest.raises(ValueError, match="required languages"):
        build_safety_kernel(
            _selections(), metadata=_metadata(), top_k=3, source_digests=incomplete
        )

    invalid = _digests()
    invalid["en"] = "not-a-hash"
    with pytest.raises(ValueError, match="SHA-256"):
        build_safety_kernel(
            _selections(), metadata=_metadata(), top_k=3, source_digests=invalid
        )


def test_empty_intersection_requires_explicit_permission() -> None:
    selections = {
        language: [Coordinate("m", index)] for index, language in enumerate(DEFAULT_LANGUAGES)
    }
    with pytest.raises(ValueError, match="intersection is empty"):
        build_safety_kernel(selections, metadata=_metadata(), top_k=1, source_digests=_digests())

    result = build_safety_kernel(
        selections, metadata=_metadata(), top_k=1, source_digests=_digests(), allow_empty=True
    )
    assert result.mask.coordinates_by_module == {}


def test_coordinate_mask_extensions_are_backward_compatible() -> None:
    legacy = {
        **_metadata(),
        "languages": ["en"],
        "selection_rule": "legacy-rule",
        "coordinates_by_module": {"m": [1]},
    }
    restored = CoordinateMask.from_dict(legacy)
    assert restored.to_dict() == legacy

    extended = {**legacy, "top_k": 1, "source_digests": {"en": "b" * 64}}
    assert CoordinateMask.from_dict(extended).to_dict() == extended
