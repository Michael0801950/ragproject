"""Shared pytest fixtures and test doubles."""

from collections.abc import Callable

import pytest


@pytest.fixture(autouse=True)
def _pin_pdf_parser_to_pypdf(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the unit suite fast and hermetic.

    The app default is now ``PDF_PARSER=docling`` (heavy, loads ML models). Pin
    every test to pypdf so PDF-loading tests don't invoke Docling when the extra
    happens to be installed locally. Tests that exercise Docling override this
    with ``monkeypatch.setenv("PDF_PARSER", "docling")``.
    """
    monkeypatch.setenv("PDF_PARSER", "pypdf")


@pytest.fixture(autouse=True)
def _pin_vector_backend_to_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the unit suite off the live Milvus collection.

    Milvus is the default backend (pgvector retired 2026-08-26), and
    ``deps._build_vector_store`` reaches it whenever ``VECTOR_BACKEND`` is unset. That
    makes the failure mode environment-dependent in the worst direction: on a machine
    with Milvus running, a test that forgets the variable *passes* while silently
    querying the real corpus; in CI, where nothing listens on 19530, the same test dies
    on a gRPC connection refused. Two rounds of this have already happened --
    ``test_agents_wiring`` searching the 1536-dim corpus with a 32-dim ``FakeEmbedder``
    (2026-08-26), then three provider/auth tests failing CI only (2026-08-28).

    So the suite pins the value rather than leaving it to fall through. This is not the
    offline-by-absence that ``_build_vector_store``'s docstring warns about -- absence is
    exactly what is being removed. Offline is a value, and this is the suite setting it
    once instead of ~700 tests each remembering to.

    Tests that exercise backend *selection* override it explicitly: ``delenv`` to assert
    the real default (``test_get_pipeline_uses_milvus_by_default``), or ``setenv`` to a
    specific value. Both win -- this runs first.
    """
    monkeypatch.setenv("VECTOR_BACKEND", "memory")


class _FakeClock:
    """Deterministic monotonic clock: advances a fixed step on every call."""

    def __init__(self, step: float = 0.001) -> None:
        self._n = 0
        self._step = step

    def __call__(self) -> float:
        self._n += 1
        return self._n * self._step


@pytest.fixture
def fake_clock() -> Callable[..., _FakeClock]:
    """Return a factory for deterministic clocks (each call advances ``step``)."""
    return _FakeClock
