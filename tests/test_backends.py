"""Real, on-device backend tests -- no mocks. mlx always runs locally;
afm requires macOS 26+ with Apple Intelligence enabled."""

import pytest

from orchard.backends import get_backend


@pytest.fixture(autouse=True)
def _skip_afm_if_unavailable(request):
    if "afm" in request.node.name:
        import applefoundationmodels as afm

        if not afm.apple_intelligence_available():
            pytest.skip("Apple Intelligence not available on this machine")


def test_mlx_backend_generates_real_output():
    backend = get_backend("mlx")
    result = backend.generate("Reply with exactly the word: pong")
    assert "pong" in result.lower()


def test_afm_backend_generates_real_output():
    backend = get_backend("afm")
    result = backend.generate("Reply with exactly the word: pong")
    assert "pong" in result.lower()


def test_unknown_backend_raises():
    with pytest.raises(ValueError, match="Unknown backend"):
        get_backend("gpt5")
