"""What actually answers the model stage, for /health. Names and outcomes only: never a key or a prompt."""
from copy import deepcopy

_STATE: dict = {"provider": None, "models": [], "enabled": False, "last": None, "stages": {}}


def configured(provider: str, models, enabled: bool = True) -> None:
    """Record the chain the service will use for the understanding/reply stage."""
    _STATE["provider"] = provider
    _STATE["models"] = [str(model) for model in (models or ())]
    _STATE["enabled"] = bool(enabled)


def record(stage: str, model, ok: bool, error: str | None = None, provider: str | None = None) -> None:
    """Record the outcome of one model call, so /health can say whether the last call worked and who answered."""
    outcome = {"stage": stage, "provider": provider, "model": str(model) if model else None, "ok": bool(ok), "error": error}
    _STATE["last"] = outcome
    # Per stage as well: the understanding, reply and humanize stages each answer their own question, and the
    # most recent call is not always the one someone is asking about.
    _STATE["stages"][stage] = outcome


def reason_of(error) -> str:
    """A short, safe cause for a failed call: the provider's own diagnostic category when it has one."""
    if error is None:
        return "unknown"
    diagnostics = getattr(error, "diagnostics", None) or ()
    for diagnostic in diagnostics:
        category = getattr(diagnostic, "category", None)
        if category:
            return str(category)
    return type(error).__name__


def record_call(stage: str, provider_result=None, error: str | None = None) -> None:
    """Record one finished call from a ProviderResult, or the failure that ended it."""
    record(stage, getattr(provider_result, "model", None), ok=error is None, error=error,
           provider=getattr(provider_result, "provider", None))


def snapshot() -> dict:
    return deepcopy(_STATE)
