"""Engine exception hierarchy. Every error the API returns maps to one of these."""

from __future__ import annotations


class EngineError(Exception):
    """Base class. ``code`` is a stable machine-readable identifier."""

    code = "engine_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ModelNotInstalledError(EngineError):
    code = "model_not_installed"


class UnsupportedOperationError(EngineError):
    """The requested operation is not supported by the chosen architecture."""

    code = "unsupported_operation"


class InsufficientResourcesError(EngineError):
    code = "insufficient_resources"


class GenerationCancelledError(EngineError):
    code = "cancelled"

    def __init__(self, message: str = "Generation was cancelled") -> None:
        super().__init__(message)


class AdapterIncompatibleError(EngineError):
    code = "adapter_incompatible"


class InvalidRequestError(EngineError):
    code = "invalid_request"


class DownloadError(EngineError):
    code = "download_failed"
