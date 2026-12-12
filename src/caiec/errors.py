"""Common runtime errors for CAIEC."""


class UnsupportedOperationError(NotImplementedError):
    """Raised when a model path is not available in the current adapter."""
