"""Errors. Every one of them stops the run: nothing in onism turns a failure into a plausible-looking value."""


class OnismError(Exception):
    """Base class for every error onism raises on purpose."""


class ConfigError(OnismError):
    """A required setting is missing, has the wrong type, or is out of range."""


class IntegrityError(OnismError):
    """A pinned input file or count does not match what the protocol froze."""


class LogFormatError(OnismError):
    """A log line cannot be read as a call."""


class ReplayError(OnismError):
    """A model call failed or returned something unreadable."""


class CollectError(OnismError):
    """A source of sessions could not be read, or gave nothing."""


class SuggestError(OnismError):
    """The hub could not be read, or gave something that is not a list of models."""


class ProxyError(OnismError):
    """A public dataset could not be fetched, is not allowed by the settings, or does not hold what the settings say."""


class ScreenError(OnismError):
    """A table of public scores cannot be put in order as given: the reference or a value is missing, or a value is outside its scale."""
