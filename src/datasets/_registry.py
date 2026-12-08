"""Name-to-object table shared by the sources, transformations and orders."""

from collections.abc import Callable


class Registry[Item]:
    """Objects looked up by the name experiments use to refer to them.

    Parameters
    ----------
    kind : str
        What the registry holds, used in error messages.
    """

    def __init__(self, kind: str) -> None:
        self.__kind = kind
        self.__items: dict[str, Item] = {}

    def add(self, name: str, item: Item) -> None:
        """Register ``item`` under ``name``; a name can be used only once."""
        if name in self.__items:
            raise ValueError(f"{self.__kind} {name!r} is registered twice.")
        self.__items[name] = item

    def register(self, name: str) -> Callable[[Item], Item]:
        """Return a decorator that registers the decorated object under ``name``."""
        def decorator(item: Item) -> Item:
            self.add(name, item)
            return item
        return decorator

    def get(self, name: str) -> Item:
        """Return the object registered under ``name``.

        Raises
        ------
        KeyError
            When nothing is registered under ``name``; the message lists the
            registered names.
        """
        if name not in self.__items:
            raise KeyError(f"unknown {self.__kind} {name!r}; "
                           f"registered: {', '.join(self.names())}.")
        return self.__items[name]

    def names(self) -> tuple[str, ...]:
        """Return the registered names, sorted."""
        return tuple(sorted(self.__items))
