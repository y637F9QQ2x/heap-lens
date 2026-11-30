"""Binary Ninja entry point for Heap Lens.

Binary Ninja imports this folder as a package under a name it chooses, so every
import below is relative.
"""

try:
    from .heap_lens.plugin import register as _r

    _r()
except ImportError as _exc:
    # Without Binary Ninja (tests, linters, a plain "import" of this file) there is nothing to
    # register.  Any other import failure is a broken install: say so in Binary Ninja's log
    # instead of letting the plugin disappear silently.
    if __package__ and (_exc.name or "").partition(".")[0] != "binaryninja":
        try:
            import binaryninja as _bn

            _bn.log_error(f"Heap Lens could not be loaded: {_exc!r}")
        except ImportError:
            pass
        raise
