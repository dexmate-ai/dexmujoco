"""Motion completion checks for the DexControl arm demo."""


def wait_for_target(handle, timeout):
    """Return on success and surface an unsuccessful terminal motion state."""
    state = handle.wait(timeout=timeout)
    if state != "finished":
        raise RuntimeError(f"Motion ended with state {state!r}")
    return state
