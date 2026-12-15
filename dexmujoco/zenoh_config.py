"""Generate a loopback Zenoh config for the sim.

Both the server (this package) and the client (``dexcontrol``) must open Zenoh
sessions that can discover each other. The server uses plain *peer* mode with
multicast scouting, which is what dexcomm falls back to when no robot connection
is configured, so an unmodified client on the same machine finds it with its
default configuration.
"""

from __future__ import annotations

from os import link
from pathlib import Path
from tempfile import NamedTemporaryFile

# The first release generated this exact file on every launch.
_LEGACY_CONFIG = """\
{
  // Loopback sim config shared by the MuJoCo server and the dexcontrol client.
  mode: "peer",
  scouting: {
    multicast: { enabled: true },
    gossip: { enabled: true },
  },
}
"""

_PEER_CONFIG = """\
{
  // Local simulation peers discover and connect through loopback.
  mode: "peer",
  listen: { endpoints: ["tcp/127.0.0.1:0"] },
  scouting: {
    multicast: { enabled: true, interface: "127.0.0.1" },
    gossip: { enabled: false },
  },
}
"""


def write_peer_config(path: str | Path) -> Path:
    """Write the loopback peer config and return its absolute path.

    Args:
        path: Destination file path (``.json5``).

    Returns:
        The absolute path to the written config file.
    """
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and p.read_bytes() != _LEGACY_CONFIG.encode():
        return p
    # Publish the complete file in one operation, including when two local
    # simulators create their shared configuration at the same time.
    with NamedTemporaryFile(dir=p.parent, delete=False, mode="w") as file:
        temporary = Path(file.name)
        file.write(_PEER_CONFIG)
    try:
        try:
            link(temporary, p)
        except FileExistsError:
            if p.read_bytes() == _LEGACY_CONFIG.encode():
                temporary.replace(p)
    finally:
        temporary.unlink(missing_ok=True)
    return p
