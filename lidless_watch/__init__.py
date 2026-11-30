"""lidlesseye-watch: a frame from lidlesseye's camera every minute; when the view
has changed enough, every object in it named by a detector on bricktop's GPU,
kept with the frame, and shown on a page and in Grafana."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("lidless-watch")
except PackageNotFoundError:  # run from a checkout without installing
    __version__ = "0.0.0"
