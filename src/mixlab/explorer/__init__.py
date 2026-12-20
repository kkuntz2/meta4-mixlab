"""Source explorer: a local web page to browse processed tracks and play their stems.

Run ``uv run mixlab explore``. It reads the track folders under the processing root
directly (``track.json``, ``analysis.json``, ``loops.csv``, ``stems/<model>/*``), so it
works without the database, and serves only on 127.0.0.1.
"""

from .server import serve, track_detail, track_summaries

__all__ = ["serve", "track_detail", "track_summaries"]
