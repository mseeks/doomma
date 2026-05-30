"""Programmatic health checks for a running stack.

These observe the live system without resetting or stepping it, and exit
non-zero when something looks wrong — usable from CI or ``docker compose exec``.
"""
