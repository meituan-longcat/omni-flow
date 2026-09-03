"""Lance stage-role package.

The launcher resolves each role from its concrete module.  Avoid eager imports
here so concurrently launched roles cannot deadlock on Python module locks.
"""
