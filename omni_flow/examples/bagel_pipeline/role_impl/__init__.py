"""BAGEL stage-role package.

Role classes are referenced by their full module paths in ``resource.yaml``.
Keep package initialization side-effect free because the launcher imports the
first role batch concurrently.
"""
