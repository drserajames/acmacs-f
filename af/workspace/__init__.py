"""The standing workspace as ``af`` sees it: ``af.toml``, the long-lived work between meetings.

Why a second layer: chains and trees are built and extended every week, whether or not a meeting
is near, so they do not belong to a round (Sarah, Q626: "The chains & trees building should be
separate from the round folder"). The workspace is acmacs-f-data's top level (Sarah: "use
acmacs-f-data as the standing home"): ``af.toml`` there REFERENCES the configs, the site file and
the store where they already live, and copies none of them (design rule 6).

A round reads the store through its pins; the workspace is what writes the store (through the
existing, reviewed af.ops steps), and every verb that writes prints its plan first and runs only
with ``--go <sha12>`` of that plan.
"""

from af.workspace.config import WORKSPACE_FILE, Workspace, WorkspaceError, load_workspace

__all__ = ["WORKSPACE_FILE", "Workspace", "WorkspaceError", "load_workspace"]
