"""Operations: launching af's long builds on a compute site, and checking them.

Before this, each weekly tree wave carried its own launch scripts (a copy per wave, made by
text replacement), and which script made which version was known only from job logs. Here
the job (:mod:`af.ops.job`) is committed code that reads one spec file, checks every
precondition from the parsed configs (not by grepping them), runs the stages and the gates
(:mod:`af.tree.gates`) in one process, and each published version names its spec through
the PROVENANCE launch record (:mod:`af.util.launch`).

Site specifics (hosts, node names, paths on a cluster) are never in this package: they live
in a site file outside the public repository.
"""
