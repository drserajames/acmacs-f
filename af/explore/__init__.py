"""Explore mode for maps: try a change to a chain config on one dataset, locally, in minutes.

Nothing here publishes, writes to a store, or runs on an HPC; the output is a comparison in a
scratch area, never a report figure. A variant chosen in explore mode is promoted by copying its
keys into the round's chain config and building it the normal way (`af.explore.overlay`).
"""
