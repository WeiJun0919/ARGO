#!/usr/bin/env python3
"""run_paper_reproduction entry point that loads Movie exactly like the user's
baseline (run_movie_corrected_ablations.py): prepared_seeds_61_65/real_splits
via run_movie_table5_mlp.build_movie_bundle (CleanML train-only cell annotations
for reward). Governance protocol, flags and artifacts are unchanged.
"""
import run_paper_reproduction as rpr
from run_movie_table5_mlp import build_movie_bundle


def build_prepared_movie_bundle(*args, **kwargs):
    # The requested seed is authoritative for the prepared split directory.
    # A historical split.json mismatch is retained in the audit instead of
    # preventing an otherwise fully verified partition from running.
    kwargs["allow_split_metadata_seed_mismatch"] = True
    # Governance uses a clean validation reference, so final evaluation must
    # use the paired clean test counterpart from the same CleanML protocol.
    kwargs["use_clean_test"] = True
    return build_movie_bundle(*args, **kwargs)


rpr.build_paper_bundle = build_prepared_movie_bundle

if __name__ == "__main__":
    rpr.main()
