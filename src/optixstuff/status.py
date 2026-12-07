"""Bits of the signed int32 status word associated with one trial."""

INFEASIBLE_RATE = 1 << 0
HEAD_ACCURACY = 1 << 1
OUT_OF_CALIBRATION_DOMAIN = 1 << 2
OUT_OF_LINEAR_RANGE = 1 << 3
