from exposure_bias import fit
from shared import fit_slot,threadpool_limits
import sys
kind,regime=sys.argv[1:3]
with threadpool_limits(limits=2):
    with fit_slot():fit(kind,regime,6,'margin6'+regime,65000,170)
