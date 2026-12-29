# Changes after the lock

Written 28 December 2026, before any recall of step 2 was looked at. Only the numbers of labelled and scored flows were known.

1. **5G-NIDD, seed 22, has no attack among its 40,000 labelled flows**, and `reach.py` crashed on it. Cause: three blocks (one sender,
   ten minutes) hold about 48,000 to 50,000 flows each, so one block can fill the whole label budget. `reach.py` is locked and was not
   edited. `code/reach_one_class.py` runs it and gives such a run recall 0, because a detector without attack labels detects nothing.
2. **The decision uses the locked rule**: mean of all six seeds, with that 0 included. The mean of the runs that had both classes is
   shown next to it as information only. If the two would decide differently, the report says so and the study still stops.
3. The queued job's test command found no test files, so it locked without running the tests. The same 11 tests were run right after
   the lock, on the same files, and passed.
