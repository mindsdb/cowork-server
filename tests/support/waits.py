"""How long a test waits for something that must happen."""

# Only ends a test that hangs, so it never decides whether a passing test
# passes: a wait returns as soon as its event comes. CI's macOS runner can
# freeze a whole test process for over ten seconds.
HANG_SECONDS = 60
