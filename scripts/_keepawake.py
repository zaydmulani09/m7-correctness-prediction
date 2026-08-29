"""Keep Windows awake for the duration of a long compute run WITHOUT
changing any system/power setting. Uses SetThreadExecutionState
(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) -- the same runtime request media
players and installers make. The assertion clears automatically when this
process exits. Run in the background alongside the benchmark; kill it
when done.
"""
import ctypes
import time

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_AWAYMODE_REQUIRED = 0x00000040

ctypes.windll.kernel32.SetThreadExecutionState(
    ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED)
print("keep-awake asserted (ES_SYSTEM_REQUIRED). Ctrl-C / kill to release.")
try:
    while True:
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED)
        time.sleep(30)
except KeyboardInterrupt:
    pass
finally:
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    print("keep-awake released.")
