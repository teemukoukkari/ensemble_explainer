import signal, time

def handler(signum, frame):
    raise Exception("Timeout")

signal.signal(signal.SIGALRM, handler)
signal.alarm(1)

try:
    time.sleep(5)
    print("ASD")   # never reached
except Exception:
    print("Timed out")
