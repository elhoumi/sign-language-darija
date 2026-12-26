"""Match the recorder's cap of 90 observations or 3 seconds, then zero pad."""


def collect(buf, vector, stamp, zero):
    timed = stamp is not None
    if timed and (type(stamp) not in (float, int) or not 0 <= stamp < 1e14):
        raise ValueError('Invalid capture time')
    if buf and isinstance(buf[-1], tuple) != timed:
        buf.clear()
    if not timed:
        buf.append(vector)
        return len(buf), list(buf) if len(buf) == 90 else None
    if buf and (stamp <= buf[-1][0] or stamp - buf[-1][0] > 750):
        buf.clear()
    buf.append((stamp, vector))
    elapsed = stamp - buf[0][0]
    count = len(buf)
    if count < 90 and elapsed < 3000:
        return count, None
    batch = [v for _,v in buf]
    buf.clear()
    return 90, batch + [zero] * (90-count)
