from collections import deque
import unittest
from capture_window import collect


class Timing(unittest.TestCase):
    def test_slow_and_fast(self):
        for dt,n in [(100,31),(33,90)]:
            buf=deque(maxlen=90)
            for i in range(n):
                size,x=collect(buf,i+1,i*dt,0)
                if i<n-1:
                    self.assertIsNone(x)
            self.assertEqual(x,list(range(1,n+1))+[0]*(90-n))
            self.assertFalse(buf)

    def test_stale_frames(self):
        buf=deque(maxlen=90)
        collect(buf,1,5,0)
        self.assertEqual(collect(buf,2,2000,0),(1,None))
        self.assertEqual(collect(buf,2,None,0),(1,None))
        with self.assertRaises(ValueError):
            collect(buf,2,float('nan'),0)
