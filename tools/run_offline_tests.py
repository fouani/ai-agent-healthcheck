"""Run the fixture suite with external socket/DNS denial. Run from repository root."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "src")]
import sys, ipaddress, unittest
def audit(event,args):
    if event == "socket.connect":
        addr = args[1]
        if isinstance(addr, tuple) and not ipaddress.ip_address(addr[0]).is_loopback:
            raise AssertionError("TEST EXTERNAL NETWORK DENIED")
    if event == "socket.getaddrinfo":
        host = args[0]
        if host not in ("127.0.0.1","::1","localhost",None):
            raise AssertionError("TEST EXTERNAL DNS DENIED")
sys.addaudithook(audit)
suite = unittest.defaultTestLoader.discover("tests")
result = unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(not result.wasSuccessful())
