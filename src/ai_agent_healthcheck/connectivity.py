"""Fail-closed endpoint authorization."""
from dataclasses import dataclass
import ipaddress
from urllib.parse import urlsplit
from .security import is_safe_endpoint

def is_local_address(endpoint):
    if not is_safe_endpoint(endpoint):
        return False
    host = urlsplit(endpoint).hostname
    if host == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return addr.is_loopback or any(addr in ipaddress.ip_network(net)
        for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7"))

def origin(endpoint):
    u = urlsplit(endpoint)
    return (u.scheme, u.hostname, u.port or (443 if u.scheme == "https" else 80))

@dataclass
class ConnectivityGate:
    mode: str = "OFFLINE"
    allowed_endpoints: frozenset[str] = frozenset()

    def may_contact(self, endpoint: str) -> bool:
        if not endpoint or not is_safe_endpoint(endpoint):
            return False
        if self.mode == "ONLINE":
            return True
        if self.mode != "LOCAL" or not is_local_address(endpoint):
            return False
        return any(is_safe_endpoint(base) and origin(base) == origin(endpoint)
                   for base in self.allowed_endpoints)

    def refusal_reason(self, endpoint):
        if self.mode == "OFFLINE":
            return "OFFLINE mode: no network access permitted."
        if self.mode == "LOCAL":
            return "LOCAL mode: endpoint not explicitly configured or not a private/local address."
        return "Contact not authorized."
