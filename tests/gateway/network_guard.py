"""A guard that fails a test which touches the network.

Only loopback addresses and the addresses of the test's own database and cache containers may
be connected to, and only on those containers' ports. The containers' host names are resolved
once, when the guard is made, and only the addresses found are allowed. Names other than
`localhost` and the containers' hosts are never looked up (by any of the socket module's
lookup functions), no reverse lookup is made, and no datagram or message to an address is ever
sent. Every violation is recorded as well as raised, so code that catches the error still fails
the test.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable, Iterable
from typing import Any

import pytest


def resolve_host(host: str) -> set[str]:
    """The addresses a host name stands for, looked up now (before the guard is installed)."""
    return {info[4][0] for info in socket.getaddrinfo(host, None)}


class NetworkGuard:
    def __init__(
        self,
        hosts: Iterable[str],
        ports: Iterable[int],
        resolve: Callable[[str], Iterable[str]] = resolve_host,
    ) -> None:
        self.hosts = {"localhost", *hosts}
        self.addresses: set[str] = set()
        for host in self.hosts:
            if self._ip(host) is not None:
                self.addresses.add(str(self._ip(host)))
            elif host and host != "localhost":  # loopback is allowed anyway
                self.addresses.update(str(ipaddress.ip_address(a)) for a in resolve(host))
        self.ports = set(ports)
        self.violations: list[str] = []

    def _ip(self, host: Any) -> ipaddress._BaseAddress | None:
        try:
            return ipaddress.ip_address(host)
        except (ValueError, TypeError):
            return None

    def host_allowed(self, host: Any) -> bool:
        ip = self._ip(host)
        if ip is not None:
            return ip.is_loopback or str(ip) in self.addresses
        return host in self.hosts

    def fail(self, what: str) -> OSError:
        self.violations.append(what)
        return OSError(f"the network is not available in gateway tests ({what})")

    def check_lookup(self, host: Any) -> None:
        name = host.decode() if isinstance(host, bytes) else host
        if self._ip(name) is None and name not in self.hosts:
            raise self.fail(f"lookup of {name!r}")

    def check_connect(self, address: Any) -> None:
        if not (isinstance(address, tuple) and len(address) >= 2):
            raise self.fail(f"connection to {address!r}")
        host, port = address[0], address[1]
        if not self.host_allowed(host) or port not in self.ports:
            raise self.fail(f"connection to {address!r}")

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real_getaddrinfo = socket.getaddrinfo
        real_connect = socket.socket.connect
        real_connect_ex = socket.socket.connect_ex

        def getaddrinfo(host, *args, **kwargs):
            self.check_lookup(host)
            return real_getaddrinfo(host, *args, **kwargs)

        def connect(sock, address):
            self.check_connect(address)
            return real_connect(sock, address)

        def connect_ex(sock, address):
            self.check_connect(address)
            return real_connect_ex(sock, address)

        def gethostbyname(host, *args, **kwargs):
            self.check_lookup(host)
            return real_gethostbyname(host, *args, **kwargs)

        def gethostbyname_ex(host, *args, **kwargs):
            self.check_lookup(host)
            return real_gethostbyname_ex(host, *args, **kwargs)

        def reverse_lookup(*args, **kwargs):
            raise self.fail("a reverse lookup")

        def sendto(sock, *args):
            raise self.fail("a datagram was sent")

        def sendmsg(sock, buffers, *args, **kwargs):
            if sock.type == socket.SOCK_DGRAM:
                raise self.fail("a datagram was sent")
            if len(args) >= 3 or "address" in kwargs:
                raise self.fail("a message to an address was sent")
            return real_sendmsg(sock, buffers, *args, **kwargs)

        real_gethostbyname = socket.gethostbyname
        real_gethostbyname_ex = socket.gethostbyname_ex
        real_sendmsg = socket.socket.sendmsg
        monkeypatch.setattr(socket, "gethostbyname", gethostbyname)
        monkeypatch.setattr(socket, "gethostbyname_ex", gethostbyname_ex)
        monkeypatch.setattr(socket, "gethostbyaddr", reverse_lookup)
        monkeypatch.setattr(socket, "getnameinfo", reverse_lookup)
        monkeypatch.setattr(socket.socket, "sendmsg", sendmsg)
        monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
        monkeypatch.setattr(socket.socket, "connect", connect)
        monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
        monkeypatch.setattr(socket.socket, "sendto", sendto)
