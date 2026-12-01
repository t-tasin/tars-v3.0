"""The guard that keeps gateway tests off the network must itself catch what it should."""

import contextlib
import socket

import pytest

from tests.gateway.network_guard import NetworkGuard


@pytest.fixture
def guard(monkeypatch: pytest.MonkeyPatch) -> NetworkGuard:
    """A guard of this test's own, layered over the directory-wide one."""
    inner = NetworkGuard({"192.0.2.55"}, {5432})
    inner.install(monkeypatch)
    return inner


@pytest.mark.parametrize(
    "address",
    [
        ("203.0.113.9", 80),  # a public address
        ("127.0.0.1", 9),  # loopback, but not a container port
        ("192.0.2.77", 5432),  # a container port on an address that is not the container's
        ("example.invalid", 5432),
        "/tmp/some.sock",
        ("::1", 80),
    ],
)
def test_a_connection_outside_the_containers_is_refused_and_recorded(guard, address):
    sock = socket.socket()
    try:
        with pytest.raises(OSError, match="not available"):
            sock.connect(address)
        with pytest.raises(OSError, match="not available"):
            sock.connect_ex(address)
    finally:
        sock.close()
    assert len(guard.violations) == 2
    guard.violations.clear()


def test_loopback_and_container_addresses_on_container_ports_pass_the_check(guard):
    guard.check_connect(("127.0.0.1", 5432))
    guard.check_connect(("::1", 5432))
    guard.check_connect(("192.0.2.55", 5432))
    assert guard.violations == []


@pytest.mark.parametrize("name", ["example.com", "evil.local", "box.tail1234.ts.net", b"a.b"])
def test_a_name_is_never_looked_up(guard, name):
    with pytest.raises(OSError, match="not available"):
        socket.getaddrinfo(name, 80)
    assert len(guard.violations) == 1
    guard.violations.clear()


def test_localhost_and_ip_literals_need_no_lookup_permission(guard):
    guard.check_lookup("localhost")
    guard.check_lookup("203.0.113.9")  # a literal is not a lookup; connecting to it is refused
    assert guard.violations == []


def test_a_datagram_is_refused_and_recorded(guard):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        with pytest.raises(OSError, match="not available"):
            sock.sendto(b"x", ("127.0.0.1", 53))
    finally:
        sock.close()
    assert guard.violations == ["a datagram was sent"]
    guard.violations.clear()


def test_a_caught_error_still_leaves_a_violation_for_the_test_to_fail_on(guard):
    sock = socket.socket()
    with contextlib.suppress(OSError):  # swallowed, as careless code might
        sock.connect(("203.0.113.9", 80))
    sock.close()
    assert guard.violations == ["connection to ('203.0.113.9', 80)"]
    guard.violations.clear()


@pytest.mark.parametrize(
    "lookup",
    [
        lambda: socket.gethostbyname("example.com"),
        lambda: socket.gethostbyname_ex("example.com"),
        lambda: socket.gethostbyaddr("203.0.113.9"),
        lambda: socket.gethostbyaddr("127.0.0.1"),
        lambda: socket.getnameinfo(("203.0.113.9", 80), 0),
    ],
    ids=[
        "gethostbyname",
        "gethostbyname_ex",
        "gethostbyaddr",
        "gethostbyaddr-loopback",
        "getnameinfo",
    ],
)
def test_every_kind_of_name_lookup_is_refused_and_recorded(guard, lookup):
    with pytest.raises(OSError, match="not available"):
        lookup()
    assert len(guard.violations) == 1
    guard.violations.clear()


def test_a_forward_lookup_of_localhost_is_still_allowed(guard):
    assert socket.gethostbyname("localhost")
    assert guard.violations == []


def test_a_datagram_sent_with_sendmsg_is_refused_and_recorded(guard):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        with pytest.raises(OSError, match="not available"):
            sock.sendmsg([b"x"], [], 0, ("127.0.0.1", 53))
    finally:
        sock.close()
    assert guard.violations == ["a datagram was sent"]
    guard.violations.clear()


def test_a_message_to_an_address_on_a_stream_socket_is_refused(guard):
    sock = socket.socket()
    try:
        with pytest.raises(OSError, match="not available"):
            sock.sendmsg([b"x"], [], 0, ("203.0.113.9", 80))
    finally:
        sock.close()
    assert len(guard.violations) == 1
    guard.violations.clear()


def test_container_hosts_are_resolved_once_and_only_their_addresses_allowed(monkeypatch):
    resolved = []

    def resolve(host):
        resolved.append(host)
        return {"192.0.2.60"}

    inner = NetworkGuard({"db.test"}, {5432}, resolve=resolve)
    inner.install(monkeypatch)
    inner.check_connect(("192.0.2.60", 5432))
    inner.check_connect(("db.test", 5432))
    with pytest.raises(OSError, match="not available"):
        inner.check_connect(("192.0.2.61", 5432))
    assert resolved == ["db.test"]
    assert len(inner.violations) == 1
