"""Opt-in process-local source binding for experiment services behind a broken VPN route.

No system routes or proxy settings are changed. TLS hostname verification is retained.
"""
from __future__ import annotations
import ipaddress
import os
import socket
import ssl  # Load SSL's socket base before installing the opt-in socket subclass.
import asyncio


def configure_network():
    source = os.environ.get('DRIFTGUARD_SOURCE_IPV4')
    if not source or getattr(socket.socket, '_driftguard_bound', False):
        return
    ipaddress.IPv4Address(source)
    original = socket.socket
    original_resolver = socket.getaddrinfo
    # Public A records verified through an explicit DNS query on this experiment.
    addresses = {'pytrio.com': '49.233.116.204', 'api.swanlab.cn': '43.169.13.135'}

    class BoundSocket(original):
        _driftguard_bound = True

        def _bind_source(self, address):
            if self.family == socket.AF_INET and isinstance(address, tuple):
                try:
                    bound_port = self.getsockname()[1]
                except OSError:
                    bound_port = 0
                if not ipaddress.ip_address(address[0]).is_loopback and bound_port == 0:
                    self.bind((source, 0))

        def connect(self, address):
            self._bind_source(address)
            return super().connect(address)

        def connect_ex(self, address):
            self._bind_source(address)
            return super().connect_ex(address)

    def resolve(host, port, family=0, type=0, proto=0, flags=0):
        key = host.decode() if isinstance(host, bytes) else host
        if key in addresses:
            return original_resolver(addresses[key], port, socket.AF_INET, type, proto, flags)
        return original_resolver(host, port, family, type, proto, flags)

    socket.socket = BoundSocket
    socket.getaddrinfo = resolve
    # Windows' Proactor loop calls ConnectEx directly, bypassing socket.connect.
    # Set its supported local_addr argument rather than modifying system routes.
    original_async_connection = asyncio.BaseEventLoop.create_connection

    async def create_connection(loop, protocol_factory, host=None, port=None, **kwargs):
        if host is not None and not kwargs.get('local_addr'):
            try:
                loopback = ipaddress.ip_address(host).is_loopback
            except ValueError:
                loopback = host == 'localhost'
            if not loopback:
                kwargs['local_addr'] = (source, 0)
        return await original_async_connection(loop, protocol_factory, host, port, **kwargs)

    asyncio.BaseEventLoop.create_connection = create_connection
