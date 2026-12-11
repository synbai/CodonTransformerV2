"""Check that an upgrade cannot start a second server on the same port."""
import errno
import os
import socket
import unittest
from unittest.mock import patch

import app


class PortStartupTests(unittest.TestCase):
    def test_launch_stops_when_older_server_owns_port(self):
        with socket.socket() as older:
            older.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            older.bind(("127.0.0.1", 0))
            older.listen()
            port = older.getsockname()[1]
            with patch.object(app, "Service"), patch("sys.argv", ["app.py", "--port", str(port)]), \
                    patch.object(app.LocalServer, "serve_forever") as serve:
                with self.assertRaisesRegex(SystemExit, "Ctrl\\+C in its launch terminal"):
                    app.main()
                serve.assert_not_called()

    @unittest.skipUnless(os.name == "nt", "Windows exclusive listening socket")
    def test_windows_listener_rejects_even_reuse_address(self):
        with app.LocalServer(("127.0.0.1", 0), None) as active, socket.socket() as duplicate:
            self.assertTrue(active.socket.getsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE))
            duplicate.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            with self.assertRaises(OSError) as caught:
                duplicate.bind(active.server_address)
            self.assertIn(caught.exception.winerror, (10013, 10048))

    def test_unrelated_socket_error_preserves_reason(self):
        with patch.object(app, "Service"), patch("sys.argv", ["app.py"]), \
                patch.object(app, "LocalServer", side_effect=OSError(errno.EINVAL, "invalid address")):
            with self.assertRaises(SystemExit) as caught:
                app.main()
        self.assertIn("invalid address", str(caught.exception))
        self.assertNotIn("already in use", str(caught.exception))
