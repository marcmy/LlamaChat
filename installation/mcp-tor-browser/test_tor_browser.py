"""Unit tests for pure helpers in tor_helpers.py (no network or Firefox required)."""

import os
import socket
import tempfile
import threading
import unittest

import tor_helpers as th


class TorHelpersTests(unittest.TestCase):
    def test_normalize_url_allows_and_prepends(self) -> None:
        self.assertEqual(th.normalize_url("https://example.com/a"), "https://example.com/a")
        self.assertEqual(th.normalize_url("http://example.com"), "http://example.com")
        self.assertEqual(th.normalize_url("example.com/path"), "https://example.com/path")
        self.assertEqual(
            th.normalize_url("duckduckgogg42xjoc72x3sjasowoarfbgcmvfimaftt6twagswzczad.onion/lite"),
            "http://duckduckgogg42xjoc72x3sjasowoarfbgcmvfimaftt6twagswzczad.onion/lite",
        )

    def test_normalize_url_blocks_dangerous_schemes(self) -> None:
        for bad in (
            "",
            "   ",
            "file:///C:/Windows/win.ini",
            "javascript:alert(1)",
            "data:text/html,<h1>hi</h1>",
            "about:config",
            "chrome://settings",
            "moz-extension://abc",
            "view-source:https://example.com",
            "ftp://example.com/file",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                th.normalize_url(bad)

    def test_firefox_prefs_prevent_dns_and_webrtc_leaks(self) -> None:
        self.assertIs(th.TOR_FIREFOX_PREFS["network.proxy.socks_remote_dns"], True)
        self.assertIs(th.TOR_FIREFOX_PREFS["network.dns.blockDotOnion"], False)
        self.assertIs(th.TOR_FIREFOX_PREFS["media.peerconnection.enabled"], False)

    def test_html_to_clean_markdown_strips_scripts_and_paginates(self) -> None:
        html = (
            "<html><head><style>body{color:red}</style><script>alert(1)</script></head>"
            "<body><h1>Title</h1><p>Hello <a href='https://example.org'>world</a>.</p>"
            + ("<p>" + ("alpha beta gamma " * 40) + "</p>")
            + "</body></html>"
        )
        first = th.html_to_clean_markdown(html, offset=0, max_chars=500)
        self.assertNotIn("alert(1)", first["markdown"])
        self.assertNotIn("color:red", first["markdown"])
        self.assertIn("https://example.org", first["markdown"])
        self.assertTrue(first["truncated"])
        self.assertEqual(first["next_offset"], 500)

        second = th.html_to_clean_markdown(html, offset=first["next_offset"], max_chars=10000)
        self.assertFalse(second["truncated"])
        self.assertEqual(first["markdown"] + second["markdown"], th.html_to_clean_markdown(html, 0, 10000)["markdown"])

    def test_send_tor_newnym_against_mock_control_port(self) -> None:
        received: list[str] = []
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.bind(("127.0.0.1", 0))
        port = server_sock.getsockname()[1]
        server_sock.listen(1)

        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"\xde\xad\xbe\xef")
            cookie_path = tf.name

        def _serve() -> None:
            conn, _ = server_sock.accept()
            with conn:
                buf = b""
                for _ in range(3):
                    while b"\n" not in buf:
                        chunk = conn.recv(1024)
                        if not chunk:
                            return
                        buf += chunk
                    line, buf = buf.split(b"\n", 1)
                    text = line.decode("ascii").strip()
                    received.append(text)
                    conn.sendall(b"250 OK\r\n")
            server_sock.close()

        t = threading.Thread(target=_serve, daemon=True)
        t.start()
        try:
            ok, msg = th.send_tor_newnym(host="127.0.0.1", port=port, cookie_path=cookie_path)
            t.join(timeout=3.0)
            self.assertTrue(ok, msg)
            self.assertEqual(received[0], "AUTHENTICATE deadbeef")
            self.assertEqual(received[1], "SIGNAL NEWNYM")
        finally:
            try:
                server_sock.close()
            except OSError:
                pass
            if os.path.exists(cookie_path):
                os.unlink(cookie_path)


if __name__ == "__main__":
    unittest.main()
