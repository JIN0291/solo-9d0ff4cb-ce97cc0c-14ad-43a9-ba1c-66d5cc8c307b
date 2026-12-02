"""End-to-end acceptance tests for the DHCP relay lab.

Runs the real engine over loopback UDP (no mocks) plus HTTP API checks if a
server is provided.  Stdlib only; run with:

    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dhcplab import dhcp  # noqa: E402
from dhcplab.engine import Engine  # noqa: E402
from dhcplab.server import load_config  # noqa: E402

CONFIG = ROOT / "config" / "lab.json"


class CodecTests(unittest.TestCase):
    def test_discover_offer_round_trip(self):
        mac = bytes.fromhex("020000000001")
        discover = dhcp.encode_discover(
            xid=0xCAFE, chaddr=mac, client_id=b"cid", requested_ip="10.0.1.10", giaddr="10.0.1.1"
        )
        msg = dhcp.decode_packet(discover)
        self.assertEqual(msg.op, dhcp.BOOTREQUEST)
        self.assertEqual(msg.message_type, dhcp.DHCPDISCOVER)
        self.assertEqual(msg.giaddr, "10.0.1.1")
        self.assertEqual(msg.xid, 0xCAFE)
        self.assertEqual(msg.option_ip(dhcp.OPT_REQUESTED_IP), "10.0.1.10")

        grant = dhcp.LeaseGrant(
            yiaddr="10.0.1.10",
            subnet_mask="255.255.255.0",
            routers=["10.0.1.254"],
            dns=["10.0.1.2"],
            lease_time=600,
            renewal_time=300,
            server_id="10.0.10.10",
        )
        offer = dhcp.encode_offer(xid=0xCAFE, chaddr=mac, client_id=b"cid", grant=grant, giaddr="10.0.1.1")
        reply = dhcp.decode_packet(offer)
        self.assertEqual(reply.op, dhcp.BOOTREPLY)
        self.assertEqual(reply.message_type, dhcp.DHCPOFFER)
        self.assertEqual(reply.yiaddr, "10.0.1.10")
        self.assertEqual(reply.giaddr, "10.0.1.1")
        self.assertEqual(reply.option_ip(dhcp.OPT_SERVER_IDENTIFIER), "10.0.10.10")
        self.assertEqual(reply.client_identifier, b"cid")

    def test_attempt_token_option_round_trip(self):
        from dhcplab.dhcp import OPT_ATTEMPT_TOKEN

        token = (4242).to_bytes(8, "big")
        discover = dhcp.encode_discover(
            xid=0x1234, chaddr=bytes.fromhex("020000000001"),
            client_id=b"cid", attempt_token=token,
        )
        msg = dhcp.decode_packet(discover)
        self.assertEqual(msg.attempt_token, token)
        self.assertEqual(msg.options[OPT_ATTEMPT_TOKEN], token)

        offer = dhcp.encode_offer(
            xid=0x1234,
            chaddr=bytes.fromhex("020000000001"),
            client_id=b"cid",
            grant=dhcp.LeaseGrant(
                yiaddr="10.0.1.10",
                subnet_mask="255.255.255.0",
                routers=[],
                dns=[],
                lease_time=600,
                renewal_time=300,
                server_id="10.0.10.10",
            ),
            attempt_token=token,
        )
        reply = dhcp.decode_packet(offer)
        self.assertEqual(reply.attempt_token, token)
        self.assertEqual(reply.xid, 0x1234)

    def test_rejects_bad_packets(self):
        with self.assertRaises(dhcp.DHCPCodecError):
            dhcp.decode_packet(b"\x01" * 20)
        # Valid BOOTP header but a corrupt magic cookie (not DHCP, not legacy BOOTP).
        header = b"\x01\x01\x06\x00" + b"\x00" * 232
        with self.assertRaises(dhcp.DHCPCodecError):
            dhcp.decode_packet(header + b"\xde\xad\xbe\xef")


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(load_config(str(CONFIG)))
        self.engine.start()

    def tearDown(self):
        self.engine.stop()

    def wait_settled(self, timeout=3.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not self.engine.pending:
                return
            time.sleep(0.05)
        self.fail("transactions did not settle in time")

    def test_same_xid_both_networks_replies_return_to_origin(self):
        result = self.engine.submit_request(
            {"xid": "0xCAFE", "client_id": "shared-cid", "networks": "both"}
        )
        self.assertEqual(result["xid"], 0xCAFE)
        self.assertEqual(len(result["txns"]), 2)
        self.wait_settled()
        snap = self.engine.snapshot()
        by_net = {t["network"]: t for t in snap["transactions"]}
        self.assertEqual(by_net["LAN1"]["state"], "offered")
        self.assertEqual(by_net["LAN2"]["state"], "offered")
        # Same transaction identity on both networks.
        self.assertEqual(by_net["LAN1"]["xid"], by_net["LAN2"]["xid"])
        self.assertEqual(by_net["LAN1"]["client_id"], by_net["LAN2"]["client_id"])
        # Each answer came from that network's upstream and fits its subnet.
        self.assertEqual(by_net["LAN1"]["offer"]["yiaddr"], "10.0.1.10")
        self.assertEqual(by_net["LAN1"]["offer"]["server_id"], "10.0.10.10")
        self.assertEqual(by_net["LAN2"]["offer"]["yiaddr"], "10.0.2.30")
        self.assertEqual(by_net["LAN2"]["offer"]["server_id"], "10.0.20.20")
        self.assertTrue(by_net["LAN1"]["offer"]["subnet_ok"])
        self.assertTrue(by_net["LAN2"]["offer"]["subnet_ok"])

    def test_switch_applies_only_to_new_requests(self):
        # Make A slow so the first request is reliably in flight during the switch.
        self.engine.set_delay({"upstream": "A", "delay_ms": 1200})
        self.engine.submit_request(
            {"xid": "111", "client_id": "old", "networks": ["LAN1"], "timeout_ms": 5000}
        )
        time.sleep(0.15)
        switched = self.engine.switch_route({"network": "LAN1", "upstream": "B"})
        self.assertTrue(switched["changed"])
        self.engine.submit_request({"xid": "222", "client_id": "new", "networks": ["LAN1"]})
        time.sleep(1.6)
        snap = self.engine.snapshot()
        txns = {t["client_id"]: t for t in snap["transactions"]}
        # Already forwarded request is still served by the old upstream.
        self.assertEqual(txns["old"]["sent_to"]["upstream_id"], "A")
        self.assertEqual(txns["old"]["offer"]["server_id"], "10.0.10.10")
        self.assertTrue(txns["old"]["sent_to"]["pinned"])
        # New request went to the new upstream immediately.
        self.assertEqual(txns["new"]["sent_to"]["upstream_id"], "B")
        self.assertEqual(txns["new"]["offer"]["server_id"], "10.0.20.20")
        self.assertEqual(txns["new"]["route_now"]["upstream_id"], "B")

    def test_late_offer_after_timeout_is_dropped(self):
        self.engine.set_delay({"upstream": "A", "delay_ms": 3000})
        self.engine.submit_request(
            {"xid": "333", "client_id": "late", "networks": ["LAN1"], "timeout_ms": 500}
        )
        time.sleep(0.7)
        snap = self.engine.snapshot()
        txn = snap["transactions"][0]
        self.assertEqual(txn["state"], "timeout")
        # Let the delayed OFFER arrive.
        time.sleep(2.7)
        snap = self.engine.snapshot()
        txn = snap["transactions"][0]
        self.assertEqual(txn["state"], "timeout")
        self.assertIsNone(txn["offer"])
        self.assertEqual(txn["late_discards"], 1)
        net = next(n for n in snap["networks"] if n["id"] == "LAN1")
        self.assertEqual(net["stats"]["timed_out"], 1)
        self.assertEqual(net["stats"]["late_dropped"], 1)
        self.assertEqual(net["stats"]["offered"], 0)
        late_events = [e for e in snap["events"] if e["kind"] == "late_drop"]
        self.assertTrue(late_events, "no late_drop event recorded")

    def test_late_offer_after_completion_is_dropped(self):
        # Duplicate OFFER: first completes the transaction, second is late.
        result = self.engine.submit_request(
            {"xid": "444", "client_id": "dup", "networks": ["LAN1"]}
        )
        self.wait_settled()
        txn_id = result["txns"][0]
        txn = self.engine.txns[txn_id]
        # Replay the very same OFFER packet the relay already forwarded,
        # keeping the per-attempt token so it is attributed to this txn.
        net = self.engine.networks["LAN1"]
        offer = dhcp.encode_offer(
            xid=txn["xid"],
            chaddr=txn["chaddr"],
            client_id=txn["cid_bytes"],
            grant=dhcp.LeaseGrant(
                yiaddr="10.0.1.99",
                subnet_mask="255.255.255.0",
                routers=["10.0.1.254"],
                dns=[],
                lease_time=600,
                renewal_time=300,
                server_id="10.0.10.10",
            ),
            giaddr="10.0.1.1",
            attempt_token=txn["attempt_token"],
        )
        # Feed it to the relay as if the server sent it again.
        from dhcplab import dhcp as d

        net.relay_transport._sock.sendto(offer, ("127.0.0.1", net.relay_port))  # type: ignore[attr-defined]
        time.sleep(0.4)
        snap = self.engine.snapshot()
        txn_out = next(t for t in snap["transactions"] if t["id"] == txn_id)
        self.assertEqual(txn_out["state"], "offered")
        self.assertEqual(txn_out["late_discards"], 1)
        net_out = next(n for n in snap["networks"] if n["id"] == "LAN1")
        self.assertEqual(net_out["stats"]["late_dropped"], 1)

    def test_retry_credits_only_its_own_offer_when_old_offer_arrives_first(self):
        # First attempt: timeout shorter than the upstream delay.
        self.engine.set_delay({"upstream": "A", "delay_ms": 1200})
        first = self.engine.submit_request(
            {"xid": "777", "client_id": "retry-cid", "networks": ["LAN1"], "timeout_ms": 400}
        )
        t1_id = first["txns"][0]
        time.sleep(0.55)  # T1 times out; its OFFER is still pending at the server
        snap = self.engine.snapshot()
        t1 = next(t for t in snap["transactions"] if t["id"] == t1_id)
        self.assertEqual(t1["state"], "timeout")

        # Retry immediately, same xid + client id, same upstream. Make the
        # second answer quick so T2's own OFFER still beats T1's late one.
        self.engine.set_delay({"upstream": "A", "delay_ms": 100})
        second = self.engine.submit_request(
            {"xid": "777", "client_id": "retry-cid", "networks": ["LAN1"], "timeout_ms": 3000}
        )
        t2_id = second["txns"][0]
        self.assertNotEqual(t1_id, t2_id)
        self.wait_settled()

        # T2 settles fast; T1's stale OFFER (1200 ms server delay) is still in
        # flight. Wait for it so its discard can be verified.
        deadline = time.time() + 3.0
        while time.time() < deadline:
            snap = self.engine.snapshot()
            t1 = next(t for t in snap["transactions"] if t["id"] == t1_id)
            if t1["late_discards"] >= 1:
                break
            time.sleep(0.05)
        snap = self.engine.snapshot()
        t1 = next(t for t in snap["transactions"] if t["id"] == t1_id)
        t2 = next(t for t in snap["transactions"] if t["id"] == t2_id)
        # The retry is credited with its own OFFER; the attempt numbers differ.
        self.assertEqual(t2["state"], "offered")
        self.assertEqual(t2["attempt_no"], 2)
        self.assertIsNotNone(t2["offer"])
        self.assertNotEqual(t1["attempt_token_hex"], t2["attempt_token_hex"])
        # The first attempt stays timed out and owns the stale OFFER discard,
        # even though that stale OFFER arrived while the retry was in flight.
        self.assertEqual(t1["state"], "timeout")
        self.assertIsNone(t1["offer"])
        self.assertGreaterEqual(t1["late_discards"], 1)
        self.assertEqual(t2["late_discards"], 0)
        net = next(n for n in snap["networks"] if n["id"] == "LAN1")
        self.assertEqual(net["stats"]["timed_out"], 1)
        self.assertEqual(net["stats"]["offered"], 1)
        self.assertGreaterEqual(net["stats"]["late_dropped"], 1)
        drop_events = [
            e for e in snap["events"]
            if e["kind"] == "late_drop" and e["txn"] == t1_id
        ]
        self.assertTrue(drop_events, "stale OFFER discard must be logged on the timed-out first attempt")

    def test_stale_offer_dropped_on_first_attempt_even_when_it_arrives_last(self):
        # Opposite ordering: the retry's own OFFER arrives first; the first
        # attempt's late OFFER only shows up afterwards and must still be
        # charged to the (still-timeout) first attempt.
        self.engine.set_delay({"upstream": "A", "delay_ms": 1500})
        first = self.engine.submit_request(
            {"xid": "888", "client_id": "retry-cid-2", "networks": ["LAN1"], "timeout_ms": 400}
        )
        t1_id = first["txns"][0]
        time.sleep(0.55)
        # Retry with an even faster upstream answer.
        self.engine.set_delay({"upstream": "A", "delay_ms": 100})
        second = self.engine.submit_request(
            {"xid": "888", "client_id": "retry-cid-2", "networks": ["LAN1"], "timeout_ms": 3000}
        )
        t2_id = second["txns"][0]
        time.sleep(0.6)  # T2 offered; T1's OFFER still scheduled (~1500ms total)
        snap = self.engine.snapshot()
        t2 = next(t for t in snap["transactions"] if t["id"] == t2_id)
        self.assertEqual(t2["state"], "offered")
        self.assertEqual(t2["late_discards"], 0)
        # Now let the first attempt's stale OFFER arrive.
        time.sleep(1.3)
        snap = self.engine.snapshot()
        t1 = next(t for t in snap["transactions"] if t["id"] == t1_id)
        t2 = next(t for t in snap["transactions"] if t["id"] == t2_id)
        self.assertEqual(t1["state"], "timeout")
        self.assertIsNone(t1["offer"])
        self.assertGreaterEqual(t1["late_discards"], 1)
        # The completed retry must not be touched by the late packet.
        self.assertEqual(t2["state"], "offered")
        self.assertEqual(t2["late_discards"], 0)
        self.assertEqual(
            [e["txn"] for e in snap["events"] if e["kind"] == "late_drop"],
            [t1_id] * len([e for e in snap["events"] if e["kind"] == "late_drop"]),
        )

    def test_offer_without_attempt_token_is_refused(self):
        result = self.engine.submit_request(
            {"xid": "999", "client_id": "no-token", "networks": ["LAN1"]}
        )
        self.wait_settled()
        txn_id = result["txns"][0]
        txn = self.engine.txns[txn_id]
        net = self.engine.networks["LAN1"]
        rogue = dhcp.encode_offer(
            xid=txn["xid"],
            chaddr=txn["chaddr"],
            client_id=txn["cid_bytes"],
            grant=dhcp.LeaseGrant(
                yiaddr="10.0.1.77",
                subnet_mask="255.255.255.0",
                routers=[],
                dns=[],
                lease_time=600,
                renewal_time=300,
                server_id="10.0.10.10",
            ),
            giaddr="10.0.1.1",
            # Deliberately no attempt token.
        )
        net.relay_transport._sock.sendto(rogue, ("127.0.0.1", net.relay_port))  # type: ignore[attr-defined]
        time.sleep(0.4)
        snap = self.engine.snapshot()
        txn_out = next(t for t in snap["transactions"] if t["id"] == txn_id)
        # The legitimately offered txn is unaffected; the rogue packet is dropped.
        self.assertEqual(txn_out["state"], "offered")
        kinds = [e["kind"] for e in snap["events"]]
        self.assertIn("relay_drop", kinds)

    def test_same_xid_same_cid_retry_tokens_stay_distinct(self):
        self.engine.submit_request(
            {"xid": "1010", "client_id": "same", "networks": ["LAN1"], "timeout_ms": 300}
        )
        time.sleep(0.45)
        self.engine.submit_request(
            {"xid": "1010", "client_id": "same", "networks": ["LAN1"], "timeout_ms": 3000}
        )
        self.wait_settled()
        snap = self.engine.snapshot()
        txns = [t for t in snap["transactions"] if t["xid"] == 1010]
        self.assertEqual(len(txns), 2)
        tokens = {t["attempt_token_hex"] for t in txns}
        self.assertEqual(len(tokens), 2)
        self.assertEqual(sorted(t["attempt_no"] for t in txns), [1, 2])

    def test_delay_affects_latency(self):
        self.engine.set_delay({"upstream": "A", "delay_ms": 800})
        self.engine.submit_request({"xid": "555", "client_id": "slow", "networks": ["LAN1"]})
        self.wait_settled()
        txn = self.engine.snapshot()["transactions"][0]
        self.assertEqual(txn["state"], "offered")
        self.assertGreaterEqual(txn["latency_ms"], 780)
        self.assertLess(txn["latency_ms"], 1200)

    def test_duplicate_in_flight_rejected(self):
        self.engine.set_delay({"upstream": "A", "delay_ms": 2000})
        self.engine.submit_request(
            {"xid": "666", "client_id": "x", "networks": ["LAN1"], "timeout_ms": 3000}
        )
        with self.assertRaises(ValueError):
            self.engine.submit_request(
                {"xid": "666", "client_id": "x", "networks": ["LAN1"]}
            )


class HTTPTests(unittest.TestCase):
    """Spawns the real HTTP server on an ephemeral port."""

    @classmethod
    def setUpClass(cls):
        import json
        import urllib.request

        from dhcplab.server import Handler, load_config
        from http.server import ThreadingHTTPServer

        cls.engine = Engine(load_config(str(CONFIG)))
        cls.engine.start()
        handler_cls = type("BoundHandler", (Handler,), {"engine": cls.engine})
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        cls.httpd.daemon_threads = True
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.engine.stop()

    def post(self, path, payload):
        import json
        import urllib.request

        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read())

    def get(self, path):
        import json
        import urllib.request

        with urllib.request.urlopen(self.base + path, timeout=10) as resp:
            return json.loads(resp.read())

    def test_http_flow(self):
        s = self.get("/api/state")
        self.assertIn("networks", s)
        r = self.post("/api/request", {"xid": "0xBEEF", "client_id": "http", "networks": "both"})
        self.assertEqual(r["xid"], 0xBEEF)
        time.sleep(0.9)
        s = self.get("/api/state")
        offered = [t for t in s["transactions"] if t["state"] == "offered"]
        self.assertEqual(len(offered), 2)

    def test_http_validation(self):
        import urllib.error

        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post("/api/request", {"xid": "0", "client_id": "bad"})
        self.assertEqual(ctx.exception.code, 400)

    def test_static_ui_served(self):
        import urllib.request

        with urllib.request.urlopen(self.base + "/", timeout=10) as resp:
            body = resp.read().decode()
        self.assertIn("双隔离网", body)
        self.assertIn("/app.js", body)


if __name__ == "__main__":
 unittest.main()
