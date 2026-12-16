"""Receipt boundary tests. Run with python rust/qec-core/verify_tests.py."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import verify


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_snapshot_is_isolated_and_rejects_drift(self):
        for name, data in verify.read_inputs(verify.HERE).items():
            path = self.dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        source = self.dir / "src/lib.rs"
        original = source.read_bytes()
        with patch.object(verify, "HERE", self.dir):
            with self.assertRaisesRegex(ValueError, "source changed"):
                with verify.snapshot() as (root, hashes, _):
                    source.write_bytes(b"edited after capture")
                    self.assertEqual((root / "src/lib.rs").read_bytes(), original)
                    self.assertEqual(hashes["src/lib.rs"], sha256(original).hexdigest())
            source.write_bytes(original)
            with self.assertRaisesRegex(ValueError, "source changed"):
                with verify.snapshot() as (root, _, _):
                    (root / "Cargo.toml").write_bytes(b"edited while testing")

    def test_no_partial_or_overwritten_receipt(self):
        path = self.dir / "proof.json"
        with patch.object(verify.os, "fsync", side_effect=OSError("interrupted")):
            with self.assertRaisesRegex(OSError, "interrupted"):
                verify.publish(path, b"unpublished")
        self.assertEqual(list(self.dir.iterdir()), [])
        link = verify.os.link

        def publish_once(src, dest):
            self.assertFalse(path.exists())
            self.assertEqual(Path(src).read_bytes(), b"complete\n")
            link(src, dest)

        with patch.object(verify.os, "link", side_effect=publish_once):
            verify.publish(path, b"complete\n")
        with self.assertRaises(FileExistsError):
            verify.publish(path, b"different")
        self.assertEqual(list(self.dir.iterdir()), [path])
        self.assertEqual(path.read_bytes(), b"complete\n")

    def test_replay_never_executes_reference_modules(self):
        def forbid_reference(frame, event, arg):
            if event == "call" and frame.f_code.co_filename.endswith((
                    "stability_probe.py", "trapping_sets.py",
                    "deterministic_construction.py", "css_equivalence.py")):
                raise AssertionError("receipt executed reference code")

        # Use the real input digests, with tiny synthetic Rust replies in a
        # test-only snapshot. Both generators and both replay loops must run.
        def fixture(name, reply):
            manifest = json.loads((verify.HERE / name).read_bytes())
            manifest["output_sha256"] = sha256(reply).hexdigest()
            return manifest

        base = fixture("reference.json", b"base")
        construction = fixture("construction.json", b"construction")
        (self.dir / "construction.json").write_bytes(verify.canonical(construction))
        snapshot = nullcontext((self.dir, {}, base))

        def run(args, *, input=None, **kwargs):
            if input is None:
                self.assertEqual(args[0], "cargo")
                return None
            manifest = construction if args[-1] == "construct" else base
            if sha256(input).hexdigest() != manifest["input_sha256"]:
                return SimpleNamespace(returncode=2, stdout=b"", stderr=b"INVALID_INPUT\n")
            reply = b"construction" if args[-1] == "construct" else b"base"
            return SimpleNamespace(returncode=0, stdout=reply, stderr=b"")

        previous = sys.getprofile()
        try:
            sys.setprofile(forbid_reference)
            with (patch.object(verify, "snapshot", return_value=snapshot),
                  patch.object(verify.subprocess, "run", side_effect=run) as commands):
                proof = verify.verify()
        finally:
            sys.setprofile(previous)
        calls = [c for c in commands.call_args_list if c.args[0][-1] == "construct"]
        self.assertEqual(len(calls), 2 + len(verify.construction_cases.INVALID))
        self.assertEqual(proof["construction"]["reference"], construction)


if __name__ == "__main__":
    unittest.main()
