import os
import shutil
import tempfile
import unittest

import numpy as np

from tgvt.asr import SR, jobs_from, pieces
from tgvt.export import iso_date, read_export
from tgvt.render import merge, write_html, write_txt

def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "fixture_export")


class ExportTest(unittest.TestCase):
    def test_seconds(self):
        from tgvt.export import seconds
        self.assertEqual([seconds(x) for x in ("00:07", "1:02:03", "Video message", "")], [7, 3723, 0, 0])

    def test_iso_date(self):
        self.assertEqual(iso_date("16.12.2026 15:10:09 UTC+02:00"), "2026-12-16T15:10:09+02:00")
        self.assertEqual(iso_date("garbage"), "")

    def test_read_export(self):
        msgs = read_export(FIXTURE)
        self.assertEqual(len(msgs), 4)
        self.assertEqual([m["from"] for m in msgs], ["Alice", "Alice", "Bob", "Bob"])
        self.assertEqual(msgs[0]["text"], "Good morning!\nHow are you?")
        self.assertEqual(msgs[1]["kind"], "voice")
        self.assertEqual(msgs[1]["len"], 7)
        self.assertEqual(msgs[3]["len"], 0)  # the fixture's round video has no length
        self.assertTrue(msgs[2]["fwd"])
        self.assertEqual(msgs[2]["text"], "")  # forwarded body is not the sender's own text
        self.assertEqual(msgs[3]["kind"], "round")
        self.assertEqual(msgs[3]["date"], "2026-01-02T10:01:05+02:00")


class JobsTest(unittest.TestCase):
    def test_jobs_need_files_on_disk(self):
        tmp = tempfile.mkdtemp()
        try:
            exp = os.path.join(tmp, "export")
            shutil.copytree(FIXTURE, exp)
            open(os.path.join(exp, "voice_messages", "audio_1@02-01-2026_09-16-10.ogg"), "wb").close()
            open(os.path.join(exp, "voice_messages", "audio_9@03-01-2026_08-00-00.ogg"), "wb").close()  # not in html
            jobs = jobs_from(read_export(exp), [exp])
            self.assertEqual(len(jobs), 2)
            self.assertEqual(jobs[0]["from"], "Alice")
            self.assertEqual(jobs[1]["date"], "2026-01-03T08:00:00")
        finally:
            shutil.rmtree(tmp)


class PiecesTest(unittest.TestCase):
    def test_long_audio_is_split_below_limit(self):
        a = np.random.default_rng(0).normal(0, 0.1, SR * 95).astype(np.float32)
        a[SR * 40 : SR * 40 + SR // 2] = 0  # a pause to cut at
        ps = pieces(a)
        self.assertTrue(all(len(p) <= 30 * SR for p in ps))
        self.assertGreaterEqual(sum(len(p) for p in ps), len(a) - SR // 4 * len(ps))


class RenderTest(unittest.TestCase):
    def test_txt_and_html(self):
        msgs = read_export(FIXTURE)
        tr = [{"file": msgs[1]["file"], "text": "hello there", "dur": 7.0}]
        rows = merge(msgs, tr)
        tmp = tempfile.mkdtemp()
        try:
            write_txt(rows, os.path.join(tmp, "chat.txt"))
            write_html(rows, os.path.join(tmp, "chat.html"), "Test </script> title")
            txt = _read(os.path.join(tmp, "chat.txt"))
            self.assertIn("[voice 0:07] hello there", txt)
            self.assertIn("[round video, not transcribed]", txt)
            html = _read(os.path.join(tmp, "chat.html"))
            self.assertNotIn("</script> title", html)
            write_txt(rows, os.path.join(tmp, "chat.txt"))
            self.assertTrue(os.path.exists(os.path.join(tmp, "chat.txt.bak")))  # the previous version is kept
        finally:
            shutil.rmtree(tmp)

    def test_repair_keeps_complete_last_record(self):
        from tgvt.asr import load_done
        tmp = tempfile.mkdtemp()
        try:
            p = os.path.join(tmp, "t.jsonl")
            with open(p, "w", encoding="utf-8") as f:
                f.write('{"file": "a"}\n{"file": "b"}')
            self.assertEqual(load_done(p), {("a", ""), ("b", "")})
        finally:
            shutil.rmtree(tmp)

    def test_overlapping_exports_merge_and_prefer_present_audio(self):
        from tgvt.__main__ import _prepare
        tmp = tempfile.mkdtemp()
        try:
            a, b, out = (os.path.join(tmp, n) for n in ("a", "b", "out"))
            shutil.copytree(FIXTURE, a)
            shutil.copytree(FIXTURE, b)
            open(os.path.join(b, "voice_messages", "audio_1@02-01-2026_09-16-10.ogg"), "wb").close()  # only b has it
            messages, jobs, _ = _prepare([a, b], out)
            self.assertEqual(len(messages), 4)
            self.assertEqual([j["file"] for j in jobs], [os.path.join(os.path.realpath(b), "voice_messages", "audio_1@02-01-2026_09-16-10.ogg")])
        finally:
            shutil.rmtree(tmp)

    def test_output_folder_refuses_another_chat_or_model(self):
        from tgvt.__main__ import _check_model, _prepare
        tmp = tempfile.mkdtemp()
        try:
            a, other, out = (os.path.join(tmp, n) for n in ("a", "other", "out"))
            shutil.copytree(FIXTURE, a)
            shutil.copytree(FIXTURE, other)
            p = os.path.join(other, "messages.html")
            with open(p, encoding="utf-8") as f:
                html = f.read()
            with open(p, "w", encoding="utf-8") as f:
                f.write(html.replace("Alice\n   </div>", "Carol\n   </div>", 1))
            _, _, chat = _prepare([a, a], out)  # the same folder twice is fine
            self.assertEqual(chat, "Alice")
            _check_model(out, "m", "int8", "", chat)
            with open(os.path.join(out, "transcripts.jsonl"), "w") as f:
                f.write('{"file": "a"}\n')
            with self.assertRaises(SystemExit):
                _prepare([other], out)  # another chat into the same folder
            with self.assertRaises(SystemExit):
                _prepare([a, other], os.path.join(tmp, "out2"))  # two different chats at once
            with self.assertRaises(SystemExit):
                _check_model(out, "other-model", "int8", "", chat)
        finally:
            shutil.rmtree(tmp)

    def test_changed_file_is_not_attached_and_is_redone(self):
        from tgvt.asr import fid
        tmp = tempfile.mkdtemp()
        try:
            exp = os.path.join(tmp, "e")
            shutil.copytree(FIXTURE, exp)
            path = os.path.join(exp, "voice_messages", "audio_1@02-01-2026_09-16-10.ogg")
            with open(path, "wb") as f:
                f.write(b"old")
            msgs = read_export(exp)
            tr = [{"file": msgs[1]["file"], "fid": fid(msgs[1]["file"]), "text": "old text", "dur": 1.0}]
            self.assertEqual(merge(msgs, tr)[1]["asr"], "old text")
            with open(path, "wb") as f:
                f.write(b"a different, longer file")  # re-exported: same name, other content
            self.assertIsNone(merge(msgs, tr)[1]["asr"])
        finally:
            shutil.rmtree(tmp)

    def test_rejected_model_leaves_files_alone(self):
        from tgvt.__main__ import _check_model, _prepare
        tmp = tempfile.mkdtemp()
        try:
            out = os.path.join(tmp, "out")
            _prepare([FIXTURE], out, check=lambda chat: _check_model(out, "m", "int8", "", chat))
            with open(os.path.join(out, "transcripts.jsonl"), "w") as f:
                f.write('{"file": "a"}\n')
            before = _read(os.path.join(out, "messages.jsonl"))
            os.utime(os.path.join(out, "messages.jsonl"), (1, 1))
            with self.assertRaises(SystemExit):
                _prepare([FIXTURE], out, check=lambda chat: _check_model(out, "other", "int8", "", chat))
            self.assertEqual(os.stat(os.path.join(out, "messages.jsonl")).st_mtime, 1)
            self.assertEqual(_read(os.path.join(out, "messages.jsonl")), before)
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()


class SafetyTest(unittest.TestCase):
    def test_inside_blocks_escape(self):
        from tgvt.export import inside
        root = os.path.realpath(FIXTURE)
        self.assertTrue(inside(root, "voice_messages/a.ogg").startswith(root))
        self.assertEqual(inside(root, "voice_messages/../../../etc/passwd"), "")
        self.assertEqual(inside(root, "/etc/passwd"), "")

    def test_placeholder_in_message_is_not_substituted(self):
        msgs = read_export(FIXTURE)
        msgs[0]["text"] = "__ROWS__ and __FROM__"
        tmp = tempfile.mkdtemp()
        try:
            write_html(merge(msgs, []), os.path.join(tmp, "c.html"), "__ROWS__")
            html = _read(os.path.join(tmp, "c.html"))
            self.assertEqual(html.count("const F=["), 1)
            self.assertIn("__ROWS__ and __FROM__", html)
        finally:
            shutil.rmtree(tmp)

    def test_repair_cuts_half_line(self):
        from tgvt.asr import load_done
        tmp = tempfile.mkdtemp()
        try:
            p = os.path.join(tmp, "t.jsonl")
            with open(p, "w", encoding="utf-8") as f:
                f.write('{"file": "a"}\n{"file": "b"')
            self.assertEqual(load_done(p), {("a", "")})
            self.assertEqual(_read(p), '{"file": "a"}\n')
        finally:
            shutil.rmtree(tmp)
