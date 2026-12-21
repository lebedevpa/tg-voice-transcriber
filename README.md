# tg-voice-transcriber

Turn every voice message and round video ("video note") in a Telegram chat into text, **offline, on your own computer**, and read the whole chat with the transcripts in place.

[Русская версия ниже](#по-русски)

- Works on a **Telegram Desktop export** (HTML), so it can process years of history at once, including round videos.
- Speech recognition runs locally with [onnx-asr](https://github.com/istupakov/onnx-asr). Default model: **GigaAM v2** (Russian). Your audio and text are never uploaded; the only download is the model on the first run, and the tool switches off ONNX Runtime's usage telemetry when it starts.
- Every transcript keeps its date and sender, taken from the export.
- A live progress page on `127.0.0.1` (at a random address it prints, so other users of the computer cannot open it) shows files done, speed, time left and the latest transcripts.
- Resumable: stop with Ctrl+C, run the same command again, it continues where it stopped. Newest messages go first.
- Output: `chat.html` (search, filter by sender, "voice only", month list), `chat.txt` (one line per message, handy for grep or for an LLM), and `transcripts.jsonl`.

Tested on a real chat: 85,948 messages, 15,592 voice messages and round videos, 95.6 hours of audio, transcribed in a few hours on a laptop CPU (AMD Ryzen AI 9 HX 370, 3 workers x 6 threads, int8 model, 23-37x realtime, about 2.5 GB RAM in total).

## 1. Export the chat

Telegram Desktop → open the chat → ⋮ → **Export chat history** → tick **Voice messages** and **Video messages** (photos and videos are not needed) → Format **HTML** → Export.

Very large exports can stall on one file. Export again with a **From** date just after the file it stopped on, then pass both folders to the tool: it merges them.

## 2. Run

You need [uv](https://docs.astral.sh/uv/) (or Python 3.11+ with pip) and `ffmpeg`.

```sh
git clone https://github.com/lebedevpa/tg-voice-transcriber
cd tg-voice-transcriber
uv run tgvt run "$HOME/Downloads/Telegram Desktop/ChatExport_2026-01-01" --out ~/chat-text
```

Open the progress link it prints (`http://127.0.0.1:8795/<random>/`). The model (a few hundred MB) is downloaded once from Hugging Face on the first run. When it finishes, open `~/chat-text/chat.html`.

Without uv: `python -m venv .venv && .venv/bin/pip install . && .venv/bin/tgvt run ...`

Quick test first: add `--limit 20` to transcribe only the 20 newest files.

## Options

| option | default | |
|---|---|---|
| `--out DIR` | `./tgvt-out` | where results go |
| `--model NAME` | `gigaam-v2-rnnt` | any [onnx-asr model name](https://istupakov.github.io/onnx-asr/supported-models/); for other languages try `nemo-parakeet-tdt-0.6b-v3` or `whisper-base` (not tested by the author) |
| `--model-path DIR` | | use model files already on disk |
| `--quant` | `int8` | `none` for full precision: almost the same text in our test, more memory |
| `--workers`, `--threads` | from CPU count | processes and threads per process; RAM grows with workers |
| `--port` | `8795` | progress page, `0` to turn it off |
| `--limit N` | | only the newest N files |
| `--title` | `Telegram chat` | title of chat.html |

Other commands: `tgvt parse` (only read the export), `tgvt dashboard --out DIR` (only the progress page), `tgvt render --out DIR` (rebuild chat.html and chat.txt).

## Output files

- `messages.jsonl`: every message: `date`, `from`, `text`, `media`, `kind` (`voice`, `round` or empty).
- `jobs.jsonl`: audio files to transcribe.
- `transcripts.jsonl`: one line per file: `file`, `date`, `from`, `kind`, `dur` (seconds), `text`.
- `errors.jsonl`: files ffmpeg could not read (tried again on the next run) and files shorter than Telegram says (their text is kept, but a complete copy from another export is preferred next time).
- `chat.html.bak`, `chat.txt.bak`: the previous version of the results.
- `meta.json`: the model and the chat. One output folder holds one chat and one model; use another `--out` to try a different model or chat (adding a newer export of the same chat is fine).
- `chat.html`, `chat.txt`: the chat with transcripts inline.

Your chat stays on your disk. The output folder is created readable only by you; keep it private, it contains the conversation.

## Notes

- Long messages are cut at the quietest moment into pieces of 15-30 s, because the GigaAM model has a length limit (about 200 s).
- Round videos named `video (N).mp4` carry no date in the file name; the date comes from the HTML. Audio files that are on disk but not in the HTML are still transcribed, with the date from the file name if it has one.
- Only the HTML export format is supported for now.
- Forwarded messages appear as `[forwarded]` without the original text, and service messages (pins, calls, joins) are skipped.
- Overlapping exports of the same chat are merged by message id, so nothing is counted twice.

## Tests

```sh
uv run python -m unittest discover -s tests -t .
```

## License

MIT. Models have their own licenses, see their pages on Hugging Face.

---

## По-русски

Расшифровывает все голосовые и кружочки из чата Telegram **без интернета, на твоём компьютере**, и собирает переписку с текстом расшифровок на своих местах.

- Берёт **экспорт Telegram Desktop** (HTML), поэтому за один запуск обрабатывает годы переписки, включая кружочки.
- Распознавание локальное через [onnx-asr](https://github.com/istupakov/onnx-asr), по умолчанию модель **GigaAM v2** для русского. Аудио и текст никуда не отправляются: из интернета скачивается только модель при первом запуске, а телеметрию ONNX Runtime инструмент отключает при старте.
- У каждой расшифровки есть дата и автор из экспорта.
- Живая страница прогресса на `127.0.0.1`: сколько готово, скорость, сколько осталось, последние расшифровки.
- Можно прервать Ctrl+C и запустить ту же команду снова: продолжит с места остановки. Сначала идут свежие сообщения.
- На выходе `chat.html` (поиск, фильтр по автору, «только голосовые», список месяцев), `chat.txt` (строка на сообщение, удобно искать или отдать нейросети) и `transcripts.jsonl`.

Проверено на настоящем чате: 85 948 сообщений, 15 592 голосовых и кружочков, 95,6 часа аудио, расшифровка заняла несколько часов на процессоре ноутбука (AMD Ryzen AI 9 HX 370, 3 процесса по 6 потоков, модель int8, в 23-37 раз быстрее реального времени, около 2,5 ГБ памяти).

### Как пользоваться

1. Telegram Desktop → открой чат → ⋮ → **Export chat history** → отметь **Voice messages** и **Video messages** (фото и видео не нужны) → формат **HTML** → Export. Если большая выгрузка зависла на одном файле, выгрузи ещё раз с датой **From** сразу после него и передай обе папки: инструмент их склеит.
2. Нужны [uv](https://docs.astral.sh/uv/) и `ffmpeg`:

```sh
git clone https://github.com/lebedevpa/tg-voice-transcriber
cd tg-voice-transcriber
uv run tgvt run "$HOME/Downloads/Telegram Desktop/ChatExport_2026-01-01" --out ~/chat-text
```

3. Прогресс по ссылке, которую напечатает команда (`http://127.0.0.1:8795/<случайный адрес>/`). При первом запуске модель (несколько сотен МБ) скачается с Hugging Face один раз. В конце открой `~/chat-text/chat.html`.

Для пробы добавь `--limit 20`: расшифрует только 20 самых свежих файлов. Остальные параметры в таблице выше.

Папка с результатом содержит всю переписку, не выкладывай её никуда.
