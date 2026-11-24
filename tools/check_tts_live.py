"""Live WebSocket TTS smoke: capture native PCM and verify interruption.

Uses the configured chat model for two short requests; does not reset the session.
Run after service startup: backend/.venv/bin/python tools/check_tts_live.py --output NEW_DIR
"""
import argparse
import asyncio
import json
import ssl
import struct
import time
import wave
from pathlib import Path
from uuid import uuid4

from websockets.asyncio.client import connect


async def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    tls = ssl.create_default_context()
    tls.check_hostname = False
    tls.verify_mode = ssl.CERT_NONE
    options = {"ssl": tls} if args.url.startswith("wss:") else {}
    async with connect(args.url, proxy=None, max_size=8 * 1024 * 1024, **options) as ws:
        async def send(**data):
            await ws.send(json.dumps(data, ensure_ascii=False))

        async def receive():
            raw = await ws.recv()
            if isinstance(raw, bytes):
                typ, flags, seq = struct.unpack("<BBH", raw[:4])
                assert typ == 2 and flags in (0, 1) and (len(raw) - 4) % 2 == 0
                return {"type": "audio", "seq": seq, "pcm": raw[4:]}
            event = json.loads(raw)
            assert event["type"] != "error", event
            return event

        async with asyncio.timeout(15):
            while (await receive())["type"] != "session.snapshot":
                pass
        results = []
        for interrupted in (False, True):
            await send(type="chat.send", scope="all", speak=True, client_msg_id="tts_check_" + uuid4().hex,
                       text=("请用两句话解释为什么移项要变号。" if not interrupted else
                             "请用大约150字解释一元一次方程的移项规则。"))
            seq, start_event, text, pcm, packets, stopped = None, None, "", bytearray(), [], False
            began = time.perf_counter()
            async with asyncio.timeout(120):
                while True:
                    event = await receive()
                    kind = event["type"]
                    if kind == "chat.message_start":
                        seq = event["turn_seq"]
                    elif kind == "chat.message_done" and event["turn_seq"] == seq:
                        text = event["full_text"]
                    elif kind == "tts.start" and event["turn_seq"] == seq:
                        start_event = event
                        assert event["sample_rate"] == 48000 and event["speed"] == 1.0
                        assert event["format"] == "pcm_s16le"
                    elif kind == "audio" and event["seq"] == seq and event["pcm"]:
                        assert start_event is not None, "Audio arrived before its format metadata"
                        pcm.extend(event["pcm"])
                        packets.append([time.perf_counter() - began, len(event["pcm"])])
                        if interrupted and not stopped:
                            stopped = True
                            await send(type="chat.stop", turn_seq=seq)
                    elif kind == "tts.end" and event["turn_seq"] == seq and not interrupted:
                        assert not event["failed"] and not event["interrupted"]
                        break
                    elif kind == "voice.interrupted" and event["old_turn_seq"] == seq and interrupted:
                        assert stopped
                        # Frames queued before the acknowledgment are allowed; none after it.
                        try:
                            async with asyncio.timeout(.75):
                                while True:
                                    after = await receive()
                                    assert not (after["type"] == "audio" and after["seq"] == seq and after["pcm"])
                        except TimeoutError:
                            pass
                        break
            assert pcm and any(pcm)
            duration = len(pcm) / 96000
            name = "interrupted" if interrupted else "live"
            with wave.open(str(args.output / f"{name}.wav"), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(48000)
                wav.writeframes(pcm)
            await send(type="voice.playback_state", playing=False, turn_seq=seq)
            result = {"case": name, "format": start_event, "text": text, "duration_s": duration,
                      "first_audio_s": packets[0][0], "elapsed_s": time.perf_counter() - began,
                      "packets": packets, "interruption_verified": stopped}
            results.append(result)
            print(json.dumps({k: v for k, v in result.items() if k != "packets"}, ensure_ascii=False), flush=True)
        (args.output / "report.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="wss://127.0.0.1:8000/ws")
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
