"""Replay timestamped, already-extracted CESNET packet metadata with a wall-clock timer."""
import heapq
import json
import time
from pathlib import Path

import torch

from factor_model import load_compact

HERE = Path(__file__).resolve().parent
DEADLINE_MS = 1000
LIMIT = 30


@torch.inference_mode()
def run(model, cases, classes):
    events = []
    for case in cases:
        identifier = case["id"]
        for ordinal, (age, direction, size) in enumerate(case["packets"]):
            heapq.heappush(events, (age, 0, identifier, ordinal, direction, size))
        # Packet events at the exact boundary precede the timeout.
        heapq.heappush(events, (DEADLINE_MS, 1, identifier, 0, 0, 0))
    streams = {case["id"]: [] for case in cases}
    results = {}
    start = time.monotonic_ns()
    while streams:
        age, is_timer, identifier, _, direction, size = heapq.heappop(events)
        if identifier not in streams:
            continue
        remaining = (start + age * 1_000_000 - time.monotonic_ns()) / 1e9
        if remaining > 0:
            time.sleep(remaining)
        packets = streams[identifier]
        if not is_timer:
            packets.append((age, direction, size))
            if len(packets) < LIMIT:
                continue
        before_predict = time.monotonic_ns()
        x = torch.zeros((1, 3, LIMIT), dtype=torch.float32)
        last_age = 0
        for col, (packet_age, packet_dir, packet_size) in enumerate(packets):
            x[0, :, col] = torch.tensor([packet_age-last_age, packet_dir, packet_size])
            last_age = packet_age
        prediction = int(model(x).argmax(1).item())
        done = time.monotonic_ns()
        results[identifier] = dict(trigger="1초 타이머" if is_timer else "30번째 패킷",
                                   retained=len(packets), service=classes[prediction], prediction=prediction,
                                   scheduled_ms=age, elapsed_ms=(done-start)/1e6,
                                   assemble_infer_ms=(done-before_predict)/1e6)
        del streams[identifier]
    return results


def main():
    torch.set_num_threads(1)
    src = json.loads((HERE/"timer_cases.json").read_text())
    model = load_compact(HERE/"compact.pt")
    with torch.inference_mode():
        for _ in range(20):
            model(torch.zeros(1, 3, LIMIT))
    res = run(model, src["cases"], src["classes"])
    for case in src["cases"]:
        r = res[case["id"]]
        if (r["retained"], r["prediction"]) != (case["expected_count"], case["expected_prediction"]):
            raise RuntimeError(f"Archived one-second reference differs for flow {case['id']}")
        print(f"{case['id']}  {r['trigger']} · {r['retained']}패킷 · {r['service']} "
              f"· 예정 {r['scheduled_ms']} ms · 결과 {r['elapsed_ms']:.2f} ms "
              f"· 조립과 추론 {r['assemble_infer_ms']:.2f} ms")
    print("저장된 간격에 따라 재생한 세 흐름이며, 실제 망 패킷을 수집하지 않습니다.")


if __name__ == "__main__":
    main()
