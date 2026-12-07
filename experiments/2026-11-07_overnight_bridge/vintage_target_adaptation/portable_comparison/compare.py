"""Compare frozen mixed-20 students on the same local packet sequence."""
import argparse
import hashlib
import json
import unicodedata
import warnings
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def input_tensor(rows):
    x = torch.as_tensor(rows, dtype=torch.float32)
    if x.ndim != 3 or x.shape[1:] != (3, 30) or not torch.isfinite(x).all() or not torch.equal(x, x.round()):
        raise ValueError("유한한 정수로 구성된 3×30 배열이 필요합니다.")
    for a in x:
        n = int((a[1] != 0).sum())
        if not (2 <= n <= 30) or not (a[:, n:] == 0).all() or not (a[1, :n].abs() == 1).all():
            raise ValueError("관찰 패킷의 방향은 ±1이며, 남은 열은 뒤에 0을 채웁니다.")
        if a[0, 0] != 0 or a[0].min() < 0 or a[2, :n].min() <= 0 or a[2].max() > 65535:
            raise ValueError("밀리초 단위 간격(첫 패킷 0)과 양의 페이로드 바이트를 확인하세요.")
    return x


def main():
    parser = argparse.ArgumentParser(description="동일 패킷으로 혼합20 원 학생과 재생 학생의 첫 예측을 확인합니다.")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--input", type=Path, help="사용자 3×30 JSON")
    src.add_argument("--service", help="실제 정답 서비스 이름으로 예시 1건 선택")
    parser.add_argument("--seed", type=int, choices=[301, 302], help="생략 시 두 시드")
    parser.add_argument("--scores", action="store_true", help="서비스 순서에 맞춰 20개 원판정 확률도 JSON에 표시")
    parser.add_argument("--json", action="store_true", help="구조화된 결과")
    args = parser.parse_args()
    manifest = read("manifest.json")
    classes = read("classes.json")
    cases = read("examples.json")
    if args.input:
        cases = [{"service": None, "ppi": json.loads(args.input.read_text(encoding="utf-8"))}]
    elif args.service:
        cases = [r for r in cases if r["service"] == args.service]
        if not cases:
            parser.error("서비스는 다음 중 하나입니다. " + ", ".join(classes))
    try:
        x = input_tensor([r["ppi"] for r in cases])
    except (TypeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    torch.set_num_threads(1)
    rows = [{"truth": r["service"]} for r in cases]
    seeds = [args.seed] if args.seed else [301, 302]
    with torch.inference_mode():
        for seed in seeds:
            for role in ("base", "replay"):
                filename = f"{role}_{seed}.pt"
                path = HERE / filename
                if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files"][filename]:
                    raise RuntimeError(f"가중치 파일의 SHA-256이 일치하지 않습니다. {filename}")
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=r".*torch\.jit\.load.*deprecated.*", category=FutureWarning)
                    model = torch.jit.load(str(path), map_location="cpu").eval()
                result = model(x)
                p = result[0] if role == "base" else result.softmax(dim=1)
                if p.shape != (len(cases), len(classes)) or not torch.isfinite(p).all():
                    raise RuntimeError("모델 출력의 크기나 값이 예상과 다릅니다.")
                for row, vec in zip(rows, p):
                    key = f"{role}_{seed}"
                    row[key] = classes[int(vec.argmax())]
                    if args.scores:
                        row[key + "_scores"] = vec.tolist()
    if args.json or args.scores:
        print(json.dumps({"classes": classes, "rows": rows}, ensure_ascii=False))
    else:
        print("CESNET-QUIC22 W47 · 실제 예시, 서비스당 1건" if not args.input else "사용자 입력 · 정답 미제공")
        header = ["실제 서비스"] + [item for s in seeds for item in [f"원 학생 {s}", f"재생 학생 {s}"]]
        table = [header]
        for row in rows:
            table.append([row["truth"] or "—"] + [row[f"{r}_{s}"] for s in seeds for r in ("base", "replay")])
        def width(cell):
            return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in cell)
        widths = [max(map(width, column)) for column in zip(*table)]
        for line in table:
            print(" | ".join(cell + " " * (w - width(cell)) for cell, w in zip(line, widths)).rstrip())


if __name__ == "__main__":
    main()
