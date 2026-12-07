"""Offline CPU prediction for one canonical 3 x 30 input."""
import argparse,json,math
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description='혼합20 오프라인 추론')
    parser.add_argument('--seed',choices=(301,302),type=int,default=301)
    parser.add_argument('--input',type=Path,help='3×30 배열을 담은 JSON. 생략 시 합성 예시.')
    args=parser.parse_args()
    obj=json.loads((args.input or HERE/'example.json').read_text())
    a=torch.tensor(obj,dtype=torch.float32)
    if a.shape!=(3,30) or not a.isfinite().all() or not torch.equal(a,a.round()):
        raise ValueError('IPT, DIR, SIZE 순서의 유한 정수 [3,30]이 필요합니다.')
    mask=a[1]!=0;n=int(mask.sum())
    if n<2 or not torch.all(mask[:n]) or torch.any(mask[n:]) or (a[:,n:]!=0).any():
        raise ValueError('관찰 패킷 뒤의 0 패딩을 확인하세요.')
    if a[0,0]!=0 or a[0].min()<0 or not torch.all(a[2,:n]>0) or a[2].max()>65535 or set(a[1,:n].tolist())!={-1.,1.}:
        raise ValueError('양방향 QUIC의 밀리초·방향(±1)·페이로드 바이트를 확인하세요.')
    torch.set_num_threads(1)
    names=json.loads((HERE/'classes.json').read_text())
    model=torch.jit.load(str(HERE/f'student_{args.seed}.pt'),map_location='cpu').eval()
    with torch.inference_mode():prob,utility=model(a.unsqueeze(0))
    print(json.dumps(dict(seed=args.seed,packets=n,raw_service=names[int(prob.argmax(1))],
                natural_decision_service=names[int(utility.argmax(1))]),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
