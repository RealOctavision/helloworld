"""Build the Korean result sheet from the saved production evaluations and CPU timings."""
from pathlib import Path
import csv
from functools import cache
import json

ROOT=Path(__file__).resolve().parent
RUNS={'teacher':'최종 교사 7개','hybrid':'CNN 3개 + 기존 재판정기','g3':'CNN 3개 + 증류한 보정층',
      'g1':'단일 CNN · 8비트 저장','single_small':'단일 CNN · 큰 층 4비트 저장',
      'accurate':'소형 학생','compact':'최소 학생'}
def read(file):
    return json.loads((ROOT/file).read_text())
@cache
def row(name,part):
    d=read(f'g1_{part}.json' if name=='teacher' else f'{name}_{part}.json')
    return d['teacher' if name=='teacher' else 'student']
def mb(name):
    path=ROOT/'release'/f'QUIC_{name}.zip' if name in ('teacher','hybrid') else ROOT/f'{name}.quicmodel'
    return path.stat().st_size/1e6

def deployment_summary():
    single_zip=(ROOT/'release/QUIC_single_student.zip').stat().st_size/1e6
    def loss(name,part):
        return (row('teacher',part)['macro_f1']-row(name,part)['macro_f1'])*100
    q4=read('single_small_benchmark.json')['latency']
    teacher=read('teacher_benchmark.json')['latency']
    gain=teacher['100']['median_ms']/q4['100']['median_ms']
    return [
        f"**단일 학생을 기본 배포본으로 권한다.** 실행기와 예제를 포함해 {single_zip:.2f} MB로, 최적화한 교사 ZIP 크기의 1/{mb('teacher')/single_zip:.0f}이다. 교사 대비 Macro-F1은 주 시험에서 {loss('single_small','test'):.2f}%p, 별도 확인에서 {loss('single_small','blind'):.2f}%p 낮았다. 같은 Mac에서 100건씩 분류할 때 처리량은 교사의 {gain:.1f}배였다.",
        '',
        f"서비스별 F1 보존이 더 중요하다면 CNN 3개와 기존 재판정기를 묶은 {mb('hybrid'):.2f} MB 배포본을 쓸 수 있다. 교사와의 차이는 주 시험 {loss('hybrid','test'):.2f}%p, 별도 확인 {loss('hybrid','blind'):.2f}%p다. 트리와 빈도표를 제거한 순수 3-CNN 학생은 {mb('g3'):.2f} MB에서 주 시험 {100*row('g3','test')['macro_f1']:.2f}%, 별도 확인 {100*row('g3','blind')['macro_f1']:.2f}%였다.",
    ]

def main():
    lines=['# QUIC 53종 최종 교사 최적화와 학생 모델 증류',
       '', '2026년 11월 24일. CESNET의 같은 망·같은 12개월에서 주 시험 2,371,448건과 별도 확인 556,687건을 평가했다. 두 집단은 기존 연구에서도 사용했다. Macro-F1은 실제 시험 빈도에서 구한 53개 서비스별 F1의 산술평균이다.',
       '', *deployment_summary(),
       '', '## 저장한 모델을 다시 읽은 결과', '',
       '| 모델 | 크기(MB) | 주 시험 Macro-F1 | 교사와 차이(%p) | 주 시험 정확도 | 별도 확인 Macro-F1 | 교사와 차이(%p) |',
       '|---|---:|---:|---:|---:|---:|---:|']
    for k,label in RUNS.items():
        a,b=row(k,'test'),row(k,'blind')
        lines.append(f"| {label} | {mb(k):.2f} | {a['macro_f1']*100:.2f}% | {(a['macro_f1']-row('teacher','test')['macro_f1'])*100:+.2f} | {a['accuracy']*100:.2f}% | {b['macro_f1']*100:.2f}% | {(b['macro_f1']-row('teacher','blind')['macro_f1'])*100:+.2f} |")
    lines+=['', '크기는 10진 MB다. 교사와 재판정기 결합형은 추론에 필요한 자산을 담은 배포 ZIP 크기이며, 순수 학생은 실행기가 읽는 모델 파일 크기다. 단일 4비트 학생의 실행기·입력 예제·명세까지 담은 전용 ZIP은 '+f"{(ROOT/'release/QUIC_single_student.zip').stat().st_size/1e6:.2f} MB"+'다. Python 실행 환경은 별도다. 기존 교사의 주요 원본 파일 합계는 약 907 MB였다.',
       '', '모든 학생·결합형은 저장 후 전체 행에서 다시 추론했다. 교사의 두 전수 수치는 원래 저장된 판정을 같은 정답으로 재집계했다. 최적화한 교사 ZIP은 별도 확인 자료에서 고정 추출한 2,048건을 원래 교사와 대조했다. [배포본 재현 결과](release_verification.json)',
       '', '## 어느 부분을 줄였나','',
       '- 교사에서는 패킷 패턴 빈도표의 각 행에 값이 있는 서비스만 저장했다. 111,149,904개 셀을 전부 조회해 원본과 같은 값을 확인했다. 원본 파일 444.60 MB를 16.22 MB에 저장했고, 빈도와 합계를 조회하는 배열의 메모리는 452.99 MB에서 45.50 MB로 줄었다. 같은 XGBoost 트리는 흐름마다 한 번 계산해 일곱 CNN이 공유한다. [빈도표 검증](table.json)',
       '- 학생의 학습 입력은 개발 자료 495,000건이다. 기존 개발 집단 세 곳에서 180,000·130,000·100,000건을, 희귀 서비스를 보강한 자료에서 85,000건을 뽑았다. 검증·주 시험·별도 확인 자료와 흐름 ID 또는 첫 30패킷의 방향·크기 배열이 겹치는 사례를 학습에서 제외했다. 53종이 모두 학습에 포함됐다. [추출 건수](sampling.json)',
       '- 일곱 CNN의 53개 점수 분포, 원래 재판정기가 최종 선택한 서비스, 데이터셋의 라벨을 함께 사용했다. CNN과 작은 트리 대체 신경망을 고정하고, 그 점수를 수정하는 작은 신경망을 학습했다. 학생은 자체 패킷 점수와 전체 통계, 허용된 헤더 특징으로 분류한다. 서버 이름·IP·User-Agent·서버 이름에서 파생된 multiplexing 값은 예측에 쓰지 않는다. 순수 학생은 실행할 때 교사·빈도표·원본 트리를 읽지 않는다.',
       '- 단일 CNN의 큰 분류층을 작은 행렬 두 개로 근사했을 때, 중간 차원이 128이면 검증 Macro-F1이 2.24%p 낮아졌다. 896차원에서는 허용 손실을 충족했으나 해당 층의 가중치 수가 약 6%만 줄었다. 최종 단일 소형판에서는 원래 구조를 유지하고 큰 행렬을 가중치 64개 단위로 4비트 저장했다. 8·6·4비트 간 선택은 검증에서 끝냈다. 실행 시 가중치는 FP32로 복원한다. [행렬 근사](factor_selection.json) · [저장 비트 수 비교](bitwidth_selection.json)',
       '- 보정값을 맞추는 검증 120,027건과 후보를 고르는 119,973건은 패킷 패턴별로 분리했다. 후보 선택 자료에서 증류 보정층을 더하면 단일 CNN의 Macro-F1은 90.14%에서 90.45%로, 3-CNN은 90.93%에서 91.33%로 올랐다. 두 비교 모두 가중치를 압축하기 전 결과다. [트리 교체·증류 전후 개발 결과](development.json)',
       '', '## 같은 Mac CPU에서 걸린 시간','',
       '| 모델 | 1건 중앙값(ms) | 1건 p95(ms) | 100건 중앙값(ms) | 100건 p95(ms) | 100건 배치 처리량(흐름/초) | 프로세스 최대 메모리(MB) |',
       '|---|---:|---:|---:|---:|---:|---:|']
    for k,label in {'dense_teacher':'같은 교사 · 원본 빈도표',**RUNS,'old':'이전 1.77 MB 모델'}.items():
        obj=read(k+'_benchmark.json');a,b=obj['latency']['1'],obj['latency']['100']
        lines.append(f"| {label} | {a['median_ms']:.3f} | {a['p95_ms']:.3f} | {b['median_ms']:.2f} | {b['p95_ms']:.2f} | {b['rows_per_sec']:,.0f} | {obj['peak_process_rss_MB']:.1f} |")
    lines+=['','모델마다 새 프로세스에서 같은 검증 입력을 사용했다. 두 배치 크기에서 8회씩 예열하고, 1건은 100회·100건은 35회 측정했다. 입력 검사, 특징 계산, 실제 추론과 재판정을 포함한다. 파일 읽기, 서버 통신, 흐름이 끝나기를 기다리는 시간은 제외했다. PyTorch와 XGBoost는 2스레드, 재판정기의 LightGBM은 3스레드다. 최대 메모리는 라이브러리와 로딩 과정도 포함하므로 가중치 파일 크기와 다르다.',
        '', '## 어떤 서비스에서 차이가 났나','',
        '| 주 시험 F1 | 교사 | CNN 3개 + 기존 재판정기 | CNN 3개 + 증류 보정층 | 단일 4비트 | 소형 학생 | 최소 학생 |','|---|---:|---:|---:|---:|---:|---:|']
    classes=read('g1_test.json')['classes']
    for label in ['usercentrics','connectad','facebook-messenger','google-drive','google-imasdk','google-translate']:
        i=classes.index(label)
        lines.append('| '+label+' | '+' | '.join(f"{row(k,'test')['f1'][i]*100:.2f}%" for k in ['teacher','hybrid','g3','single_small','accurate','compact'])+' |')
    lines+=['','[53종 전체의 서비스별 F1](서비스별_F1.csv)','',
        '## 실행 파일','','- [단일 경량 학생과 예제](release/QUIC_single_student.zip). 압축을 풀고 그 폴더에서 실행한다.','',
        '```sh','python serve.py single_small.quicmodel example.npz','```','',
        '- [학생 모델 전체](release/QUIC_students.zip). 같은 실행기에서 파일명만 변경한다. 서비스 이름을 출력하며, 정수 번호를 저장하려면 `--output predictions.npy`를 붙인다.',
        '- [교사 배포본](release/QUIC_teacher.zip) · [CNN 3개와 재판정기 결합형](release/QUIC_hybrid.zip). 각각 압축을 풀고 `python ranked.py example.npz`로 실행한다.',
        '- 입력은 최초 최대 30패킷의 간격·방향·크기, 종료된 흐름의 통계 37개, 허용된 헤더·패킷 유형·TLS 확장 유형이다. 각 배열의 열 순서는 ZIP 안의 `schema.json`에 있다. 작은 모델도 전체 통계를 사용하므로 종료 시점 판정이다.',
        '', '[학습과 평가 재현 방법](재현.md)']
    (ROOT/'결과.md').write_text('\n'.join(lines)+'\n')
    with (ROOT/'서비스별_F1.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['평가','서비스','건수',*RUNS.values()])
        for part in ('test','blind'):
            for i,label in enumerate(classes):
                w.writerow([part,label,row('teacher',part)['support'][i],*[f"{100*row(k,part)['f1'][i]:.5f}" for k in RUNS]])
if __name__=='__main__':main()
