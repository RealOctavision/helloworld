import json, pathlib
from IPython.display import display, Markdown
root=pathlib.Path('/content/quic_autoloop_20261001')
read=lambda name:json.loads((root/name).read_text())
for name in ['stable_pretraining','size_mixture','scaled_reference','student_scale_confirmation','size_mixture_confirmation']:
    assert read(name+'/summary.json')['status']=='stage_complete'
    queue=read(name+'_queue.json')
    assert queue['status']=='stage_complete' and queue['exit_code']==0
student=read('student_scale_confirmation/summary.json')['conditions']
aug=read('size_mixture_confirmation/summary.json')['comparisons']['february']
f=lambda x:f'{100*x:.2f}'
lines=['# 연구 실험 종료','요청한 마지막 반복과 백업을 마쳤습니다. 새 실험은 예약하지 않습니다.',
       '', '| 비교 | 기존 | 변경 |','|---|---:|---:|',
       f"| 학생 정상 F1: 일반 학습 → 증류 | {f(student['baseline']['groups']['M3']['mean'])}% | {f(student['baseline']['groups']['M5']['mean'])}% |"]
for name,title in [('baseline','교사 정상 F1'),('size0.95','교사 크기 −5% F1'),('size1.05','교사 크기 +5% F1')]:
    groups=aug[name]['groups']
    lines.append(f"| {title}: 일반 학습 → 25% 증강 | {f(groups['clean']['mean'])}% | {f(groups['mix25']['mean'])}% |")
lines += ['', '모두 3시드 평균 macro-F1입니다. 학생은 클래스당 5,000개, 교사 증강 비교는 200개 조건입니다.',
          '', '**현재 추천:** 라벨 데이터 확대와 기존 사전학습 모델 활용을 우선하고, 학생에는 증류를 사용합니다. 교사 크기 증강은 정상 성능과 교란 대응 사이의 절충안입니다.',
          '', '추가 사전학습을 10회에서 30회로 늘리는 이점은 일관되지 않았습니다. 처음부터 사전학습한 모델도 기존 모델 활용보다 뚜렷하게 좋지 않았습니다.',
          '', '2월 검증과 3~5월 참고 데이터는 반복 관찰했습니다. 새 환경에서 검증된 배포 성능이나 위 방법들의 조합 효과를 뜻하지 않습니다.',
          '', '**백업 완료:** 로컬 quic_autoloop_final_20261001.tar.gz · 856개 파일 · 체크포인트 78개 · 전체 및 개별 해시 일치.',
          '', '학습 프로세스는 모두 종료됐습니다. Colab 런타임 자체는 연결된 상태입니다.']
display(Markdown('\n'.join(lines)))
print('RESEARCH_STOPPED_AFTER_CURRENT_WORK')
