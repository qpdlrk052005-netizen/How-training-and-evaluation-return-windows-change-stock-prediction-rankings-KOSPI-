# How training and evaluation return windows change stock-prediction rankings (KOSPI)

학습·평가 수익률 구간에 따라 일별 종목 예측 벤치마크의 결론이 얼마나 달라지는가 — KOSPI 벤치마크

## 연구 질문
대표적인 종목 예측 연구(RSR, HIST, MASTER 등)는 종가끼리의 수익률로 학습 정답을 정의한다. 장 마감 뒤에 예측해서 다음 날 시가에 진입하면, 실제로 얻는 수익률은 다른 구간이다. 이 저장소는 같은 모델들을 세 가지 정답으로 학습하고 평가해서, **모델 순위가 구간에 따라 얼마나 바뀌는지** 측정한다. 특히 STRATA(2026)처럼 **저장된 예측을 다시 채점만** 할 때와, 매매 가능한 구간으로 **다시 학습**할 때 결론이 어떻게 다른지 비교한다.

| 정답 | 구간 |
|---|---|
| L1 (cc) | t일 종가 → t+1일 종가 (기존 연구의 표준) |
| L2 (oc) | t+1일 시가 → t+1일 종가 (다음 날 시가 진입) |
| L3 (q) | t+1일 종가 → t+2일 종가 (Qlib 기본 정답) |

| 조건 | 학습 | 평가 | 의미 |
|---|---|---|---|
| ① | L1 | cc | 기존 벤치마크 |
| ② | L1 | oc | 다시 채점 (STRATA 방식) |
| ③ | L2 | oc | 다시 학습 |
| ④ | L1 | q | Qlib 다시 채점 |
| ⑤ | L3 | q | Qlib 다시 학습 |

## 모델
- **딥러닝 (STRATA 비교군):** MLP, LSTM, GRU, TCN, Transformer, Mamba
- **주식 특화 딥러닝:** MASTER
- **기준선:** LightGBM, 16개 이상현상 신호 결합(학습 모수 없음)
- 딥러닝 모델은 모두 약 6만 개 파라미터로 크기를 맞춘다(`bench_stage1.py --match-params`).

## 사전 등록
가설(H1~H5), 검정, 성공 기준은 결과를 보기 전에 [`rev4/poster/LOCK_V2_KO.md`](rev4/poster/LOCK_V2_KO.md)에 잠갔다. 문서 지문(SHA-256)과 변경 이력은 [`rev4/poster/LOCK_LOG.txt`](rev4/poster/LOCK_LOG.txt)에 있다.
- 개발 구간: KOSPI 2016~2021년
- 확증 구간: KOSPI 2022~2026년, KOSDAQ (잠금, 한 번만 평가)

진행 현황은 [`rev4/poster/STATUS_KO.md`](rev4/poster/STATUS_KO.md), 개발 구간 실행 기록은 [`rev4/poster/V2_DEV_RUN_KO.md`](rev4/poster/V2_DEV_RUN_KO.md)에 있다.

## 코드
| 파일 | 역할 |
|---|---|
| `rev4/code/r4_ingest.py` | 원자료(가격, DART 재무, KRX 수급 등) → 전처리 데이터 (공시 시점 규칙 포함) |
| `rev4/code/r4_common.py`, `r4_stage1.py` | 데이터 적재, 폴드, 정규화 |
| `rev4/code/bench_stage1.py` | 모델 학습 (세 정답, 파라미터 수 맞춤, 확장 창, 시드 3개) |
| `rev4/code/run_v2.py` | 칸·폴드 단위 병렬 실행기 (이어 돌리기, 마감 시각) |
| `rev4/code/rerun_epoch1.py`, `run_rule2_chain.sh` | 학습 규칙 변경(2026-11-27, B 동결 전: 1에폭째 가중치를 남기지 않음, `--min-best-epoch 2`) 뒤 해당 칸·폴드를 찾아 다시 학습 |
| `rev4/code/r4_v2_yearly_stability.py`, `r4_v2_excl2016.py`, `r4_v2_reversal_margin.py` | 개발 구간 보고용: 연도별 일관성, 2016년 폴드 제외, 순위 뒤집힘의 여유 |
| `rev4/code/r4_v2_h2_cause.py`, `r4_v2_seed_count.py` | 개발 구간 보고용: H2 쌍 변화의 원인 분해, 학습 시드 수(1·2·3개)에 따른 H2 |
| `rev4/code/r4_v2_dev_eval.py` | 개발 구간 채점: 조건 ①~⑤, H1~H5, 순위 역전, Kendall τ, 견고성, 거래비용 |
| `rev4/aws/` | 클라우드 GPU 실행 스크립트 |

## 데이터
원자료와 전처리 데이터, 예측 결과는 배포하지 않는다(재배포 제한과 용량 때문). 데이터를 만드는 코드는 `rev4/code/r4_ingest.py`에 있다.

## 실행 (개발 구간)
```bash
python -u rev4/code/run_v2.py --preset all          # 학습 (rev4/results/bench/oof_v2/)
python -u -X utf8 rev4/code/r4_v2_dev_eval.py        # 채점 (rev4/results/v2_dev/)
```
