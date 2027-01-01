# E9 등록 기록: Olist 2017 배송 도메인 확증 검증

- 등록 URL: https://osf.io/3h95d (OSF Preregistration, 즉시 공개 선택)
- 등록 제출: 2026-12-25 16:47 KST(07:47 UTC) 무렵, 등록 페이지 확인 16:48 KST
- 등록 전 커밋: e6aa722 (2026-12-25 14:07:18 KST) — 등록 문서, 적격성 확인(scripts/84), 분석 코드(scripts/85), 판정 코드(scripts/86), 데이터 해시
- OSF 양식의 사전 인지 항목은 보수적으로 'Authors have observed the data, but have not performed the proposed analyses' 를 골랐다
  (같은 데이터의 2018년 부분을 선행 원고에서 분석했기 때문).
- 등록 시점 파일 해시(SHA-256):
    003a33456dbbb205e36873684208f2b7823fb4fae8b1e6b1d6cf600c9df07f0c  docs/preregistration_E9_olist2017.md
    cf18fbb137d6b73b45e7b3dc17eb5f8cd907644c0d1155af1cb1ccde88cbed88  scripts/85_olist2017_prereg.py
    d6b95c94bf4cbd5446c98483b8c92ad94e348b8f2b7076723b3fa59a8a15a18f  scripts/86_olist2017_tests.py
    9b2035c61b02048f34f558635171c857a3c6c61e0efe67c73a0bb9fea8fe172f  scripts/40_boston311.py
    71a32c87fad33bba5105a491206f6e20eaf0293ddcb4eb0d55a56e53c72115c7  scripts/57_deadline_hazard_all.py
    8b2627b58e2e614a60a95f65afeffcb5015186a6ff15b3e41dcc2042a53327e9  src/external.py
    b1aaaea3e19f474b05934a2ef61f197a1df79fe1a22adc7d288325d0d4147b41  src/features.py
    c58cf3e906477d45725318904fdf4e1248db148c26bb85860f704cac7c6975a7  src/data.py
- 이 기록을 커밋한 뒤 scripts/85 → 86 을 그대로 실행한다. 실행 전 변경은 없다.

## 결과 (등록대로 실행, 2026-12-25 16:49~16:55 KST, 판단 39회, 제외 0회, 평균 지연률 0.048)

| 가설 | 평균 | 95% 구간(블록 3) | 판정 |
|---|---|---|---|
| P1 AUC dth_dl − mature | +0.034 | [+0.014, +0.060] | 지지 (39회 중 30회) |
| S1 AUC dth_dl − known | +0.036 | [+0.012, +0.066] | 지지 (Holm p 0.014) |
| S2 Brier mature − dth_dl | +0.0009 | [+0.0003, +0.0017] | 지지 (Holm p 0.012) |
| S3 비용 절감 dth_dl − mature | +0.001 | [−0.010, +0.011] | 지지 안 됨 |
| S4 AUC censored − arrived | +0.013 | [+0.002, +0.023] | 지지 (Holm p 0.040) |

평균 AUC: dth_dl 0.626, censored 0.639, arrived 0.626, mature 0.591, known 0.590. 사후 민감도(scripts/87): 블록 6·13 에서도 판정 같음.
탐색적으로 censored AFT 가 위험 모형보다 AUC 0.013 높았으나 구간이 0 을 포함했다([−0.036, +0.018]).
