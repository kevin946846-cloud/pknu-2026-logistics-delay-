# 관련 연구와 차용한 방법

이 프로젝트에서 쓴 방법이 어떤 연구에 기대고 있는지, 무엇을 그대로 가져오고 무엇을 바꿨는지, 그리고 이 데이터에서 실제로 효과가 있었는지 정리합니다. 채택 여부는 모두 같은 규칙(롤링 CV, 2월로 조정 → 3월은 보고만)으로 판정했습니다. 실행: `python scripts/08_literature_experiments.py`.

## 한눈에 보기

| 연구 | 차용한 아이디어 | 적용 위치 | 이 데이터에서의 결과 |
|---|---|---|---|
| Salari, Liu & Shen (2022), *M&SOM* 24(3) | 배송 소요시간 **분포**를 예측하고, 비용을 고려한 분위로 약속일을 정한다 | `src/promise.py`, 보고서 §5.1 | ✅ 같은 지연율을 더 짧은 약속으로 달성 (10% 지연: 29.1일 → 27.9일, 5%: 35.3일 → 33.8일) |
| Gibbs & Candès (2021), *NeurIPS* 34 | 적응형 컨포멀 추론(ACI): 분포가 바뀌어도 장기 적중률을 목표에 맞추도록 분위 수준을 온라인 조정 | `src/promise.py` (`aci_promises`, `PromiseEngine`), §5.2·§5.4·§5.5 | ✅ **운영 적용 + 확장.** 결과 확정 지연에 대응해 진행 중 약속의 조건부 지연 확률을 피드백으로 쓰는 "빠른 피드백 ACI"로 확장(2월 규칙으로 채택). 권역별 σ(중도절단 최대우도, 축소 추정)까지 더한 최종안: 3월 정시율 93.0%, 가장 나쁜 권역 92.3%, 격차 4.0%p (Olist +7일 74%) |
| Fisher, Gallino & Xu (2019), *JMR* 56(5) | 배송 속도 단축의 매출 효과: 영업일 1일당 온라인 매출 +1.45% (준실험, 이중차분) | `scripts/09_demand_sensitivity.py`, §5.7 | 수요 탄력성 β ≈ 1.0%/달력일 가정의 근거. 목표 90%의 손익분기 λ\* = 0.55 |
| Oblander & Jerath (2025), *M&SOM* | 약속 배송일 1일 개선당 수요 +1.82%, 1주 초과 약속에서 민감한 비선형 반응 | §5.7 | β 상한(1.8%/일) 가정. Olist 약속(평균 20일+)은 민감 구간. λ\* = 0.90 |
| Cui, Lu, Sun & Golden (2024), *M&SOM* 26(1) | 약속을 빠르게 보이면 매출·이익은 늘지만 반품 증가·고객 유지 감소 (현장 실험) | §5.7 | 지연 비용 λ > 0의 근거, 약속 길이 A/B 테스트 설계 참고 |
| Deshpande & Pendem (2023), *M&SOM* 25(3) | 물류 성과 → 평점 → 매출 경로 | §5.7 | λ에 평점·매출 경로를 포함하는 근거 |
| Ravula (2022), *J. Marketing Analytics* 11(2) | 지연 배송 시 리뷰 평점 하락 (조기 4.41 · 정시 4.16 · 지연 3.45) | §5.7 | λ의 평점 경로 근거 |
| Rao, Griffis & Goldsby (2011), *J. Operations Management* 29(7–8) | 배송 지연을 겪은 충성 고객의 이후 주문 빈도·금액 감소 | §5.7 | λ의 재구매 경로 근거 |
| Ho & Zheng (2004), *Management Science* 50(4) | 약속 길이(기대 설정)와 배송 신뢰도의 균형으로 시장 점유율 최대화 | §5.7 권역별 차등 목표 | 약속 목표를 경영 변수로 다루는 근거 |
| Cui, Li & Li (2020), *Management Science* 66(9) | 고품질 배송 옵션 제거 시 매출 −14.6%, 롱테일 상품은 덜 민감 (자연실험) | §5.7 | 품목별 차등 목표의 근거 (데이터로 품목별 β 추정 불가) |
| Cabral & Hortaçsu (2010), *J. Industrial Economics* 58(1) | 첫 부정 평가 후 판매자 주간 매출 증가율 +5% → −8% | §5.7 λ 분해 | 평점 경로 비용의 근거 |
| Nosko & Tadelis (2015 NBER WP 20830; 2026 *QME* 24(1)) | 나쁜 거래 경험이 플랫폼 전체 재방문을 줄이는 평판 외부효과 | §5.7 λ 분해 | 재구매 상실 비용이 판매자를 넘어 플랫폼으로 번지는 근거 |
| Tapia, Fariña, Urbina & Dujovne (2024), *JTAER* 19(2) | 칠레 온라인 소비자의 배송 속도·지연 보상 지불의사 (이산선택실험) | §5.7 | 중남미 소비자가 지연 보상에 가치를 둔다는 정성 근거 |
| Gartner (2024), *Benchmarks to Assess Your Customer Service Costs* (업계 보고서) | 문의 건당 처리비 중앙값: 상담원 US$13.50, 셀프서비스 US$1.84 | §5.7 λ 분해 | 문의 처리 단가 |
| Feng, Gossmann, Sahiner & Pirracchio (2022), *JAMIA* 29(5) | 성능 보장이 있는 온라인 베이지안 로지스틱 재보정 | `scripts/10_regime_recalibration.py`, §5.6 | ❌ 축소형 수준 보정으로 시험, 평시 폴드 악화로 기각 |
| Carvalho, Polson & Scott (2010), *Biometrika* 97(2) | 말굽 사전분포: 작은 신호는 0으로, 큰 신호는 통과 | §5.6 | ❌ 소프트 임계(κ = 2·SE) 근사로 시험, 기각. 평시 보정량이 잡음이 아니라 실제 추세였음 |
| Biswas & Kalbfleisch (2008), *Statistics in Medicine* 27(17) | 연속시간 위험 보정 CUSUM (중도절단 생존 감시) | §5.6 | ❌ 감지 게이트(\|z\| > 3)로 시험, 기각 |
| Gamerman (1991), *JRSS-C* 40(1) | 시간에 따라 변하는 동적 베이지안 생존 모형 | §5.6 | ❌ 시간 절편 δ 경량화로 시험. 최근 창에서 빠른 배송만 관측돼 δ가 편향, 기각 |
| Candès, Lei & Ren (2023), *JRSS-B* 85(1) | 외생적인 Type I 우측 중도절단에서 생존시간에 대한 보정된 예측 하한 | §2.4 설계 근거 | 설계 근거: 시점 T의 중도절단 시각(T − 판단 시각)이 모든 주문에 대해 알려지고 결과와 무관함 |
| van Houwelingen (2007), *Scand. J. Stat.* 34(1) | 랜드마킹: 추적 중 여러 시점에서 생존 중인 대상만으로 재학습하는 동적 예측 | `src/landmark.py`, §5.3 | ❌ 기각. AUC 우위 3/8칸, ECE 악화 (0.05 → 0.13). 라벨 확정 지연으로 스냅샷 표본이 편향 |
| Putter & van Houwelingen (2021), arXiv:2103.16252 | 랜드마킹은 단순하지만 올바르게 지정된 모형 기반 접근보다 효율이 낮을 수 있음 | §5.3 해석 | 기각 결과와 일치. 조건부 생존(모형 기반)이 더 우수 |
| Baryannis, Dani & Antoniou (2019), *FGCS* 101 | 공급망 지연 예측에서 성능–해석 가능성의 트레이드오프 | §2.6 단조 제약 | 생존 모델(A)의 단조 제약은 성능 손실 없이 해석 가능성을 확보. LightGBM에서는 이득 없음 |

## 1. 분포 예측 기반 약속일 산정 — Salari, Liu & Shen (2022)

- **원 연구**: 분위 회귀 숲을 확장해 배송 소요시간 분포를 예측하고, 비용을 고려한 결정 규칙으로 약속일을 정합니다. 이 규칙이 특정 비용 구조에서 최적임을 보였고, 실데이터에서 판매량 개선 가능성을 보고했습니다.
- **차용**: 분포 예측기로 우리 생존 모델(XGBoost AFT, 로그정규)을 그대로 씁니다. 약속일은 분위 q의 소요시간으로 정합니다. 늦은 배송 비용 c_late와 약속 1일 연장 비용 c_long이 있다면 최적 q = c_late / (c_late + c_long)입니다.
- **변경점**: 원 연구의 분위 회귀 숲 대신 중도절단을 처리하는 생존 모델을 씁니다. 이 데이터는 라벨이 늦게 확정되므로(§1.4) 배송 중 주문을 학습에 넣는 것이 핵심이기 때문입니다.
- **결과**: §5.1. 모델 예측은 Olist 예정일 정보를 전혀 쓰지 않는 독립형이 Olist 예정일 보정형보다 나았습니다.

## 2. 적응형 컨포멀 추론 — Gibbs & Candès (2021)

- **원 연구**: 분위 수준 α_t를 α_{t+1} = α_t + γ(α* − err_t)로 갱신합니다. 데이터 분포에 대한 가정 없이 장기 적중률이 목표로 수렴합니다.
- **변경점 (지연 피드백)**: 배송 결과는 즉시 나오지 않습니다. 약속 전에 수령되면 그날 "정시"가 확정되고, 수령되지 않은 채 약속일이 지나면 다음 날 "지연"이 확정됩니다. err_t는 그날 확정된 결과들의 지연 비율로 둡니다. 따라서 적응 속도는 2~4주의 피드백 지연에 묶입니다.
- **선택 절차**: γ ∈ {0.005, 0.01, 0.02, 0.05} 중 2월 주별 최대 이탈이 가장 작은 값을 골랐습니다(전체 0.05, 권역별 0.02). 3월은 평가에만 씁니다.
- **결과**: §5.2. 2월 결과를 미리 알고 보정한 고정 분위와 비슷한 수준을, 그날까지 확정된 결과만으로 달성했습니다. 권역별로 따로 조정하는 방식은 이점이 없었습니다.
- **확장 — 빠른 피드백 (§5.5)**: 원형 ACI는 결과 확정을 기다리느라 정체 시작기에 늦습니다(2월 정시율 87.8%). 확정 결과 대신 "최근 14일 발행 약속의 현재 추정 지연 비율"을 피드백으로 씁니다. 확정분은 실제 0/1, 진행 중인 약속은 생존 모델의 P(지연 | 지금까지 미수령) = S(τ)/S(e)입니다. 2월 주별 최대 이탈이 4.0%p → 2.9%p로 줄어 채택했습니다. 대가로 회복기에는 약속이 평균 1.3일 깁니다.
- **운영 안정화**: 분위가 경계에 닿았을 때 상태가 계속 쌓이는 적분 누적(windup)을 막도록 α도 경계에서 멈추게 했습니다.

## 3. 랜드마킹 동적 예측 — van Houwelingen (2007)

- **원 연구**: 여러 랜드마크 시점에서 아직 사건이 없는 대상만 모아 그 시점의 공변량으로 예측 모델을 다시 맞춥니다.
- **구현**: T − 7k일(k = 1..6) 스냅샷을 쌓은 super model입니다. 피처는 경과 일수, 예정일까지 남은 일수, 랜드마크 시점의 고객 주 운송 상태, 조건부 생존 확률입니다.
- **결과와 해석**: §5.3, 기각. 시점 T에 라벨이 확정된 스냅샷(예정일 < T)만 학습에 쓸 수 있어서, 최근 랜드마크일수록 빨리 끝나는 주문만 남는 편향이 생깁니다. 우리 데이터의 핵심 제약(라벨 확정 지연)이 다시 한계를 만든 사례이고, 배송 중 주문을 중도절단으로 직접 쓰는 생존 모델의 장점을 반대로 확인해 줍니다.

## 참고문헌

1. Salari, N., Liu, S., & Shen, Z.-J. M. (2022). Real-Time Delivery Time Forecasting and Promising in Online Retailing: When Will Your Package Arrive? *Manufacturing & Service Operations Management*, 24(3), 1421–1436. https://doi.org/10.1287/msom.2022.1081
2. Gibbs, I., & Candès, E. (2021). Adaptive Conformal Inference Under Distribution Shift. *Advances in Neural Information Processing Systems 34*. arXiv:2106.00170
3. Candès, E., Lei, L., & Ren, Z. (2023). Conformalized survival analysis. *Journal of the Royal Statistical Society Series B*, 85(1). arXiv:2103.09763
4. van Houwelingen, H. C. (2007). Dynamic Prediction by Landmarking in Event History Analysis. *Scandinavian Journal of Statistics*, 34(1), 70–85. https://doi.org/10.1111/j.1467-9469.2006.00529.x
5. Putter, H., & van Houwelingen, H. C. (2021). Landmarking 2.0: Bridging the gap between joint models and landmarking. arXiv:2103.16252
6. Baryannis, G., Dani, S., & Antoniou, G. (2019). Predicting supply chain risks using machine learning: The trade-off between performance and interpretability. *Future Generation Computer Systems*, 101, 993–1004. https://doi.org/10.1016/j.future.2019.07.059
7. Fisher, M. L., Gallino, S., & Xu, J. J. (2019). The Value of Rapid Delivery in Omnichannel Retailing. *Journal of Marketing Research*, 56(5), 732–748.
8. Oblander, S., & Jerath, K. (2025). The Nonlinear Impact of Promised Delivery Time on Online Purchasing. *Manufacturing & Service Operations Management*. https://doi.org/10.1287/msom.2024.1335
9. Cui, R., Lu, Z., Sun, T., & Golden, J. M. (2024). Sooner or Later? Promising Delivery Speed in Online Retail. *Manufacturing & Service Operations Management*, 26(1), 233–251. https://doi.org/10.1287/msom.2021.0174
10. Deshpande, V., & Pendem, P. K. (2023). Logistics Performance, Ratings, and Its Impact on Customer Purchasing Behavior and Sales in E-commerce Platforms. *Manufacturing & Service Operations Management*, 25(3), 827–845.
11. Ravula, P. (2022). Impact of delivery performance on online review ratings: the role of temporal distance of ratings. *Journal of Marketing Analytics*, 11(2), 149–159. (PMC9115748)
12. Rao, S., Griffis, S. E., & Goldsby, T. J. (2011). Failure to deliver? Linking online order fulfillment glitches with future purchase behavior. *Journal of Operations Management*, 29(7–8), 692–703.
13. Ho, T. H., & Zheng, Y.-S. (2004). Setting customer expectation in service delivery: An integrated marketing-operations perspective. *Management Science*, 50(4), 479–488. https://doi.org/10.1287/mnsc.1040.0170
14. Feng, J., Gossmann, A., Sahiner, B., & Pirracchio, R. (2022). Bayesian logistic regression for online recalibration and revision of risk prediction models with performance guarantees. *JAMIA*, 29(5), 841–852. https://doi.org/10.1093/jamia/ocab280
15. Carvalho, C. M., Polson, N. G., & Scott, J. G. (2010). The horseshoe estimator for sparse signals. *Biometrika*, 97(2), 465–480. https://doi.org/10.1093/biomet/asq017
16. Biswas, P., & Kalbfleisch, J. D. (2008). A risk-adjusted CUSUM in continuous time based on the Cox model. *Statistics in Medicine*, 27(17), 3382–3406. https://doi.org/10.1002/sim.3296
17. Gamerman, D. (1991). Dynamic Bayesian models for survival data. *Journal of the Royal Statistical Society Series C*, 40(1), 63–79.
18. Cui, R., Li, M., & Li, Q. (2020). Value of high-quality logistics: Evidence from a clash between SF Express and Alibaba. *Management Science*, 66(9), 3879–3902. https://doi.org/10.1287/mnsc.2019.3411
19. Cabral, L., & Hortaçsu, A. (2010). The dynamics of seller reputation: Evidence from eBay. *Journal of Industrial Economics*, 58(1), 54–78. https://doi.org/10.1111/j.1467-6451.2010.00405.x
20. Nosko, C., & Tadelis, S. (2015). The limits of reputation in platform markets: An empirical analysis and field experiment. NBER Working Paper 20830. https://doi.org/10.3386/w20830 (published in *Quantitative Marketing and Economics*, 24(1), 2026)
21. Tapia, J., Fariña, P., Urbina, I., & Dujovne, D. (2024). Examining the retail delivery choice behavior in a technology-aware market. *JTAER*, 19(2), 1392–1410. https://doi.org/10.3390/jtaer19020070
22. Gartner (2024). Benchmarks to Assess Your Customer Service Costs. https://www.gartner.com/en/documents/5164231
23. Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting deep learning models for tabular data. *NeurIPS 2021*. https://arxiv.org/abs/2106.11959 (FT-Transformer 비교, 보고서 §2.3b)
24. Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS 2022 Datasets and Benchmarks Track*. https://arxiv.org/abs/2207.08815 (보고서 §2.3b)
25. Li, J. (2026). When does machine learning beat value sorting? A three-dataset diagnostic of exposure-weighted shipment prioritization. arXiv:2607.18573 (보고서 §4.1b)
26. Ascarza, E. (2018). Retention futility: Targeting high-risk customers might be ineffective. *Journal of Marketing Research*, 55(1), 80–98. (찾는 효율 vs 막는 효율, §4.3)
27. Bojinov, I., Simchi-Levi, D., & Zhao, J. (2023). Design and analysis of switchback experiments. *Management Science*, 69(7), 3759–3777. (A/B 설계, §4.3)
28. Holtz, D., Lobel, F., Lobel, R., Liskovich, I., & Aral, S. (2025). Reducing interference bias in online marketplace experiments using cluster randomization. *Management Science*, 71(1), 390–406. (A/B 설계, §4.3)
29. Haider, H., Hoehn, B., Davis, S., & Greiner, R. (2020). Effective ways to build and evaluate individual survival distributions. *Journal of Machine Learning Research*, 21(85), 1–63. (D-Calibration, §2.3c)
30. Cinelli, C., & Hazlett, C. (2020). Making sense of sensitivity: Extending omitted variable bias. *Journal of the Royal Statistical Society: Series B*, 82(1), 39–67. (관측 변수 벤치마크, §1.1b)
31. Angelopoulos, A. N., Candès, E. J., & Tibshirani, R. J. (2023). Conformal PID control for time series prediction. *NeurIPS 2023*. (약속 엔진 제어 확장, §5.5)
32. Zaffran, M., Féron, O., Goude, Y., Josse, J., & Dieuleveut, A. (2022). Adaptive conformal predictions for time series. *ICML 2022*, PMLR 162. (AgACI, §5.5)
33. Craig, E., Zhong, C., & Tibshirani, R. (2021). Survival stacking: Casting survival analysis as a classification problem. arXiv:2107.13480 (§2.10b)
34. Howard, S. R., Ramdas, A., McAuliffe, J., & Sekhon, J. (2021). Time-uniform, nonparametric, nonasymptotic confidence sequences. *Annals of Statistics*, 49(2), 1055–1080. (순차 감시, §4.8)
