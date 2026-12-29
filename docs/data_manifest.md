# 원자료 목록과 SHA-256 (후속 연구)

원자료는 라이선스·용량 때문에 저장소에 넣지 않는다. 아래 파일을 받아 `data/external/<폴더>/` 에 두고
`sha256sum -c` 로 대조한다(Windows: `certutil -hashfile <파일> SHA256`). 크기는 바이트.

| 폴더 | 출처 | 받은 곳 |
|---|---|---|
| olist | Brazilian E-Commerce Public Dataset by Olist (CC BY-NC-SA 4.0) | Kaggle `olistbr/brazilian-ecommerce` |
| boston311 | Analyze Boston, 311 Service Requests (PDDL), 연도별 rvsd3 CSV 2018~2022 | data.boston.gov |
| meituan | Meituan, INFORMS TSL Data-Driven Research Challenge (CC BY-NC 4.0). "This research was supported by data provided by Meituan." | github.com/meituan/meituan_informs_data |
| lade | Cainiao LaDe-P pickup, 5개 도시 parquet (Wu et al., 2024) | Hugging Face `Cainiao-AI/LaDe-P` |

```
sha256                                                            bytes      file
983a422239e1712ded753b3bf9ecf47dc73f144d306029dcfa99e70a226883d2  9033957  olist/olist_customers_dataset.csv
b514f6fc991b9566aeba02aa5d67e2c3630f034b60a0e05aa0d082a3b66d88d6  61273883  olist/olist_geolocation_dataset.csv
0bc4d068c4fe38cbb01bd90e8746e3c613fe7b4baef75fab7b0e329701c3e279  15438671  olist/olist_order_items_dataset.csv
4f713964f2815dbbaa40b9488268c55aac3627bfce5aa96cf58d1f3616de3cc0  5777138  olist/olist_order_payments_dataset.csv
012b61c7593e34f51fa614efdf802b9c7056ce6aae5307ddb93236e7cfc797d7  14451670  olist/olist_order_reviews_dataset.csv
8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf  17654914  olist/olist_orders_dataset.csv
3e6569628a17fbc75fd206ee357b59e20364b9afa90f5b6cd5b4d624c58aa9cc  2379446  olist/olist_products_dataset.csv
1f643d2b950373b85735e7794b20986f528d7a000432e7c6f9bcbb44d0846a0e  174703  olist/olist_sellers_dataset.csv
a81f0d1f27b27e7293f761bc79e3ce8f348ee39c4b3ed3e49bde38f478586278  2613  olist/product_category_name_translation.csv
255c17263666ef37ef67a4eaf7769dbe21341a7e4fa23743d8cc49487df65961  139050171  boston311/lagan_311_open_data_2018_rvsd3.csv
76ebd634ce3c92a894d951601599c052181b8aebe15e4c49387e292e2e2196ce  135852874  boston311/lagan_311_open_data_2019_rvsd3.csv
739a1c689253087187967ef714586082838f7b2bbb290218a1a9a5a89f9774f8  133750649  boston311/lagan_311_open_data_2020_rvsd3.csv
f22ab1e845dde506c685b8f27c265d9cd4ca276a08d0d116eaef85139777b3c2  156065195  boston311/lagan_311_open_data_2021_rvsd3.csv
391d082b2d6503fc3ba454c0d6c723b862c42df83897879dd8965d01c0cfa160  157972014  boston311/lagan_311_open_data_2022_rvsd3.csv
2aaf370433a6b0f346980493c9f4d145d6feda642d492282eb0b50a0b39fc212  87748263  lade/pickup_cq-00000-of-00001-a172031e5392f9d3.parquet
89be9318ed7a7231cc66155df351e4d01c5c998f5c9b8eb372e691943b9cffdc  147333101  lade/pickup_hz-00000-of-00001-2641abebfe50648a.parquet
043bdc91ff0c5906ac810e6097407226bc2c51da68bda6f40727f57aaf2737f9  20772658  lade/pickup_jl-00000-of-00001-9b430a56a935f284.parquet
b2e52986c9e3f9c9b62bf966cfa54db2034337922a9b6baa2aede12a663179a2  98191560  lade/pickup_sh-00000-of-00001-79fabe8088e723a2.parquet
4c0263b4f33d5c21cc057842d96d18fb893d0bf79356e6cc784edf4c27b07a21  89205786  lade/pickup_yt-00000-of-00001-6d21a4dccd28ee03.parquet
38b51431a12dd7e73deb4fc750b1275067fbc29cfce2c4b4492339738c988ce2  38763754  meituan/all_waybill_info_meituan_0322.csv.zip
```

## Boston 311 2023~2025 (docs/preregistration_boston2023.md 검증용, 분석 전 기록)
사용자가 Analyze Boston(https://data.boston.gov/dataset/311-service-requests)에서 받아 올린 파일. 이 해시를 커밋·push 한 뒤에 분석을 시작한다.

| 파일 | 바이트 | SHA-256 |
|---|---|---|
| lagan_311_open_data_2023_rvsd3.csv | 184129946 | 9f647c5ddb20d161c0f04d56985eae597b367fa8d8e0ccc8ca133f68ed34212b |
| lagan_311_open_data_2024_rvsd3.csv | 182147317 | a3f80f43cc03e00a87fcb26bf2c66bc9ed63dc7ee349b8d3aa803ebac288502d |
| lagan_311_open_data_2025_rvsd3.csv | 159465243 | 9924067503d044b376001f3fa3ddfc8d378f321e5da8c761d47e8a863a957a56 |

## Philly311 Service and Information Requests 2022~2025 (E7 확증 검증)

출처: https://opendataphilly.org/datasets/311-service-and-information-requests/ 연도별 CSV, 2026-12-25 KST 내려받음.
파일 이름은 내려받은 그대로이며 연도는 접수 시각으로 확인했다(적격성 확인, outputs/e7_philly_eligibility.txt).

| 파일 | 접수 연도 | 바이트 | SHA-256 |
|---|---|---|---|
| public_cases_fc-3.csv | 2022 | 132093922 | 147c77b2dec5df024ab054295c52e9c11a824be8b6d0221c72c4dcbd60bce392 |
| public_cases_fc-2.csv | 2023 | 121631870 | 24f2fd58bb788f24c9f488d51c5ed0c48318a1d2caf9dc3ab59c118b75709bbd |
| public_cases_fc-1.csv | 2024 | 126459467 | 953968d50796754fb5a8671baf393bf0d67474b87c601bc0c1dd8d4541c86363 |
| public_cases_fc.csv | 2025 | 119320071 | 13877a9e0f6e2701c6f42e50216b583989fa2fe1f5cde8c7ca85c4bb58296490 |

## Olist 2017 (E9 배송 도메인 확증 검증)

같은 Olist 공개 자료(Kaggle "Brazilian E-Commerce Public Dataset by Olist", CC BY-NC-SA 4.0)의 2017년 구매분. 파일과 SHA-256:

    983a422239e1712ded753b3bf9ecf47dc73f144d306029dcfa99e70a226883d2  olist_customers_dataset.csv
    b514f6fc991b9566aeba02aa5d67e2c3630f034b60a0e05aa0d082a3b66d88d6  olist_geolocation_dataset.csv
    0bc4d068c4fe38cbb01bd90e8746e3c613fe7b4baef75fab7b0e329701c3e279  olist_order_items_dataset.csv
    4f713964f2815dbbaa40b9488268c55aac3627bfce5aa96cf58d1f3616de3cc0  olist_order_payments_dataset.csv
    012b61c7593e34f51fa614efdf802b9c7056ce6aae5307ddb93236e7cfc797d7  olist_order_reviews_dataset.csv
    8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf  olist_orders_dataset.csv
    3e6569628a17fbc75fd206ee357b59e20364b9afa90f5b6cd5b4d624c58aa9cc  olist_products_dataset.csv
    1f643d2b950373b85735e7794b20986f528d7a000432e7c6f9bcbb44d0846a0e  olist_sellers_dataset.csv
    a81f0d1f27b27e7293f761bc79e3ce8f348ee39c4b3ed3e49bde38f478586278  product_category_name_translation.csv

## 워싱턴 DC 311 (등록한 검증, 본문 5.9절)

Open Data DC, 311 City Service Requests in 2023 / 2024 / 2025(CC BY 4.0). `data/external/dc311/`에 둔다. 내려받은 주소는 `docs/preregistration_E23_dc311.md` 2절에 있다. 1,288,164건, 2026-12-26 내려받음.

    412b950addb666ffab6cd0d292395db3028f4fa48e704a2b9a5246587ce6d8f0  All_Service_Requests_-_2023.csv
    003a76d29c0d5370ebd62ffcc9b4c53e5cbe6e8b030fd74aa2e2fc9e8588052d  311_City_Service_Requests_in_2024.csv
    34637f194bb093d6021b6d90332c566b867dcd07c3af4f64f8816d9457739a90  311_City_Service_Requests_in_2025.csv
