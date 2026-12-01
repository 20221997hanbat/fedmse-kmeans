# FedMSE-KMeans: 비균질 IoT 환경에서의 연합 이상탐지를 위한 다중 중심점 기반 FedMSE 확장 기법

> **Multi-Centroid Extension of FedMSE Using K-Means Clustering for Federated Anomaly Detection in Non-IID IoT Environments**
>
> 한밭대학교 컴퓨터공학과 사물인터넷(IoT) 프로젝트

---

## 1. 프로젝트 개요 및 선정 논문

### 연구 주제

연합학습 기반 IoT 침입 탐지(FL-IDS) 프레임워크인 **FedMSE**는 정상 트래픽만으로 학습하는 Shrink Autoencoder(SAE)와 잠재 공간 단일 중심점($K=1$) 판별기를 결합해 경량 비지도 탐지를 구현합니다. 그러나 실제 비균질(Non-IID) IoT 네트워크에서는 정상 트래픽이 복수의 하위 군집(Multi-modal Distribution)을 형성하므로, 단일 원점 거리 기준만으로는 탐지 정확도(ROC-AUC) 저하와 오탐률(FPR) 상승이 발생합니다.

본 프로젝트는 **기존 FedMSE의 학습 알고리즘과 연합 집계(`mse_avg`) 통신 프로토콜을 일절 변경하지 않으면서**, 클라이언트 로컬 판별기만 **K-Means++ 다중 중심점 기반 최단 유클리드 거리 측정**으로 확장하여 추가 통신 비용 0과 초경량 추론 지연($< 0.5\%$)으로 탐지 성능과 안정성을 동시에 개선하는 기법을 구현·검증합니다.

### 선정 논문 및 원본 저장소

* **서베이 논문 (배경 및 문제 정의):**
  J. L. Hernandez-Ramos et al., *"Intrusion Detection Based on Federated Learning: A Systematic Review,"* ACM Computing Surveys, vol. 57, no. 12, Art. no. 309, pp. 1–65, Jul. 2025.
  DOI: [10.1145/3731596](https://doi.org/10.1145/3731596)

* **핵심 구현 논문 (기준선 모델):**
  V. T. Nguyen and R. Beuran, *"FedMSE: Semi-supervised federated learning approach for IoT network intrusion detection,"* Computers & Security, vol. 151, Art. no. 104337, Apr. 2025.
  DOI: [10.1016/j.cose.2025.104337](https://doi.org/10.1016/j.cose.2025.104337)

* **원본 저장소 (Original Repository):**
  <https://github.com/dino-chiio/fedmse>
  *(원본 저작자의 기존 문서는 [`README_org.md`](./README_org.md)에 백업되어 있습니다.)*

---

## 2. 실행 방법 (환경 · 데이터 · 명령어)

### 2.1 검증된 실행 환경 (Tested Environment)

> 아래 사양은 본 연구의 실험 수치 및 지연시간(ms)을 측정한 기준 환경이며, 일반 GPU/CPU 환경에서도 정상 구동됩니다.

| 항목 | 사양 / 버전 |
| :--- | :--- |
| **CPU** | Intel Core i9-14900K |
| **RAM** | 64GB DDR5 |
| **GPU** | NVIDIA GeForce RTX 5070 Ti |
| **Python** | Python 3.14.6 (또는 3.10+ 권장) |
| **Deep Learning** | PyTorch 2.11.0 (CUDA 지원 버전) |
| **주요 라이브러리** | `scikit-learn`, `numpy`, `pandas`, `scipy`, `matplotlib` |

```bash
# 1. 저장소 클론
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_NAME>

# 2. 가상환경 생성 및 활성화 (예시: venv)
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# 3. 필수 패키지 설치
pip install -r requirements.txt
```

### 2.2 데이터셋 준비 (N-BaIoT)

본 실험은 IoT 봇넷 침입 탐지 벤치마크인 **N-BaIoT** 데이터셋을 사용합니다.

* **출처:** Y. Meidan et al., *"N-BaIoT—Network-Based Detection of IoT Botnet Attacks Using Deep Autoencoders,"* IEEE Pervasive Computing, 2018. ([UCI N-BaIoT Dataset](https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot))
* 원본 저장소([`README_org.md`](./README_org.md))의 데이터 전처리 안내에 따라 N-BaIoT CSV 파일을 지정된 데이터 디렉터리에 배치합니다.

### 2.3 실험 실행 명령어

> **참고:** 아래 실행 명령어의 스크립트 경로 및 인자명은 로컬 프로젝트 구조에 맞게 확인 후 실행하세요.

```bash
# 1. 기존 FedMSE (K=1) 기준선 및 K=1~15 다중 중심점 통합 평가 실행 (4개 시나리오 x 5회 반복)
# 시나리오: Non-IID 10, IID 10, IID 50, Non-IID 50
python run_experiments.py \
  --scenarios noniid_10 iid_10 iid_50 noniid_50 \
  --k_min 1 --k_max 15 \
  --runs 5 \
  --data_seed 1234 \
  --kmeans_seed 42

# 2. 통계 검정(Paired t-test / Wilcoxon) 및 논문용 시각화 그래프(Fig. 1~5) 생성
python analyze_and_plot.py --results_dir results/
```

#### 주요 하이퍼파라미터 설정

* **Federated Learning:** 라운드당 참여율 `0.5`, 최대 라운드 `20` (Early Stopping), 집계 방식 `mse_avg`
* **Local SAE Training:** Local Epochs `100`, Batch Size `12`, Learning Rate `1e-5`, Shrinkage $\lambda = 10.0$
* **K-Means Detector:** $K \in \{1, 2, \dots, 15\}$, 초기화 `K-Means++`, `n_init = 10`

---

## 3. 수행 내역 (직접 구동 · 수정 · 확장)

### 3.1 기존 코드 직접 구동 및 검증

* 원본 `dino-chiio/fedmse` 파이프라인을 최신 PyTorch/CUDA 환경에 맞게 구축하고, N-BaIoT 4개 시나리오(10·50클라이언트 $\times$ IID/Non-IID)에서 5회 독립 반복 실험을 수행하여 기준선($K=1$) 성능을 재현했습니다.
* 기존 단일 중심점($K=1$) 판별기에서 취약 클라이언트의 성능 저하와 높은 오탐률(FPR@TPR95)이 발생하는 구조적 한계를 정량적으로 확인했습니다.

### 3.2 핵심 수정 및 확장 내역

1. **학습·통신과 로컬 판별기의 완전 분리 설계**
   * 전역 SAE 구조, 수축 손실함수, 로컬 학습 및 `mse_avg` 서버 집계 프로토콜을 수정하지 않아 **추가 통신 오버헤드 0**을 보장합니다.
2. **K-Means++ 다중 중심점 기반 이상 점수 판별기 구현**
   * 전역 인코더로 추출한 정상 학습 잠재 벡터에 Z-score 표준화를 적용한 뒤, K-Means++(`n_init=10`)로 다중 중심점을 학습하고 테스트 샘플과의 **최단 유클리드 거리**를 이상 점수로 산출합니다.
   * 극단적 Non-IID 소표본 노드의 빈 군집 예외를 방지하기 위해 유효 군집 수를 $K_{\text{eff}} = \min(K, \max(1, N_{\text{unique}}))$로 자동 제한하며, $K_{\text{eff}} = 1$일 때 기존 FedMSE($K=1$)와 수학적으로 완전히 동일하게 환원되도록 설계했습니다.
3. **다각도 정량·정성 평가 파이프라인 구축**
   * $K = 1 \sim 15$ 전 구간 민감도 분석 및 **과분할(Over-partitioning) 붕괴 구간($K \ge 8 \sim 12$)** 규명
   * 테스트 라벨 없이 정상 학습 잠재 공간만으로 산출하는 비지도 군집 품질 지표(**WCSS, Silhouette Score**) 연동
   * 클라이언트 단위 및 실행 단위 대응표본 통계 검정(**Paired t-test, Wilcoxon Signed-Rank Test**) 자동화
   * 대표 클라이언트(고성능 유지, 최대 회복, 분포 이동 한계 사례) **잠재 공간 PCA 확대 시각화** 및 **SAE 인코딩 vs. 중심점 거리 계산 추론 지연시간 분리 측정**

---

## 4. 주요 실험 결과 요약

N-BaIoT 4개 시나리오(5회 독립 반복)에서 보수적 고정 기본값 $K=3$을 적용한 결과, 별도 튜닝 없이도 모든 환경에서 통계적으로 유의미한 성능 향상($p < 0.05$)과 오탐률 절감을 달성했습니다.

| 시나리오 | Baseline ($K=1$) AUC (FPR@TPR95) | Proposed ($K=3$) AUC (FPR@TPR95) | $K=3$ FPR 상대 절감 | $K=3$ Paired t-test $p$ (Client / Run) | 시나리오 최적 $K^*$ AUC | 과분할 진입 구간 |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **Non-IID (10 Clients)** | 0.9695 $\pm$ 0.0126 (9.28%) | **0.9767** $\pm$ **0.0099** (7.10%) | **-23.6%** | 5.02e-05 / 0.0179 | $K^*=3$: 0.9767 | $K \ge 8$ (역전 $K \ge 11$) |
| **IID (10 Clients)** | 0.9930 $\pm$ 0.0023 (2.43%) | **0.9955** $\pm$ **0.0010** (1.56%) | **-35.7%** | 1.04e-04 / 0.0266 | $K^*=2$: 0.9956 | $K \ge 7$ (역전 $K \ge 11$) |
| **IID (50 Clients)** | 0.9828 $\pm$ 0.0035 (5.86%) | **0.9873** $\pm$ **0.0029** (4.27%) | **-27.2%** | 6.06e-34 / 0.0013 | $K^*=8$: 0.9887 | $K \ge 12$ (최하위 역전) |
| **Non-IID (50 Clients)** | 0.9829 $\pm$ 0.0064 (4.35%) | **0.9854** $\pm$ **0.0050** (3.52%) | **-19.0%** | 5.82e-06 / 0.0202 | $K^*=5$: 0.9860 | $K \ge 8$ (역전 $K = 12$) |

* **탐지 성능 및 안정성:** 4개 환경 평균 **ROC-AUC +0.41%p**, **FPR@TPR95 상대적 26.4% 절감**, **5회 실행 간 표준편차 28.8% 감소** (최적 $K^*$ 대비 평균 88.0% 개선 폭 확보)
* **초경량 오버헤드:** 추가 통신 비용 **0**, 중심점 거리 계산 추론 지연 **$K=3$ 기준 0.37~0.62 ms** (전체 추론 시간의 0.26~0.44%), $K=15$에서도 1.0 ms 미만(0.48~0.90 ms) 유지

---

## 5. 참고 및 라이선스

* 본 저장소는 원본 [FedMSE](https://github.com/dino-chiio/fedmse) 구현체를 기반으로 확장되었으며, 원본 라이선스 및 안내 사항은 [`README_org.md`](./README_org.md)를 참고해 주세요.