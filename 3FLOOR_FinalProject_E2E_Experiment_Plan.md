# Team 3FLOOR — Final Project E2E 실험 계획서 (3일, 1×H100)

**Inside the Denoising Step: Dependency-Aware Fine-Grained Optimization of Flow-Matching VLA Inference**
(π0.5 메인, GR00T N1.7 보조 · LIBERO · openpi PyTorch · 1×H100)

> 이 문서 하나로 환경 구축 → 실험 → 분석 → 발표 스토리까지 끝낼 수 있게 썼다.
> 모든 스크립트 원본은 **Appendix A**에 그대로 들어 있다(같은 내용의 `fgvla_code.zip`도 함께 보냄).
> 코드는 이 문서를 쓰는 동안 CPU에서 작은 랜덤 π0.5 / GR00T DiT로 **동치성 단위 테스트를 통과**했다(실행 방법 §4.3, 로그 Appendix B).
> 실제 체크포인트·GPU·LIBERO 시뮬레이터에서는 아직 돌려 보지 않았다. 그래서 D0에 `tests/check_real.py`로 먼저 검증하도록 순서를 짰다.

---

## 0. 한눈에 보기 (TL;DR)

| 항목 | 내용 |
|---|---|
| 최종 주제 | Flow-matching VLA의 denoising step **내부** 연산을 데이터 의존성으로 분해 → step마다 반복할 필요가 없는 연산은 **정확히(exact)** 제거, 남은 연산은 step 간 **근사 재사용(approximate reuse)** 이 step 수 감소보다 나은지 검증 |
| 제안서와의 대응 | 제안서 Slide 11의 *coarse-grained (step 수 줄이기) vs fine-grained (step 내부 최적화)* 를 그대로 실험 축으로 사용. W1 baseline → W2 redundancy analysis → W3/W4 method → W5 accuracy–latency 비교를 3일로 압축 |
| 메인 모델 | π0.5 LIBERO 체크포인트 (`gs://openpi-assets/checkpoints/pi05_libero`), openpi 공식 PyTorch 구현 |
| 보조 모델 (선택) | GR00T N1.7 LIBERO (`nvidia/GR00T-N1.7-LIBERO`): latency 분석 + exact 최적화만 (closed-loop은 시간이 남을 때) |
| 벤치마크 | LIBERO (Spatial/Object/Goal/10), openpi LIBERO 프로토콜 그대로 |
| 하드웨어 | 1×H100 (Thor 대신). edge 관련성은 ① 대역폭 기준 cost model ② (선택) MIG 1g 슬라이스 edge proxy 로 보완 |
| 이미 계산된 핵심 수치 (분석값, 실측 아님) | π0.5 action expert 1 step의 메모리 트래픽 1.44 GB 중 **33%가 timestep에만 의존**(fp32 adaRMS·time-MLP 가중치), **24%가 prefix K/V를 매 step 다시 이어붙이고 복제하는 데** 쓰인다 → 정확한 제거로 step당 트래픽 **0.44×** (§1.3, `fgvla.static_cost`) |
| 3일 산출물 | ① latency anatomy ② step 수 sweep (diminishing returns 정량화) ③ exact 최적화 X1/X2/X3의 동치성 + latency 이득 ④ layer×sub-layer×step redundancy heatmap ⑤ 근사 재사용 vs step 감소 (offline fidelity + paired closed-loop) ⑥ (선택) GR00T N1.7 일반화, MIG edge proxy |

---

## 1. 프로젝트 디스크립션 (발표용 · 논리 구조)

### 1.1 제목과 한 문장 요약

- **Title (EN):** *Inside the Denoising Step: Dependency-Aware Fine-Grained Optimization of Flow-Matching VLA Inference*
- **One-sentence summary (EN):** We decompose every denoising step of a flow-matching VLA by data dependency, remove exactly the computation that does not depend on the evolving action, and test whether the remaining computation can be reused across steps more efficiently than simply taking fewer steps.
- **한 문장 요약 (KR):** Denoising step 안의 연산을 "무엇에 의존하는가"로 나누면, 상당 부분은 step마다 다시 계산할 이유가 없다. 이 부분은 출력이 바뀌지 않게 제거하고, 남은 부분은 step 간 재사용이 step 수를 줄이는 것보다 나은지 같은 계산 예산에서 비교한다.

**Abstract (EN, 슬라이드/보고서에 그대로 사용 가능):**
Diffusion- and flow-based VLAs such as π0.5 and GR00T generate an action chunk by integrating a learned velocity field over N denoising steps, and their latency is usually attacked at the step level, by reducing N. We argue that this coarse-grained view hides a second source of cost inside each step. Decomposing the action expert by data dependency, every step contains (a) computation that depends only on the timestep, (b) computation that depends only on the observation and is therefore constant across the N steps of one inference, and (c) computation that depends on the evolving action. For π0.5, an analytic cost model shows that classes (a) and (b) account for about 57% of the memory traffic of a step, which is strongly memory-bound at batch size 1. We eliminate (a) and (b) exactly, together with masked prefix tokens that never affect the output, and measure the latency gain on an H100 in eager and compiled execution while verifying output equivalence and closed-loop success on LIBERO. For class (c), we measure cross-step redundancy at the granularity of individual attention and MLP sub-layers and compare sensitivity-guided reuse with uniform, periodic, random and step-reduction baselines at equal compute.

### 1.2 동기: 전제 → 결론 (논리 사슬)

발표에서는 아래 순서를 그대로 말하면 된다. 각 전제마다 근거를 붙였다.

- **P1 (구조).** π0.5와 GR00T는 noise에서 시작해 learned velocity field를 N번 적분(Euler)해서 action chunk를 만든다. 한 step마다 action expert를 한 번 실행한다. 기본값은 π0.5 N=10 (openpi `sample_actions(num_steps=10)`), GR00T N1.7 N=4 (`num_inference_timesteps=4`).
- **P2 (coarse-grained의 한계).** E2E latency는 `L(N) = L_prefix + Σ_k L_step(k)` 로 나뉜다. Step 수를 줄이면 두 번째 항만 줄어든다. 그래서 `L(N) ≥ L_prefix + L_step` 이 하한이고, N이 작아질수록 이득이 줄어든다(Amdahl). LIBERO에서 π0.5는 1 step으로도 성공률이 거의 유지된다는 보고가 있다(LeRobot 포팅 기준 10 NFE 97.1% vs 1 NFE 96.9%, ActionCache 2026). LIBERO에서는 step 감소가 금방 이 하한에 닿는다는 뜻이다. → 제안서 Slide 10의 "Reducing denoising steps alone has diminishing returns on E2E latency"를 **측정으로 확인**하는 것이 RQ2다.
- **P3 (step은 memory-bound).** Batch 1에서 π0.5 action expert 한 step은 약 7.7 GFLOP을 계산하면서 약 1.44 GB를 메모리에서 읽고 쓴다(§1.3 표). Arithmetic intensity가 약 4–5 FLOP/byte인데, ridge point는 H100에서 약 200–300 FLOP/byte, Jetson AGX Thor에서 약 950 FLOP/byte다. 그래서 step latency는 FLOP이 아니라 **이동한 byte 수**가 결정하고, 대역폭이 273 GB/s인 Thor 같은 edge 기기에서 특히 그렇다.
- **P4 (step 안에 정확히 없앨 수 있는 일이 있다).** Step 안의 연산을 입력 의존성으로 나누면 일부는 timestep τ_k에만 의존하고(같은 step index면 항상 같은 값), 일부는 observation o에만 의존한다(한 inference의 N step 동안 같은 값). 이런 연산은 매 step 다시 계산해도 정보가 늘지 않는다. NVIDIA는 GR00T N1.7 Thor 배포용 TensorRT "optimized" 프로파일에 이 원리의 일부(timestep 상수 사전계산, cross-attention K/V 캐싱)를 이미 넣었다. 하지만 π0.5 공식 구현에는 이런 정리가 없고, 얼마나 큰지 체계적으로 측정한 자료도 없다.
- **P5 (남은 부분은 step 간에 천천히 변할 수 있다).** Action에 의존하는 부분도 인접 step 사이 변화가 작을 수 있다. 이것은 DiT feature caching(DeepCache, FORA, PAB 등)과 EfficientVLA의 action-head caching이 기대는 가정이다. 하지만 VLA처럼 step 수가 이미 작을 때(10, 4) 이 가정이 layer/sub-layer 단위에서 성립하는지는 **측정해야 할 질문**이다.
- **결론 C.** (i) step마다 다시 할 필요가 없는 연산을 **정확히** 제거한다. 그러면 모든 N에서 L_step이 줄어들고, step 감소와 곱해져서 효과가 쌓인다. (ii) 남은 연산의 step 간 중복을 측정하고, 같은 계산 예산에서 **근사 재사용(fine)** 과 **step 감소(coarse)** 를 비교한다.

### 1.3 문제 정의 (정확한 수식)

**π0.5 샘플링 (openpi 구현 그대로):**
`x ← ε ~ N(0, I)` 에서 시작해 τ_0 = 1부터 Δ = −1/N 씩(float32 누적) k = 0..N−1 동안
`x ← x + Δ · v_θ(x, τ_k, o)`.
여기서 v_θ는 아래 순서로 계산한다.
- `h ← action_in_proj(x)`
- 18개 layer 각각: `h ← h + g_in(τ) ⊙ Attn(AdaRMS(h; s_in(τ), b_in(τ)), KV_prefix(o))`, 이어서 `h ← h + g_post(τ) ⊙ MLP(AdaRMS(h; s_post(τ), b_post(τ)))`
- `v = action_out_proj(AdaRMS_final(h; s_f(τ), b_f(τ)))`

**의존성 클래스 정의:**

| 클래스 | 의존하는 입력 | π0.5에서 해당 연산 | 정확한 처리 |
|---|---|---|---|
| (a) timestep-only | τ_k | sinusoidal time embedding, time MLP(2 Linear, fp32 8.4 MB), 18×2개 norm + final norm의 adaRMS modulation (s, b, g): **GEMV 37개, fp32 파라미터 116.5M = 466 MB** | N개 τ 값은 배포 내내 고정 → **모델 로드 시 1회** 계산 (X2) |
| (b) observation-only | o | prefix KV(openpi는 이미 1회 계산), attention mask, position id, RoPE, loop 제어용 host sync, **매 step prefix K/V를 `torch.cat`하고 MQA head를 8배 복제하는 작업** | **inference당 1회** 계산, attention은 prefix K/V를 그 자리에서 읽기 (X3) |
| (c) state-dependent | x_k, τ_k, o | 나머지 전부 (각 layer의 q/k/v/o, attention, MLP 등) | 정확히는 못 없앰 → 근사 재사용(R)의 대상 |
| 입력 레벨 | — | LIBERO에서 항상 mask되는 3번째 카메라 슬롯(256 token), prompt padding(200 중 약 175 token), 카메라별로 따로 도는 SigLIP 호출 | 계산 자체를 생략 (X1): prefix 968 → 560 token |

**분석 cost model 결과 (`python -m fgvla.static_cost`, 실제 π0.5 차원으로 계산, 실측 아님):**

| 변형 | prefix 길이 P | core 가중치 | timestep-only 가중치 | attention K/V 트래픽 | step당 총합 | 비율 |
|---|---|---|---|---|---|---|
| reference (openpi) | 968 | 623 MB | 474 MB | 342 MB | **1440 MB** | 1.00 |
| X2 | 968 | 623 | 0 | 342 | 965 | 0.67 |
| X3 | 968 | 623 | 474 | 18 | 1116 | 0.77 |
| X2+X3 | 968 | 623 | 0 | 18 | 641 | 0.45 |
| X1+X2+X3 | 560 | 623 | 0 | 11 | **634** | **0.44** |

| 한 번의 inference | prefix GB | prefix TFLOP | loop GB | loop TFLOP | Roofline 하한 H100 SXM | H100 NVL | Jetson AGX Thor |
|---|---|---|---|---|---|---|---|
| reference N=10 | 6.48 | 4.61 | 14.40 | 0.079 | 9.0 ms | 9.2 ms | 76.5 ms |
| X1+X2+X3 N=10 | 4.81 | 2.69 | 6.34 | 0.071 | 4.6 ms | 4.8 ms | 40.8 ms |
| reference N=1 | 6.48 | 4.61 | 1.44 | 0.008 | 5.1 ms | 5.9 ms | 29.0 ms |
| X1+X2+X3 N=1 | 4.81 | 2.69 | 0.63 | 0.007 | 2.9 ms | 3.4 ms | 19.9 ms |

> **주의 (발표 시 반드시 말할 것):** 위 표의 ms 값은 datasheet 최고 성능을 가정한 **이론 하한**(stage별 max(FLOP/peak, byte/BW)의 합)이지 측정값이 아니다. 실제 latency는 kernel launch, 비효율 kernel 등 때문에 이보다 훨씬 크다. 이 표로 주장할 수 있는 것은 "bandwidth-bound 기기에서는 loop가 하한의 대부분(reference N=10에서 byte 기준 69%)을 차지하고, exact 최적화가 하한을 거의 절반으로 낮춘다"는 **방향**까지다.

**최적화 정의:**
- **X1 (prefix input pruning, exact):** mask된 카메라 제거, prompt padding을 48 token으로 trim, 남은 카메라를 SigLIP 한 번에 batch. mask된 token은 attention weight가 정확히 0이고 position id(`cumsum(pad_mask)`)도 바꾸지 않으므로 출력이 바뀌지 않는다(exact arithmetic 기준). 이 가정이 틀리는 입력(카메라가 mask되지 않았거나 prompt가 48 token 초과)이면 런타임 검사에서 자동으로 pruning을 끈다.
- **X2 (time hoisting, exact):** (a) 클래스를 고정된 N개 timestep에 대해 미리 계산해 둔다(N=10에서 약 4.5 MB). openpi와 같은 연산을 같은 순서로 수행하므로 eager에서 **bit-exact**다.
- **X3 (static hoisting, exact):** (b) 클래스를 inference당 1회 계산한다. attention은 `softmax([q·K_prefixᵀ, q·K_suffixᵀ])`를 그대로 계산하되 prefix K/V를 이어붙이거나 8배 복제하지 않는다. 수학적으로 같고, bf16 반올림 순서만 달라진다(CPU 테스트 상대오차 1e-4).
- **R (approximate cross-step reuse):** 재사용 plan `P ∈ {0,1}^{N×18×2}`. `P[k,l,s]=1`이면 step k, layer l, sub-layer s(0=attention, 1=MLP)에서 branch를 다시 계산하지 않고 그 sub-layer가 마지막으로 계산한 branch 출력을 쓴다. 이때 **현재 step의 gate g(τ_k)를 다시 곱한다**("ungated" 모드). gate는 timestep-only라 X2 덕분에 비용 없이 정확하게 보정할 수 있다.
- **Coarse baseline:** N ∈ {5, 3, 2, 1}.
- **계산 예산 맞추기:** compute fraction ρ = (실제로 계산한 sub-layer 비용) / (N=10에서 전부 계산할 때 비용). attention : MLP 비용 가중치는 bf16 가중치 byte 기준 0.29 : 0.71로 둔다. coarse N은 ρ = N/10 에 해당한다.

### 1.4 Research Questions · Hypotheses · 판정 규칙

| RQ | 가설 | 측정 | 판정 규칙 (사전 고정) |
|---|---|---|---|
| **RQ1 Anatomy:** 시간은 어디에 쓰이는가 (prefix vs loop, eager vs compiled, N=10 vs N=1)? | **H1:** N=10에서 loop가 E2E의 상당 부분을 차지하고, step은 bandwidth-bound이다. | `bench_latency` (eager / `torch.compile max-autotune`), `static_cost` | loop 비중이 두 모드 모두 30% 미만이면 H1 기각. 비중과 per-step ms를 그대로 보고 |
| **RQ2 Coarse 한계:** N을 줄이면 성공률과 latency가 어떻게 변하나? | **H2:** latency는 바닥값 `L_prefix + L_step` 으로 수렴하고(diminishing returns), LIBERO 성공률은 작은 N까지 거의 평평하다. | N ∈ {10,5,2,1} latency + closed-loop LIBERO-10 | `L(N)=a+bN` 선형 적합 후 바닥 비율 `a/(a+10b)` 보고. 각 N에 대해 base 대비 McNemar 검정 |
| **RQ3 Exact fine-grained:** step 중 state-dependent하지 않은 부분은 얼마이고, 없애면 무엇을 얻나? | **H3:** X1+X2+X3는 출력이 동치(bf16 상대차 ≤ 1e-2, 성공률 차이 비유의)이면서 모든 N에서 latency를 줄인다. per-step 이득은 compiled(bandwidth-bound) > eager(launch-bound) 일 것이다. | 동치성: `rel_diff_vs_base_eager`. 성공률: paired LIBERO-10. latency: eager/compiled ablation (X1, X2, X3 각각 + 전부) | 동치: rel diff ≤ 1e-2 이고 McNemar p ≥ 0.05. 이득: median latency 감소율 보고 (3회 반복 p10–p90이 겹치지 않을 때만 "유의미한 감소"라고 말함) |
| **RQ4 Approximate fine-grained:** step 간 중복은 고르지 않은가? sensitivity 기반 재사용이 다른 방법보다 나은가? | **H4a:** 중복은 (layer, sub-layer, step)마다 크게 다르다. **H4b:** 같은 ρ에서 selective의 offline 오차 < uniform/periodic/random. **H4c (열린 질문):** 같은 ρ에서 selective vs coarse 중 어느 쪽이 나은가? | `redundancy` heatmap, `offline_eval` (ODE 기준 오차, gripper flip), paired LIBERO-10 | H4a: heatmap + 변동계수. H4b/H4c: 같은 ρ에서 오차를 비교하고 closed-loop은 McNemar. LIBERO가 포화되면 "둘 다 성공률 유지, fidelity는 X가 우세"로 결론 |

**"Task performance를 유지했다"의 조작적 정의 (사전 고정):** LIBERO-10 400 episode(paired)에서 성공률 점추정 하락 ≤ 2.0 pp **그리고** McNemar exact p ≥ 0.05. 단, n=400에서 2 pp 차이를 검출하는 검정력은 낮다. 그래서 Wilson 95% CI를 항상 함께 보고하고, 발표에서도 "비열등성을 증명했다"고 말하지 않는다.

### 1.5 기여와 위치 (정직하게)

- **새롭지 않은 것 (반드시 인용):** DiT feature caching (DeepCache, FORA, Δ-DiT, PAB, TeaCache, Learning-to-Cache), VLA action-head 캐싱(EfficientVLA: CogACT의 attention/MLP feature 주기적 재사용), Diffusion Policy용 BAC, step 감소와 distillation, VLA-Cache(prefix token 재사용), ActionCache(이전 action으로 warm-start), NVIDIA GR00T N1.7 Thor "optimized" 프로파일(cross-K/V caching + timestep modulation 상수 + CUDA graph).
- **이번 프로젝트의 기여 (수업 프로젝트 규모):**
  1. Flow-matching VLA step의 **의존성 클래스별 cost 회계**: π0.5에서 step 메모리 트래픽의 약 57%가 state-dependent가 아니라는 분석 결과를 실제 하드웨어 측정으로 확인한다.
  2. openpi π0.5 PyTorch에 대한 **exact 구현**(X1–X3)과 동치성 테스트.
  3. 근사 fine-grained 재사용 vs coarse step 감소를 **같은 계산 예산**에서, paired 통계로 LIBERO에서 비교.
  4. (선택) 같은 회계를 GR00T N1.7에 적용 (NVIDIA가 TensorRT로 하드코딩한 최적화를 의존성 프레임으로 설명).

### 1.6 제안서 대비 변경점 (최종 발표에서 명시할 것)

| 제안서 | 이번 실험 | 이유와 보완 |
|---|---|---|
| HW: Jetson AGX Thor | 1×H100 | 지금 쓸 수 있는 장비. ① Thor 스펙(273 GB/s) 기준 roofline 하한 표(§1.3), ② (선택) H100 MIG 1g 슬라이스(SM 1/7, 메모리 대역폭 약 1/8)를 bandwidth-limited proxy로 측정, ③ NVIDIA가 공개한 GR00T N1.7 Thor 수치 인용 |
| Target: π0.5 + GR00T N1.7 | π0.5 전체 + GR00T N1.7은 latency와 exact 최적화 | GR00T는 별도 환경(py3.12, transformers 4.57)과 gated 모델 접근이 필요해서 3일 위험도가 높음 → Track B로 분리 |
| 6주 일정 | 3일 압축 | W1→D0/D1, W2→D1, W3/W4→(코드 준비 완료), W5→D1–D2, W6→D3 |

### 1.7 결과물 → 발표 슬라이드 매핑

| 슬라이드 | 내용 | 생성 위치 |
|---|---|---|
| S1 | 문제 재정의: `L(N) = L_prefix + N·L_step`, coarse vs fine 그림 | 직접 작성 |
| S2 | **Latency anatomy**: prefix vs loop, eager vs compiled, N=10 vs N=1 (stacked bar) | `results/summary_{eager,compiled}/latency_anatomy.png` |
| S3 | **Coarse sweep**: N별 성공률(CI) + latency 바닥 | `summary.md` 표 + `pareto_latency_success.png` |
| S4 | **Step 내부 의존성 분해**: (a)/(b)/(c) 그림 + §1.3 byte 표 | `results/static_cost.json` |
| S5 | **Exact 결과**: X1/X2/X3 ablation 표 (eager/compiled), 동치성(rel diff), paired 성공률 | `results/summary_{eager,compiled}/summary.md` |
| S6 | **Redundancy heatmap** (attention / MLP × step × layer) | `results/redundancy/heatmap_*.png` |
| S7 | **Fidelity vs compute**: coarse / periodic / uniform / selective / random | `results/summary_eager/fidelity_vs_compute.png` |
| S8 | **Closed-loop 비교표 + Pareto** (latency vs success) | `summary.md` paired 표 + `results/summary_compiled/pareto_latency_success.png` |
| S9 | (선택) GR00T N1.7 anatomy + exact, MIG edge proxy | `results/gr00t_latency_*.csv`, `results/latency_mig.csv` |
| S10 | 결론 · 한계 · 향후 연구 (Thor 실측, TensorRT, fused kernel) | 직접 작성 |

---

## 2. 실험 설계 상세

### 2.1 고정 설정

| 항목 | 값 |
|---|---|
| 체크포인트 | `gs://openpi-assets/checkpoints/pi05_libero` (openpi 학습 30k step) → PyTorch로 변환 |
| 모델 설정 | `pi05_libero`: action_horizon 10, action_dim 32, max_token_len 200, N=10, 카메라 슬롯 3개(base, left wrist, right wrist는 항상 mask), `discrete_state_input=False` |
| 정밀도 | openpi 기본값: 가중치 bf16, norm과 adaRMS dense와 time MLP는 fp32. TF32 matmul (`set_float32_matmul_precision("high")`) |
| LIBERO 프로토콜 | openpi `examples/libero/main.py`와 같음: 224 resize-with-pad, 180° 회전, 5 step마다 replan, settle 10 step, env seed 7, max steps 220/280/300/520 (spatial/object/goal/10) |
| 의도적 차이 (2개) | ① 매 episode 시작마다 `np.random.seed(7)` (LIBERO의 `env.seed`가 내부적으로 하는 일과 같음) → 병렬 분할과 무관하게 episode 결과가 재현됨. ② 매 query마다 결정적 `noise_seed` → 설정 간 **paired** 비교 가능 |
| 평가 init state | 0–39 (task당 40개). 40–49는 calibration용으로 따로 둠 (§2.4) |
| Closed-loop 실행 모드 | 서버는 eager (설정 간 수치 계열을 통일). latency는 별도 격리 측정 |
| SW | openpi (main, 2026-08 커밋 기준), torch 2.7.1, transformers 4.53.2 (openpi 패치 적용), Python 3.11 (서버) / 3.8 (LIBERO 클라이언트) |

### 2.2 지표 정의

- **E2E model latency:** 전처리가 끝나 GPU에 올라간 입력(이미지, token, noise)으로 `sample_actions` 1회를 CUDA event로 잰 시간. batch 1. host 변환, 네트워크, 시뮬레이터는 제외한다.
- **Prefix latency / Loop latency / per-step:** prefix = `encode_prefix`(SigLIP + PaliGemma KV 생성). loop = 같은 prefix를 캐시해 두고 `sample_from_prefix`만 잰 시간. per-step = loop / N. (`base`는 openpi에 loop만 따로 돌리는 진입점이 없으므로, bit-exact 재구현(`replica`)으로 loop를 잰다.)
- **측정 프로토콜:** 기록해 둔 실제 LIBERO observation 16개를 순환, warm-up 10회, 3회 반복 × 50회를 설정 간 interleave해서 측정, median / p10 / p90. 모드: eager, `torch.compile(mode="max-autotune", dynamic=False)` (openpi 기본 compile 모드와 같음).
- **측정 위생:** LIBERO 평가나 다른 GPU 작업과 **절대 동시에 재지 않는다**. 가능하면 `sudo nvidia-smi -lgc <max>,<max>`로 clock을 고정하고, 고정하지 못했으면 그 사실을 보고서에 적는다.
- **Success rate:** episode가 max step 안에 `done`이 되면 성공. Wilson 95% CI.
- **Paired 비교:** 같은 (suite, task, init state, noise seed). McNemar exact 양측 검정. b = base만 성공, c = 설정만 성공.
- **Offline fidelity:** 실행되는 앞 5 action × 7 dim(정규화 공간)의 상대 L2 오차. 기준은 ① ODE reference (N=50, 같은 noise) ② N=10 baseline. gripper 부호 flip 비율도 함께 본다.
- **수치 동치성:** 같은 입력과 같은 noise로 eager base 대비 상대차.
- **분석 cost:** 클래스별 byte / FLOP (§1.3).

### 2.3 설정 매트릭스

| 이름 (스크립트 기준) | N | X1 | X2 | X3 | 재사용 plan | latency | offline | LIBERO-10 | 4개 suite 전체 |
|---|---|---|---|---|---|---|---|---|---|
| `base` (openpi 원본) | 10 | | | | | ✓ | (ref) | ✓ | ✓ |
| `replica` (bit-exact 재구현) | 10 | | | | | ✓ (eager) | | | |
| `x1`, `x2`, `x3` | 10 | 각각 | | | | ✓ | | | |
| `exact_all` = `x1x2x3` | 10 | ✓ | ✓ | ✓ | | ✓ | ✓ | ✓ | ✓ |
| `seedctl` (base, noise offset 7) | 10 | | | | | | | ✓ | |
| `base:N=k` | 5, 2, 1 | | | | | ✓ | | | |
| `coarse_Nk` = `x1x2x3:N=k` | 5, (3), 2, 1 | ✓ | ✓ | ✓ | | ✓ | ✓ | ✓ | best 1개 |
| `per_r2` (EfficientVLA식 주기적, ρ=0.5) | 10 | ✓ | ✓ | ✓ | periodic r=2 | ✓ | ✓ | ✓ | |
| `sel50`, `sel30` (ours) | 10 | ✓ | ✓ | ✓ | selective ρ≈0.5 / 0.3 | ✓ | ✓ | ✓ | best 1개 |
| `uni30`, `rnd30` (통제군) | 10 | ✓ | ✓ | ✓ | uniform / random ρ≈0.3 | ✓ | ✓ | (선택) | |

### 2.4 데이터 분할 (누수 방지)

| 용도 | init state | 비고 |
|---|---|---|
| Closed-loop 평가 | 0–39 | 모든 설정이 같은 init state와 같은 noise seed를 씀 (paired) |
| Calibration run (base, observation 기록) | 40–49 | setup 검증도 겸함 (성공률이 공개치 근처인지 확인) |
| ├ redundancy / sensitivity / plan 선택 | 40, 42, 44, 46, 48 | `--split calib` (짝수 episode) |
| └ offline fidelity 평가 | 41, 43, 45, 47, 49 | `--split heldout` (홀수 episode). plan 선택에 쓰지 않은 데이터 |

### 2.5 타당성 위협과 대응

| 위협 | 대응 |
|---|---|
| LIBERO 포화 (π0.5 약 97%) → 작은 차이 검출 불가 | 더 민감한 offline fidelity를 병행. 가장 어려운 LIBERO-10을 메인으로. CI를 항상 보고 |
| Closed-loop 카오스: 아주 작은 수치 차이도 궤적을 바꿈 | `seedctl`(같은 모델, noise만 다름)로 내재 변동 크기를 측정해 기준선으로 씀 |
| H100 ≠ Thor | roofline 하한은 "방향"만 주장. MIG proxy는 선택. NVIDIA의 Thor 실측치 인용 |
| compile 모드나 clock 차이 | 모든 설정을 같은 모드와 같은 프로세스에서 interleave 측정, 3회 반복 |
| plan 선택이 평가 데이터에 과적합 | plan 선택(init state 40–49 중 짝수), offline 평가(40–49 중 홀수), closed-loop 평가(0–39)를 서로 분리 |
| GPU 공유로 latency 오염 | latency는 GPU 전용 시간대에만 측정 (§3 GPU 스케줄) |

---

## 3. 3일 일정 (3인 분업 · GPU 스케줄)

**역할:** **A = 인프라 / 평가** (환경, LIBERO 큐, 모니터링), **B = 시스템 / latency** (static cost, bench, exact 검증, MIG, GR00T), **C = 분석 / 방법** (redundancy, plan, offline, 그림, 발표 스토리).

**처리량 가정:** 서버 4개 + 시뮬레이터 worker 8개 기준 약 1,000–1,500 episode/시간 (CPU 코어 수에 크게 좌우됨). **D0 calibration run에서 실제 처리량을 재고 아래 규칙으로 조정한다.**
- 처리량 < 600 ep/h → LIBERO-10 평가를 init state 0–19(200 episode/설정)로 줄이고 Phase D 생략.
- 처리량 > 2,000 ep/h → Phase C에서 sel50도 나머지 3개 suite(spatial/object/goal)로 확장.

| 시간 | GPU 사용 (한 번에 하나) | A | B | C | 마일스톤 / Go-No-Go |
|---|---|---|---|---|---|
| **D0 저녁 (3–4 h)** | 체크포인트 변환 → `check_real.py` → calibration run(약 400 episode, 30–60분) | §4.1–4.2 환경, LIBERO EGL 확인 | §4.3 테스트, `static_cost` | GR00T용 HF gated 접근 신청, 문서와 스토리 숙지 | **M0:** check_real 전부 OK + calibration 성공률이 약 95% 이상 (아니면 §6) |
| **D1 오전** | **[GPU 전용] latency 2a** (eager 전체 + compiled 핵심, 약 1.5–2 h) | 평가 큐 준비 | bench 실행 / 감시 | `redundancy` 준비 | **M1:** latency 표 초안 |
| **D1 점심** | `redundancy` (약 20–40분) → `offline_eval` (약 20–40분) | | | `schedules`, offline 결과 해석 | **M2:** plan 확정 (sel50/sel30이 ρ 목표에 도달했는지) |
| **D1 오후–밤** | **Phase A** (5개 설정 × 400 ep) → **Phase B** (4개 설정) | 큐 실행 / 감시, 실패 unit 재시도 | static / latency 그림 | heatmap, fidelity 그림 | **M3:** LIBERO-10 9개 설정 완료 |
| **D2 새벽–오전** | **Phase C** (4개 설정 × 3 suite × 400 ep, 4–6 h) | 감시 | | 중간 summary | **M4:** 전체 suite 확인 |
| **D2 오후** | **[GPU 전용] latency 2b** (plan 설정, compiled) → (선택) GR00T bench → (선택) Phase D | analyze 실행 | latency 2b, GR00T | 슬라이드 초안 | **M5:** 모든 표와 그림 생성 |
| **D2 밤** | (선택) MIG edge proxy (sudo 필요, GPU를 아무도 안 쓸 때) | | MIG | | |
| **D3** | 누락분 재실행 버퍼 | 결과 검증 (§5 체크리스트) | 수치 재확인 | 발표 리허설 | **M6:** 발표 |

**Track B (GR00T) 진입 조건:** D2 정오까지 M3이 완료됐을 때만 시작한다. 아니면 슬라이드에 "NVIDIA가 이미 같은 원리(cross-K/V + timestep 상수)를 TensorRT로 적용함"을 인용하는 것으로 대신한다.


---

## 4. Runbook (복붙 실행 순서)

> 표기: `$OPENPI` = openpi clone, `$FGVLA` = 이 프로젝트, `$CKPT` = 변환된 π0.5 PyTorch 체크포인트, `$LIBERO_PY` = LIBERO 클라이언트 venv의 python. 모두 `scripts/env.sh`에서 설정한다.

### 4.0 머신 확인 (A, 5분)

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv   # H100 NVL(94GB, 3.9TB/s)인지 SXM(80GB, 3.35TB/s)인지, 또는 GH200(96GB)인지 기록
uname -m          # x86_64 가 아니면(aarch64 = GH200) §6의 aarch64 항목 참고
nproc; free -g; df -h ~                                   # 디스크 여유 60GB 이상 권장 (체크포인트 JAX+PyTorch 약 25GB + 기록)
ls /usr/share/glvnd/egl_vendor.d/                          # 10_nvidia.json 이 있어야 MuJoCo EGL 렌더링 가능
```

- worker 수 `W`는 대략 `min(nproc/2, 12)`, 서버 수 `S`는 4로 시작한다. eager π0.5 서버 1개는 GPU 메모리 약 8–9 GB를 쓴다.

### 4.1 openpi 서버 환경 + 체크포인트 (A, 40–90분, 대부분 다운로드)

```bash
cd ~
git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git
cd openpi
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
export UV_LINK_MODE=copy          # transformers 패치가 uv 전역 캐시를 오염시키지 않도록 (openpi README 경고 참조)
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
uv pip show transformers | grep Version          # 반드시 4.53.2
cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
uv pip install matplotlib

# π0.5 LIBERO 체크포인트 다운로드 (JAX). JAX가 GPU 메모리를 선점하지 않도록 CPU로 고정
export OPENPI_DATA_HOME=~/.cache/openpi
JAX_PLATFORMS=cpu uv run python -c "from openpi.shared import download; print(download.maybe_download('gs://openpi-assets/checkpoints/pi05_libero'))"

# JAX -> PyTorch 변환 (CPU RAM 약 30GB 필요)
JAX_PLATFORMS=cpu uv run examples/convert_jax_model_to_pytorch.py \
  --checkpoint_dir ~/.cache/openpi/openpi-assets/checkpoints/pi05_libero \
  --config_name pi05_libero \
  --output_path ~/.cache/openpi/openpi-assets/checkpoints/pi05_libero_pytorch

# 중요: 변환 스크립트는 checkpoint_dir 의 '부모 폴더'에서 assets 를 찾아서 norm stats 가 복사되지 않는다 -> 직접 복사
cp -r ~/.cache/openpi/openpi-assets/checkpoints/pi05_libero/assets ~/.cache/openpi/openpi-assets/checkpoints/pi05_libero_pytorch/
ls ~/.cache/openpi/openpi-assets/checkpoints/pi05_libero_pytorch/assets/physical-intelligence/libero/norm_stats.json   # 존재 확인
ls ~/.cache/openpi/openpi-assets/checkpoints/pi05_libero_pytorch/model.safetensors                                   # 존재 확인
```

### 4.2 LIBERO 클라이언트 환경 (A, 20–40분)

```bash
cd $OPENPI                      # (= ~/openpi)
git submodule update --init --recursive      # third_party/libero 를 openpi가 고정한 커밋(f78abd6)으로
uv venv --python 3.8 examples/libero/.venv
source examples/libero/.venv/bin/activate
uv pip sync examples/libero/requirements.txt third_party/libero/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match
uv pip install -e packages/openpi-client
uv pip install -e third_party/libero
deactivate

# LIBERO 는 첫 import 때 config 경로를 '대화형으로' 묻는다 -> 미리 만들어 둔다 (안 하면 병렬 클라이언트가 멈춘다)
# (openpi 를 ~/openpi 가 아닌 곳에 clone 했다면 아래 경로를 바꾼다)
mkdir -p ~/.libero
cat > ~/.libero/config.yaml <<EOF
benchmark_root: $HOME/openpi/third_party/libero/libero/libero
bddl_files: $HOME/openpi/third_party/libero/libero/libero/bddl_files
init_states: $HOME/openpi/third_party/libero/libero/libero/init_files
datasets: $HOME/openpi/third_party/libero/libero/datasets
assets: $HOME/openpi/third_party/libero/libero/libero/assets
EOF

# 렌더링 스모크 테스트 (EGL)
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=$HOME/openpi/third_party/libero:$HOME/openpi/packages/openpi-client/src \
$HOME/openpi/examples/libero/.venv/bin/python - <<'EOF'
import pathlib
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
s = benchmark.get_benchmark_dict()["libero_10"](); t = s.get_task(0)
env = OffScreenRenderEnv(bddl_file_name=str(pathlib.Path(get_libero_path("bddl_files")) / t.problem_folder / t.bddl_file),
                         camera_heights=256, camera_widths=256)
env.seed(7); env.reset(); obs = env.set_init_state(s.get_task_init_states(0)[0])
print("render OK:", obs["agentview_image"].shape, "| task:", t.language)
EOF
```

### 4.3 fgvla 설치 + 테스트 (B, 15분)

```bash
cd ~ && unzip fgvla_code.zip          # -> ~/fgvla  (또는 Appendix A 의 파일들을 같은 경로로 저장)
vi ~/fgvla/scripts/env.sh             # OPENPI / FGVLA / CKPT 경로 확인
source ~/fgvla/scripts/env.sh         # 이후 모든 명령은 이 셸에서 (openpi venv 활성화 + PYTHONPATH + cd $FGVLA)

python tests/test_pi05_equivalence.py                 # CPU, 1–3분. 마지막 줄: ALL TESTS PASSED (T8은 gcc가 필요. 없으면 T8 실패는 무시)
python tests/check_real.py --checkpoint $CKPT         # GPU, 실제 체크포인트 동치성 + 간단 eager latency
python -m fgvla.static_cost --out results/static_cost.json   # §1.3 표 재현 (CPU, meta device)
```

**`check_real.py` 판정 기준:** `replica`와 `x2`는 `max|d|=0` (bit-exact), `x1`, `x3`, `x1x2x3`는 `rel < 1e-2`, `x1x2x3:N=5`는 정보용(더 큰 차이가 정상). 출력 맨 위의 prompt token 수가 48 이하인지도 확인한다. 하나라도 `CHECK`가 나오면 §6을 보고, 해결 전까지 X1–X3 결과를 쓰지 않는다.

### 4.4 Exp-1 · Calibration / setup 검증 run (A, GPU 30–60분) — D0 밤

```bash
source ~/fgvla/scripts/env.sh
python -m fgvla.launch_eval --name calib_base --checkpoint $CKPT \
  --suites libero_spatial libero_object libero_goal libero_10 --ep-start 40 --ep-end 50 --chunk 10 \
  --num-servers 4 --workers 8 --libero-python $LIBERO_PY --openpi-root $OPENPI \
  --record-dir data/records/calib --record-every 4
```

- 런처가 unit이 끝날 때마다 `episodes / success / 경과 시간`을 출력한다. **처리량(ep/h)을 기록**해 §3 규칙으로 평가 규모를 정한다.
- **기대치:** 4개 suite 합계 약 95–98% (openpi 공개치: init state 0–49 평균 96.85%, LIBERO-10 92.4%). 90% 미만이면 §6 "baseline 성공률이 낮음" 항목을 먼저 해결한다.
- 기록: `ls data/records/calib | wc -l` → episode당 약 10–20개 (총 수천 개)의 `.npz`.
- 로그: `results/libero/calib_base/logs/server_*.log`, `client_*.log`.

### 4.5 Exp-2a · Latency (exact ablation + coarse) (B, **GPU 전용**, 1.5–2 h) — D1 오전

```bash
# eager (약 10–15분)
python -m fgvla.bench_latency --checkpoint $CKPT --records data/records/calib --n-obs 16 --modes eager \
  --configs base replica x1 x2 x3 x1x2x3 base:N=5 base:N=2 base:N=1 x1x2x3:N=5 x1x2x3:N=2 x1x2x3:N=1 \
  --out results/latency_eager_a.csv

# compiled, openpi 기본 모드와 같은 max-autotune (설정당 compile 수 분–15분, inductor 캐시가 있으면 더 빠름)
python -m fgvla.bench_latency --checkpoint $CKPT --records data/records/calib --n-obs 16 --modes compiled \
  --compile-mode max-autotune --configs base x2 x3 x1x2x3 base:N=1 x1x2x3:N=5 x1x2x3:N=2 x1x2x3:N=1 \
  --out results/latency_compiled_a.csv
```

- **Sanity:** eager에서 `replica`와 `base`의 e2e가 ±5% 이내여야 한다(재구현이 원본과 같은 일을 한다는 증거). `rel_diff_vs_base_eager`는 `replica`와 `x2`가 0, 나머지 exact 설정은 1e-2 이하여야 한다.
- 시간이 부족하면 compiled는 `--compile-mode reduce-overhead`(CUDA graph만, autotune 없음)로 바꾼다. **바꿨다면 보고서에 명시한다.**
- CSV의 `loop_method` 열: `measured`는 loop만 따로 잰 값이다. `e2e-minus-prefix`는 compile 제약으로 loop만 따로 재지 못해 e2e − prefix로 추정한 값이므로, 표에 그렇게 표시한다.
- `base`를 compile하면 openpi 원본의 `while time >= -dt/2` 때문에 graph break가 생긴다. 이것은 원본 compile 경로 자체의 특성이므로 그대로 둔다. X2/X3 경로는 graph 3개로 compile된다(CPU에서 확인).

### 4.6 Exp-3 · Fine-grained redundancy 분석 (C, GPU 10–30분) — D1 점심

```bash
python -m fgvla.redundancy --checkpoint $CKPT --records data/records/calib --split calib --n-obs 64 --batch 16 \
  --out results/redundancy
```

출력: `results/redundancy/redundancy.json` (`rel_change`, `cos`, `contrib`, `sensitivity`: 모두 [N=10, L=18, 2] 배열)과 heatmap 4장. 콘솔에 step별 평균 rel_change(attention, MLP)가 찍힌다.

### 4.7 Exp-4 · 재사용 plan 생성 + offline fidelity (C, GPU 10–20분)

```bash
python -m fgvla.schedules --redundancy results/redundancy/redundancy.json --rhos 0.7 0.5 0.4 0.3 0.2 --max-stale 3 --out plans
python -m fgvla.offline_eval --checkpoint $CKPT --records data/records/calib --split heldout --n-obs 128 --batch 16 \
  --plans-dir plans --out results/offline/fidelity.csv
```

- `schedules`가 plan마다 "목표 ρ / 실제 compute fraction"을 출력한다. `--max-stale 3`이면 N=10에서 한 sub-layer를 최대 3 step 연속으로만 재사용할 수 있다. 그래서 ρ=0.2는 도달할 수 없고 약 0.33에서 멈춘다(정상). ρ≈0.2가 꼭 필요하면 `--max-stale 4`로 다른 폴더에 한 번 더 만든다.
- **Closed-loop용 plan 확정 규칙 (사전 고정):** `selective_rho50`, `selective_rho30`, `periodic_r2`. offline 결과가 가설과 반대여도(예: selective가 random보다 나쁨) **그대로 돌린다**. 그것도 결과다.

### 4.8 Exp-5 · Closed-loop LIBERO 매트릭스 (A, GPU 8–12 h, 밤샘 포함)

```bash
bash scripts/run_closed_loop.sh A     # base, exact_all, coarse_N5, coarse_N2, coarse_N1   (LIBERO-10, init 0–39)
bash scripts/run_closed_loop.sh B     # sel50, sel30, per_r2, seedctl
BEST_FINE=sel30 BEST_FINE_PLAN=plans/selective_rho30.pt BEST_COARSE_N=2 \
bash scripts/run_closed_loop.sh C     # base, exact_all, best coarse, best fine -> spatial/object/goal 추가
bash scripts/run_closed_loop.sh D     # (선택) coarse_N3, uni30, rnd30
```

- 중간에 끊겨도 같은 명령을 다시 실행하면 이미 기록된 episode는 건너뛴다(unit별 JSONL에서 재개).
- `NUM_SERVERS`, `WORKERS`, `EP0`, `EP1` 환경변수로 규모를 조절한다. 예: `EP1=20 bash scripts/run_closed_loop.sh A`.
- **Phase C의 "best" 선택 규칙 (사전 고정):** coarse는 LIBERO-10에서 base 대비 McNemar p ≥ 0.05인 것 중 가장 작은 N. fine은 sel30이 같은 조건을 만족하면 sel30, 아니면 sel50.

### 4.9 Exp-2b · Plan 설정 latency (B, **GPU 전용**, 1–1.5 h) — D2 오후

```bash
python -m fgvla.bench_latency --checkpoint $CKPT --records data/records/calib --n-obs 16 --modes eager compiled \
  --compile-mode max-autotune \
  --configs x1x2x3 x1x2x3:plan=plans/selective_rho50.pt x1x2x3:plan=plans/selective_rho30.pt \
            x1x2x3:plan=plans/periodic_r2.pt x1x2x3:plan=plans/uniform_rho30.pt x1x2x3:N=5 x1x2x3:N=3 \
  --out results/latency_b.csv
```

같은 ρ에서 재사용 plan과 coarse N의 **실측** latency를 비교하는 것이 목적이다. 재사용도 매 step 임베딩, 출력 projection, residual 덧셈은 여전히 실행하므로 같은 ρ에서 coarse보다 조금 느릴 수 있다. 이 차이도 그대로 보고한다.

### 4.10 Exp-6 · (선택) MIG edge proxy (B, sudo 필요, GPU를 아무도 안 쓸 때, 1 h)

H100의 MIG 1g 인스턴스는 SM의 1/7과 메모리(용량과 대역폭)의 약 1/8을 받는다(NVIDIA MIG User Guide). Thor(Blackwell SM 20개, 273 GB/s)와 같은 기기는 아니지만, **대역폭과 연산이 모두 제한된 환경**에서 exact 최적화의 효과가 커지는지 보는 proxy로 쓴다.

```bash
sudo nvidia-smi -i 0 -mig 1                # MIG 모드 켜기 (GPU 프로세스가 없어야 함, 필요하면 sudo nvidia-smi -i 0 -r)
sudo nvidia-smi mig -lgip                  # 프로파일 확인: NVL은 1g.12gb, SXM 80GB는 1g.10gb
sudo nvidia-smi mig -cgi 1g.12gb -C        # (SXM이면 1g.10gb) GPU instance + compute instance 생성
nvidia-smi -L                              # MIG-xxxxxxxx UUID 확인
CUDA_VISIBLE_DEVICES=MIG-xxxxxxxx python -m fgvla.bench_latency --checkpoint $CKPT --records data/records/calib \
  --n-obs 8 --modes eager --configs base x2 x3 x1x2x3 base:N=1 x1x2x3:N=1 --iters 30 --out results/latency_mig.csv
# 정리 (반드시)
sudo nvidia-smi mig -dci && sudo nvidia-smi mig -dgi && sudo nvidia-smi -i 0 -mig 0
```

π0.5는 bf16으로 약 7.5 GB(쓰지 않는 lm_head 0.5 GB 포함)라서 1g.10gb에 빠듯하게 들어간다. OOM이 나면 1g.20gb/1g.24gb(대역폭 약 1/4)로 바꾸고 그 사실을 적는다.

### 4.11 Exp-7 · (선택, Track B) GR00T N1.7

```bash
# (D0에 미리) https://huggingface.co/nvidia/Cosmos-Reason2-2B 접근 승인 받기 (gated)
cd ~ && git clone --recurse-submodules https://github.com/NVIDIA/Isaac-GR00T && cd Isaac-GR00T
git lfs install && git lfs pull                       # demo_data/libero_demo parquet
sudo apt-get install -y ffmpeg                        # torchcodec 0.8 은 FFmpeg 4–7 만 지원
uv sync --python 3.12
uv run huggingface-cli login                          # 또는 export HF_TOKEN=...
uv run hf download nvidia/GR00T-N1.7-LIBERO \
  --include "libero_10/config.json" "libero_10/embodiment_id.json" "libero_10/model-*.safetensors" \
            "libero_10/model.safetensors.index.json" "libero_10/processor_config.json" "libero_10/statistics.json" \
  --local-dir checkpoints/GR00T-N1.7-LIBERO
# 공식 스크립트로 정상 동작 확인
uv run python scripts/deployment/standalone_inference_script.py --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10 \
  --dataset-path demo_data/libero_demo --embodiment-tag LIBERO_PANDA --traj-ids 0 1 2 --inference-mode pytorch --execution-horizon 8
# 동치성 테스트 (GR00T 실제 모듈, CPU)
uv run python ~/fgvla/tests/test_gr00t_equivalence.py --gr00t-root .
# latency anatomy + exact/coarse (GPU 전용 시간대에)
uv run python ~/fgvla/fgvla/gr00t_bench.py --gr00t-root . --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10 \
  --dataset-path demo_data/libero_demo --configs orig x2 x3 x2x3 orig:N=2 orig:N=1 x2x3:N=2 x2x3:N=1 \
  --out ~/fgvla/results/gr00t_latency_eager.csv
uv run python ~/fgvla/fgvla/gr00t_bench.py --gr00t-root . --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10 \
  --dataset-path demo_data/libero_demo --configs orig x2x3 orig:N=1 x2x3:N=1 --compile max-autotune \
  --out ~/fgvla/results/gr00t_latency_compiled.csv
```

- GR00T의 (a)/(b) 클래스는 timestep encoder, 블록마다의 AdaLayerNorm linear, `proj_out_1`, action encoder sinusoid, 그리고 16개 cross-attention 블록이 매 step 다시 계산하는 VL-token K/V다. `gr00t_fast.py`가 이것을 X2/X3로 처리하며, CPU에서 실제 `AlternateVLDiT`와 bit-exact임을 확인했다.
- 참고 수치 (NVIDIA 공개, batch 1 LIBERO, ms): H100에서 PyTorch eager 101.5 / torch.compile 53.4 / TensorRT 22.9. Jetson AGX Thor에서 106.8 / 100.5 / 76.8, Thor TensorRT optimized(cross-K/V 캐싱, 고정 timestep 상수, CUDA graph) + mixed NVFP4는 35.6 ms. 우리 측정과 비교할 기준선으로 쓴다(우리 것은 TensorRT가 아니다).

### 4.12 분석 · 그림 (C, 10분, 결과가 쌓일 때마다 재실행)

```bash
MAP="base=base exact_all=x1x2x3 coarse_N5=x1x2x3:N=5 coarse_N2=x1x2x3:N=2 coarse_N1=x1x2x3:N=1 \
sel50=x1x2x3:plan=plans/selective_rho50.pt sel30=x1x2x3:plan=plans/selective_rho30.pt per_r2=x1x2x3:plan=plans/periodic_r2.pt"
python -m fgvla.analyze --libero-dir results/libero --baseline base \
  --latency results/latency_eager_a.csv results/latency_b.csv --latency-mode eager \
  --map $MAP --offline results/offline/fidelity.csv --out results/summary_eager
python -m fgvla.analyze --libero-dir results/libero --baseline base \
  --latency results/latency_compiled_a.csv results/latency_b.csv --latency-mode compiled:max-autotune \
  --map $MAP --offline results/offline/fidelity.csv --out results/summary_compiled
```

생성물: `summary.md`(성공률 + CI 표, paired McNemar 표, latency 표, offline 표), `pareto_latency_success.png`, `fidelity_vs_compute.png`, `latency_anatomy.png`. heatmap은 `results/redundancy/`에 있다.

---

## 5. 결과 해석 가이드 · 발표 스토리 (결과별 분기)

| 질문 | 이렇게 나오면 | 발표 문장 (예시) |
|---|---|---|
| RQ1 | eager에서는 loop 비중이 크고 compiled에서는 작다 | "실행 체계(launch-bound vs bandwidth-bound)에 따라 병목이 바뀐다. edge처럼 대역폭이 작은 기기에서는 loop 비중이 다시 커진다(cost model)." |
| RQ2 | 성공률이 N=1까지 평평하고 latency가 바닥에 수렴 | "LIBERO에서 step 감소는 성공률은 지키지만 latency 하한(prefix + 1 step = X ms, Y%)에 곧 막힌다 → coarse-grained만으로는 부족 (제안서 Slide 10 확인)." |
| RQ2 | N=1–2에서 성공률이 유의하게 떨어짐 | "step 감소에는 정확도 비용이 있다 → 같은 예산에서 fine-grained와 비교할 이유가 생긴다." |
| RQ3 | exact로 동치 + 모든 N에서 latency 감소 | "step의 약 57%(byte 기준)는 action에 의존하지 않는다. 이것을 정확히 없애면 성공률 변화 없이 E2E가 a배, loop가 b배 빨라지고, step 감소와 곱해진다." |
| RQ3 | eager 이득은 작고 compiled 이득은 큼 | "launch-bound 체계에서는 byte를 줄여도 효과가 작다. 예측(P3)과 일치하며, edge 배포(TensorRT/CUDA graph)일수록 이득이 커질 것이다." |
| RQ4 | heatmap이 불균일하고 selective < uniform/periodic/random | "중복은 layer, sub-layer, step마다 다르다 → 측정 기반 선택(selective)이 같은 예산에서 오차가 가장 작다." |
| RQ4 | 같은 ρ에서 selective가 coarse보다 offline 오차가 작고, 성공률은 둘 다 유지 | "같은 계산량이면 fine-grained가 원래 정책 출력을 더 충실히 보존한다. LIBERO는 포화돼 성공률로는 구분되지 않는다." |
| RQ4 | 같은 ρ에서 coarse가 더 좋음 | "step이 10개뿐인 VLA에서는 sub-layer 단위 step 간 중복이 discretization 여유보다 작다 → image/video DiT의 근사 캐싱은 그대로 옮겨오지 않는다. VLA에는 exact hoisting + step 감소가 맞는 조합이다." (유효한 negative result) |

**말하면 안 되는 것:** Thor에서 빨라졌다(측정하지 않음) / 비열등성을 증명했다(검정력 부족) / exact 최적화가 새로운 발견이다(NVIDIA GR00T 배포와 DiT 캐싱 연구가 같은 원리를 이미 사용) / CPU 테스트 수치를 GPU 결과처럼 인용.

**발표 전 체크리스트:** ① 모든 수치가 CSV/JSON과 일치 ② 성공률에 CI 표기 ③ latency는 GPU 전용 시간대에 잰 것만 사용 ④ exact 설정의 `rel_diff` ≤ 1e-2 확인 ⑤ compile 모드 명시 ⑥ "H100에서 측정, Thor는 분석적 하한" 명시 ⑦ seedctl 결과로 closed-loop 내재 변동 크기 제시.

---

## 6. 위험 요소 · 트러블슈팅

| 증상 | 원인 / 조치 |
|---|---|
| `uv sync` 의존성 충돌 | `rm -rf .venv && uv self update && GIT_LFS_SKIP_SMUDGE=1 uv sync`. 그래도 안 되면 openpi `docs/docker.md` |
| `transformers_replace is not installed correctly` | transformers가 4.53.2가 아니거나 패치를 복사하지 않음 → §4.1의 `cp -r ...transformers_replace/*` 재실행 |
| 서버 여러 개를 띄우면 GPU OOM, 또는 메모리가 이상하게 많이 잡힘 | JAX가 GPU 메모리를 선점했을 수 있음 → `env.sh`의 `JAX_PLATFORMS=cpu`, `XLA_PYTHON_CLIENT_PREALLOCATE=false` 확인. 그래도 OOM이면 `NUM_SERVERS=2` |
| `norm_stats` 관련 에러 | §4.1의 assets 복사 누락 |
| LIBERO 클라이언트가 시작하자마자 멈춤 | `~/.libero/config.yaml`이 없어 대화형 입력을 기다리는 중 → §4.2 |
| EGL 에러 (`eglInitialize` 등) | `10_nvidia.json` 확인, `export MUJOCO_EGL_DEVICE_ID=0`. 안 되면 `MUJOCO_GL=osmesa`(`libosmesa6-dev` 필요, 느림) 또는 openpi Docker 경로 |
| `uname -m` = aarch64 (GH200) | LIBERO 요구사항의 `torch==1.11.0+cu113`은 x86 전용. requirements에서 torch 3줄을 빼고 `uv pip install torch==1.13.1`(CPU)로 대체한다. 클라이언트는 init state 로딩에만 torch를 쓴다 |
| 클라이언트가 "Waiting for server" 무한 대기 | 서버 로그(`logs/server_*.log`)에서 OOM이나 import 에러 확인. 포트 충돌이면 `--base-port 8200` |
| 처리량이 낮고 GPU 사용률이 낮음 | CPU 병목 → `WORKERS`를 nproc/2 이하로. GPU 병목이면 서버를 compile 모드로(`--server-args "... --compile reduce-overhead"`, 수치가 약간 달라지므로 **모든 설정에 동일하게** 적용) |
| calibration 성공률 < 90% | 체크포인트 변환 또는 전처리 문제 의심 → openpi 원본 JAX 서버(`uv run scripts/serve_policy.py --env LIBERO`)와 원본 클라이언트(`examples/libero/main.py`)로 같은 task를 돌려 비교 |
| `prune_prefix: prompt longer than 48 tokens` 경고 | 해당 query는 자동으로 pruning을 끄므로 정확성 문제는 없다. 자주 나오면 `--prompt-bucket 64` |
| `torch.compile` 실패 | `--compile-mode reduce-overhead` 또는 `default`로 재시도. 그래도 안 되면 eager 결과만 쓰고 명시 |
| bench에서 `replica`가 `base`보다 5% 이상 빠름 | 재구현과 원본의 실행 차이(예: host sync 위치)일 수 있다. 결과를 버리지 말고 `base`를 기준선으로 쓰고 차이를 보고 |
| GR00T `GatedRepoError` / 401 | Cosmos-Reason2-2B 접근 승인과 `HF_TOKEN` 확인 |

---

## 7. 참고문헌

- [π0] Black et al., *π0: A Vision-Language-Action Flow Model for General Robot Control*, arXiv:2410.24164.
- [π0.5] Physical Intelligence, *π0.5: a Vision-Language-Action Model with Open-World Generalization*, arXiv:2504.16054.
- [openpi] https://github.com/Physical-Intelligence/openpi (PyTorch 지원, LIBERO 예제, `pi05_libero` 설정과 체크포인트).
- [GR00T N1] Bjorck et al., *GR00T N1: An Open Foundation Model for Generalist Humanoid Robots*, arXiv:2503.14734.
- [Isaac-GR00T N1.7] https://github.com/NVIDIA/Isaac-GR00T (`scripts/deployment/README.md` benchmark 표, `scripts/deployment/trt/export_onnx_n1d7.py`의 `CachedCrossKVDiT`, `save_action_head_constants`).
- [LIBERO] Liu et al., *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning*, NeurIPS 2023 D&B, arXiv:2306.03310.
- [EfficientVLA] Yang et al., *EfficientVLA: Training-Free Acceleration and Compression for Vision-Language-Action Models*, NeurIPS 2025, arXiv:2506.10100.
- [ActionCache] Oi et al., *Training-Free Acceleration for Vision-Language-Action Models with Action Caching and Refinement*, arXiv:2607.06370 (π0.5 LIBERO 10 NFE 97.1% vs 1 NFE 96.9%, LeRobot 체크포인트 기준).
- [BAC] *Block-wise Adaptive Caching for Diffusion Policy*, arXiv:2506.13456.
- [PAB] Zhao et al., *Real-Time Video Generation with Pyramid Attention Broadcast*, ICLR 2025, arXiv:2408.12588.
- [DeepCache] Ma et al., CVPR 2024, arXiv:2312.00858 · [FORA] Selvaraju et al., arXiv:2407.01425 · [Δ-DiT] Chen et al., arXiv:2406.01125 · [Learning-to-Cache] Ma et al., NeurIPS 2024, arXiv:2406.01733 · [TeaCache] Liu et al., CVPR 2025, arXiv:2411.19108.
- [RTC] Black et al., *Real-Time Execution of Action Chunking Flow Policies*, arXiv:2506.07339 (vanilla π0.5 76 ms, RTX 4090, 5 step).
- [Real-time VLA] *Running VLAs at Real-time Speed*, arXiv:2510.26742 (π0, RTX 4090: naive torch 106.5 ms → 27.3 ms).
- [VLA HW characterization] arXiv:2604.24447 (VLM 단계는 compute-bound, action 생성 단계는 memory-bound).
- [MIG] NVIDIA Multi-Instance GPU User Guide (memory slice = 메모리 자원의 1/8, SM slice = SM의 1/7).
- [Thor] NVIDIA Jetson AGX Thor: 2070 FP4 TFLOPS (sparse), 128 GB LPDDR5X, 273 GB/s.
- [H100] NVIDIA H100: SXM 80 GB 3.35 TB/s, NVL 94 GB 3.9 TB/s.
- 제안서 인용: DDIM (Song et al., ICLR 2021), DPM-Solver (Lu et al., **NeurIPS 2022**. 제안서 슬라이드의 "ICLR 2021"은 오기이므로 최종 발표에서 고칠 것), AdaptiveDiffusion (Ye et al., NeurIPS 2024), Align Your Steps (Sabour et al., ICML 2024).


---

## Appendix A. 전체 소스 코드

> 아래 각 블록을 같은 상대 경로로 저장하면 `fgvla_code.zip`과 동일하다. 디렉터리: `~/fgvla/{fgvla,tests,scripts}`.
> 셸 스크립트는 `chmod +x scripts/*.sh`.

### A.0 파일 트리

```text
fgvla/  (프로젝트 루트 = $FGVLA)
  scripts/env.sh                     # 환경 변수 + venv 활성화 (모든 명령 전에 source)
  scripts/run_closed_loop.sh         # Closed-loop LIBERO 큐 (Phase A/B/C/D)
  fgvla/__init__.py                  # 빈 파일 (GR00T 환경에서도 import되므로 비워 둘 것)
  fgvla/pi05_sampler.py              # 핵심: π0.5 의존성 기반 sampler (X1/X2/X3 + 재사용 plan)
  fgvla/common.py                    # 체크포인트/기록 로딩, 배치 구성, noise, 지표 공용 함수
  fgvla/policy_utils.py              # openpi Policy 로딩 + sampler 부착 + 결정적 noise
  fgvla/serve.py                     # websocket 정책 서버 (openpi 프로토콜)
  fgvla/libero_eval.py               # LIBERO 클라이언트 (Python 3.8, LIBERO venv에서 실행)
  fgvla/launch_eval.py               # 서버 S개 + 시뮬레이터 W개 병렬 오케스트레이터
  fgvla/static_cost.py               # 분석 cost model (byte/FLOP, roofline 하한)
  fgvla/bench_latency.py             # 격리된 batch-1 latency 벤치마크 (eager/compiled)
  fgvla/redundancy.py                # step 간 중복 + single-unit sensitivity 분석, heatmap
  fgvla/schedules.py                 # 재사용 plan 생성 (periodic/uniform/selective/random)
  fgvla/offline_eval.py              # offline fidelity (ODE 기준 오차, gripper flip)
  fgvla/analyze.py                   # 성공률·CI·McNemar·latency·그림 종합
  fgvla/gr00t_fast.py                # (Track B) GR00T N1.7 action head 의존성 기반 loop
  fgvla/gr00t_bench.py               # (Track B) GR00T latency anatomy 벤치마크
  tests/__init__.py                  # 빈 파일
  tests/tiny_pi05.py                 # CPU 테스트용 작은 랜덤 π0.5 (실제 openpi/transformers 코드 경로)
  tests/test_pi05_equivalence.py     # π0.5 sampler 동치성 테스트 (CPU)
  tests/test_gr00t_equivalence.py    # GR00T fast head 동치성 테스트 (CPU, 실제 DiT 모듈)
  tests/check_real.py                # D0 GPU 점검: 실제 체크포인트 동치성 + 간단 latency
```

### A.1 `scripts/env.sh` — 환경 변수 + venv 활성화 (모든 명령 전에 source)

```bash
# source scripts/env.sh   (edit the three paths first)
export OPENPI=${OPENPI:-$HOME/openpi}                 # openpi clone (with submodules)
export FGVLA=${FGVLA:-$HOME/fgvla}                    # this project
export CKPT=${CKPT:-$HOME/.cache/openpi/openpi-assets/checkpoints/pi05_libero_pytorch}
export LIBERO_PY=$OPENPI/examples/libero/.venv/bin/python
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=egl
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor_fgvla}
export JAX_PLATFORMS=cpu                       # openpi imports JAX; keep it off the GPU (PyTorch path only)
export XLA_PYTHON_CLIENT_PREALLOCATE=false
source $OPENPI/.venv/bin/activate
export PYTHONPATH=$FGVLA:${PYTHONPATH:-}
cd $FGVLA
```

### A.2 `scripts/run_closed_loop.sh` — Closed-loop LIBERO 큐 (Phase A/B/C/D)

```bash
#!/usr/bin/env bash
# Closed-loop LIBERO matrix (paired: same initial states 0-39, same per-query noise seeds).
# Usage: bash scripts/run_closed_loop.sh <phase>     phase = A | B | C | D
#   A: base, exact_all, coarse N=5/2/1               (needs nothing but the checkpoint)
#   B: fine-grained plans + seed control              (needs plans/ from fgvla.schedules)
#   C: all-suite confirmation of the key configs      (edit BEST_* below after phase A/B)
#   D: optional extras (coarse N=3, uniform/random controls)
set -euo pipefail
source scripts/env.sh
S=${NUM_SERVERS:-4}; W=${WORKERS:-8}; EP0=${EP0:-0}; EP1=${EP1:-40}
run () {  # run <name> <suites> <server-args> [extra launch args]
  python -m fgvla.launch_eval --name "$1" --checkpoint "$CKPT" --suites $2 --server-args "$3" \
    --ep-start $EP0 --ep-end $EP1 --num-servers $S --workers $W \
    --libero-python "$LIBERO_PY" --openpi-root "$OPENPI" --out-dir results/libero "${@:4}"
}
X="--x1 --x2 --x3"
case "$1" in
  A)
    run base        libero_10 ""
    run exact_all   libero_10 "$X"
    run coarse_N5   libero_10 "$X --num-steps 5"
    run coarse_N2   libero_10 "$X --num-steps 2"
    run coarse_N1   libero_10 "$X --num-steps 1"
    ;;
  B)
    run sel50       libero_10 "$X --plan plans/selective_rho50.pt"
    run sel30       libero_10 "$X --plan plans/selective_rho30.pt"
    run per_r2      libero_10 "$X --plan plans/periodic_r2.pt"
    run seedctl     libero_10 "" --noise-offset 7
    ;;
  C)
    BEST_FINE=${BEST_FINE:-sel30}; BEST_FINE_PLAN=${BEST_FINE_PLAN:-plans/selective_rho30.pt}
    BEST_COARSE_N=${BEST_COARSE_N:-2}
    run base        "libero_spatial libero_object libero_goal" ""
    run exact_all   "libero_spatial libero_object libero_goal" "$X"
    run coarse_N$BEST_COARSE_N "libero_spatial libero_object libero_goal" "$X --num-steps $BEST_COARSE_N"
    run $BEST_FINE  "libero_spatial libero_object libero_goal" "$X --plan $BEST_FINE_PLAN"
    ;;
  D)
    run coarse_N3   libero_10 "$X --num-steps 3"
    run uni30       libero_10 "$X --plan plans/uniform_rho30.pt"
    run rnd30       libero_10 "$X --plan plans/random_rho30_s0.pt"
    ;;
  *) echo "unknown phase $1"; exit 1;;
esac
```

### A.3 `fgvla/__init__.py` — 빈 파일 (GR00T 환경에서도 import되므로 비워 둘 것)

```python
# (empty file)
```

### A.4 `fgvla/pi05_sampler.py` — 핵심: π0.5 의존성 기반 sampler (X1/X2/X3 + 재사용 plan)

```python
"""Fine-grained, dependency-aware sampler for openpi's PyTorch pi0.5 (PI0Pytorch with pi05=True).

Every flow-matching step k evaluates the action expert v_theta(x_k, tau_k, o). Its sub-computations fall into
three data-dependency classes:

  (a) f(tau_k)          timestep-only    : sinusoidal time embedding, time MLP, adaRMS modulation
                                           (scale/shift/gate) of all 18 layers + the final norm.
  (b) f(o)              observation-only : prefix K/V (already cached by openpi), attention masks, position ids,
                                           RoPE tables, the loop-control host sync, and the per-step torch.cat +
                                           8x MQA head materialization of the cached prefix K/V.
  (c) f(x_k, tau_k, o)  state-dependent  : action_in_proj, attention/MLP of every layer, final norm, action_out_proj.

Exact optimizations (identical outputs in exact arithmetic; bf16 round-off may differ slightly):
  X1 prune_prefix : do not encode/attend tokens that are masked out anyway (masked camera, prompt padding) and
                    encode the remaining cameras in one batched SigLIP call (vision weights read once).
  X2 hoist_time   : evaluate class (a) once per (model, num_steps) and keep the results (a few MB).
  X3 hoist_static : evaluate class (b) once per inference call; attention reads the cached prefix K/V in place
                    (no per-step concat, single KV head broadcast instead of materialized 8x).
Approximate optimization (lossy, controlled by a static plan):
  reuse[k, l, s] = True -> at step k, layer l, sub-layer s (0=attn, 1=mlp) re-use the branch output cached at the
  most recent step where that sub-layer was computed (cross-step residual reuse) instead of recomputing it.
  With reuse_mode="ungated" the cached output is taken *before* the adaRMS gate and multiplied by the exact gate
  of the current step (the gate is a timestep-only quantity, so this correction is free).

With every option off, `sample_actions` calls the original openpi implementation (bit-exact baseline).
"""

from __future__ import annotations

import dataclasses
import logging
import math
from typing import Any, Callable, Optional

import torch
from torch import Tensor
import torch.nn.functional as F

from openpi.models_pytorch import pi0_pytorch as _pi0
from transformers.models.gemma import modeling_gemma as _mg

ATTN, MLP = 0, 1
IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
_WARNED: set = set()


def _warn_once(msg: str):
    if msg not in _WARNED:
        _WARNED.add(msg)
        logging.getLogger("fgvla").warning(msg)


@dataclasses.dataclass
class FGConfig:
    num_steps: int = 10
    prune_prefix: bool = False  # X1
    drop_image_keys: tuple = ("right_wrist_0_rgb",)  # pi0.5 + LIBERO: this camera slot is always masked
    prompt_bucket: int = 48  # X1: prompt tokens kept (every valid token must fit; checked at runtime)
    batch_images: bool = True  # X1: one SigLIP call for all kept cameras (weights read once, not per camera)
    hoist_time: bool = False  # X2
    hoist_static: bool = False  # X3
    reuse_mode: str = "ungated"  # "ungated" | "gated"
    reuse: Optional[Tensor] = None  # bool [num_steps, L, 2]; True = reuse cached branch output
    validate_inputs: bool = True  # host-side checks for X1 (set False under torch.compile)
    force_custom_path: bool = False  # run the re-implemented path even when every option is off (tests)

    @property
    def has_reuse(self) -> bool:
        return self.reuse is not None and bool(self.reuse.any())

    @property
    def is_baseline(self) -> bool:
        return not (self.prune_prefix or self.hoist_time or self.hoist_static or self.has_reuse)

    def describe(self) -> dict:
        d = dataclasses.asdict(self)
        d["reuse"] = None if self.reuse is None else int(self.reuse.sum())
        return d


def _ada_rms(x: Tensor, eps: float, scale: Tensor, shift: Tensor) -> Tensor:
    """Bit-identical replica of the adaptive branch of openpi's patched GemmaRMSNorm.forward."""
    dtype = x.dtype
    var = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
    normed = x * torch.rsqrt(var + eps)
    normed = normed * (1 + scale.to(torch.float32)) + shift.to(torch.float32)
    return normed.to(dtype)


def _modulation(norm_module, cond: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Replica of the modulation part of GemmaRMSNorm.forward for rank-3 inputs: (scale, shift, gate)."""
    mod = norm_module.dense(cond).unsqueeze(1)
    scale, shift, gate = torch.chunk(mod, 3, dim=-1)
    return scale, shift, gate


class FGSampler:
    """Drop-in replacement for `PI0Pytorch.sample_actions` with dependency-aware, fine-grained execution."""

    def __init__(self, model, cfg: FGConfig):
        if not getattr(model, "pi05", False):
            raise ValueError("FGSampler supports pi0.5 (pi05=True) models only.")
        self.model = model
        self.cfg = cfg
        self.pwe = model.paligemma_with_expert
        self.expert = self.pwe.gemma_expert.model  # GemmaModel of the action expert
        self.expert.config._attn_implementation = "eager"  # noqa: SLF001  (as openpi does in denoise_step)
        self.layers = self.expert.layers
        self.L = len(self.layers)
        self.H = model.config.action_horizon
        self.n_heads = self.expert.config.num_attention_heads
        self.n_kv = self.expert.config.num_key_value_heads
        self.head_dim = self.layers[0].self_attn.head_dim
        if cfg.reuse is not None:
            if tuple(cfg.reuse.shape) != (cfg.num_steps, self.L, 2):
                raise ValueError(f"reuse must have shape {(cfg.num_steps, self.L, 2)}, got {tuple(cfg.reuse.shape)}")
            if bool(cfg.reuse[0].any()):
                raise ValueError("reuse[0] must be all False (nothing is cached before the first step).")
        # the plan is static -> keep it as python bools so control flow is static under torch.compile
        plan = cfg.reuse if cfg.reuse is not None else torch.zeros(cfg.num_steps, self.L, 2, dtype=torch.bool)
        self._plan = plan.detach().cpu().bool().tolist()
        self._any_reuse = bool(plan.any())
        self._grid_cache: dict[Any, tuple] = {}
        self._time_cache: dict[Any, dict] = {}
        self.recorder: Optional[Callable] = None  # recorder(event: str, **kw), used by analysis scripts

    # ------------------------------------------------------------------ timesteps
    @staticmethod
    def time_grid(num_steps: int, device) -> tuple[list[Tensor], Tensor]:
        """The exact float32 timesteps visited by openpi's `while time >= -dt / 2: ...; time += dt` loop."""
        dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=device)
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        times = []
        while time >= -dt / 2:
            times.append(time.clone())
            time += dt
        if len(times) != num_steps:
            raise RuntimeError(f"time grid has {len(times)} points, expected {num_steps}")
        return times, dt

    def _grid(self, device):
        key = str(device)
        if key not in self._grid_cache:
            self._grid_cache[key] = self.time_grid(self.cfg.num_steps, device)
        return self._grid_cache[key]


    def _time_conditioning(self, t: Tensor, bsize: int) -> Tensor:
        """Replica of the pi05 branch of PI0Pytorch.embed_suffix: timestep -> adarms_cond."""
        m = self.model
        timestep = t.expand(bsize)
        time_emb = _pi0.create_sinusoidal_pos_embedding(
            timestep, m.action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=timestep.device
        )
        time_emb = time_emb.type(dtype=timestep.dtype)
        x = m.time_mlp_in(time_emb)
        x = F.silu(x)
        x = m.time_mlp_out(x)
        return F.silu(x)

    def _mods_from_cond(self, cond: Tensor) -> dict:
        mods = {"in": [], "post": []}
        for layer in self.layers:
            mods["in"].append(_modulation(layer.input_layernorm, cond))
            mods["post"].append(_modulation(layer.post_attention_layernorm, cond))
        mods["final"] = _modulation(self.expert.norm, cond)
        return mods

    @torch.no_grad()
    def precompute_time_constants(self, device, bsize: int = 1) -> dict:
        """X2: evaluate every timestep-only computation once per (device, batch size)."""
        key = (str(device), bsize)
        if key not in self._time_cache:
            times, dt = self._grid(device)
            self._time_cache[key] = [self._mods_from_cond(self._time_conditioning(t, bsize)) for t in times]
        return self._time_cache[key]

    # ------------------------------------------------------------------ prefix (VLM) pass
    def encode_prefix(self, observation) -> dict:
        m, cfg = self.model, self.cfg
        images, img_masks, lang_tokens, lang_masks, state = m._preprocess_observation(observation, train=False)
        if cfg.prune_prefix:
            drop = [i for i, key in enumerate(IMAGE_KEYS) if key in cfg.drop_image_keys]
            trim = lang_masks.shape[1] > cfg.prompt_bucket
            if cfg.validate_inputs:  # exactness guard (host sync; disabled under torch.compile)
                unmasked = [i for i in drop if bool(img_masks[i].any())]
                if unmasked:
                    _warn_once(f"prune_prefix: camera(s) {[IMAGE_KEYS[i] for i in unmasked]} not masked -> kept")
                    drop = [i for i in drop if i not in unmasked]
                if trim and bool(lang_masks[:, cfg.prompt_bucket :].any()):
                    _warn_once(f"prune_prefix: prompt longer than {cfg.prompt_bucket} tokens -> not trimmed")
                    trim = False
            keep = [i for i in range(len(images)) if i not in drop]
            images = [images[i] for i in keep]
            img_masks = [img_masks[i] for i in keep]
            if trim:
                lang_tokens = lang_tokens[:, : cfg.prompt_bucket]
                lang_masks = lang_masks[:, : cfg.prompt_bucket]

        if cfg.prune_prefix and cfg.batch_images:
            prefix_embs, prefix_pad_masks, prefix_att_masks = self._embed_prefix_batched(
                images, img_masks, lang_tokens, lang_masks)
        else:
            prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        prefix_att_2d_masks = _pi0.make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_att_2d_masks_4d = m._prepare_attention_masks_4d(prefix_att_2d_masks)
        self.pwe.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
        _, past_key_values = self.pwe.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        return {"state": state, "prefix_pad_masks": prefix_pad_masks, "past_key_values": past_key_values}

    def _embed_prefix_batched(self, images, img_masks, lang_tokens, lang_masks):
        """PI0Pytorch.embed_prefix, except that all cameras go through SigLIP in a single batched call."""
        bsize = lang_tokens.shape[0]
        img_emb = self.pwe.embed_image(torch.cat(images, dim=0)).split(bsize, dim=0)
        embs, pad_masks, att_masks = [], [], []
        for e, msk in zip(img_emb, img_masks):
            n = e.shape[1]
            embs.append(e)
            pad_masks.append(msk[:, None].expand(bsize, n))
            att_masks += [0] * n
        lang_emb = self.pwe.embed_language_tokens(lang_tokens)
        lang_emb = lang_emb * math.sqrt(lang_emb.shape[-1])
        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)[None, :].expand(bsize, len(att_masks))
        return embs, pad_masks, att

    # ------------------------------------------------------------------ observation-only quantities
    def static_quantities(self, prefix_pad_masks: Tensor, device) -> dict:
        """Masks / position ids / RoPE used by every denoising step (same ops as PI0Pytorch.denoise_step)."""
        m = self.model
        bsize, prefix_len = prefix_pad_masks.shape
        H = self.H
        suffix_pad_masks = torch.ones(bsize, H, dtype=torch.bool, device=device)
        att = torch.tensor([1] + [0] * (H - 1), dtype=torch.float32, device=device)[None, :].expand(bsize, H)
        suffix_att_2d_masks = _pi0.make_att_2d_masks(suffix_pad_masks, att)
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(bsize, H, prefix_len)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
        mask4d = m._prepare_attention_masks_4d(full_att_2d_masks)
        wdtype = self.layers[0].self_attn.q_proj.weight.dtype
        dummy = torch.zeros(bsize, H, self.expert.config.hidden_size, dtype=wdtype, device=device)
        cos, sin = self.expert.rotary_emb(dummy, position_ids)
        return {"mask4d": mask4d, "position_ids": position_ids, "rope": (cos, sin)}

    # ------------------------------------------------------------------ attention variants
    def _attn_reference(self, layer, normed, st, past_key_values):
        out, _ = layer.self_attn(
            hidden_states=normed,
            position_embeddings=st["rope"],
            attention_mask=st["mask4d"],
            past_key_value=past_key_values,
            cache_position=None,
            use_cache=False,
        )
        return out

    def _attn_static(self, layer, normed, st, pk: Tensor, pv: Tensor):
        """X3: GemmaAttention + eager_attention_forward math, but the cached prefix K/V is read in place (no
        per-step torch.cat) and the single KV head is broadcast instead of being materialized 8x (repeat_kv)."""
        attn = layer.self_attn
        B, H, _ = normed.shape
        nh, D, nkv = self.n_heads, self.head_dim, self.n_kv
        q = attn.q_proj(normed).view(B, H, nh, D).transpose(1, 2)
        k = attn.k_proj(normed).view(B, H, nkv, D).transpose(1, 2)
        v = attn.v_proj(normed).view(B, H, nkv, D).transpose(1, 2)
        cos, sin = st["rope"]
        q, k = _mg.apply_rotary_pos_emb(q, k, cos, sin)
        g = nh // nkv
        qg = q.reshape(B, nkv, g * H, D)  # query heads that share a KV head are stacked along the row axis
        s_pre = torch.matmul(qg, pk.transpose(2, 3)) * attn.scaling  # [B, nkv, g*H, P]
        s_suf = torch.matmul(qg, k.transpose(2, 3)) * attn.scaling  # [B, nkv, g*H, H]
        scores = torch.cat([s_pre, s_suf], dim=-1) + st["bias"]  # bias [B, 1, 1, P+H] (float32, additive)
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        P = pk.shape[2]
        out = torch.matmul(probs[..., :P], pv) + torch.matmul(probs[..., P:], v)  # [B, nkv, g*H, D]
        out = out.reshape(B, nh, H, D).transpose(1, 2).contiguous().reshape(B, H, nh * D)
        return attn.o_proj(out)

    # ------------------------------------------------------------------ main entry point
    @torch.no_grad()
    def prepare(self, device, bsize: int = 1) -> "FGSampler":
        """Pre-builds the time grid (and X2 constants) so that a torch.compile'd sample_actions sees no host
        loops. Call once before compiling / timing."""
        self._grid(device)
        if self.cfg.hoist_time:
            self.precompute_time_constants(device, bsize)
        return self

    @torch.no_grad()
    def sample_actions(self, device, observation, noise: Optional[Tensor] = None, num_steps: Optional[int] = None):
        cfg, m = self.cfg, self.model
        if num_steps is not None and num_steps != cfg.num_steps:
            raise ValueError("num_steps is fixed by FGConfig; build another sampler for a different value.")
        if cfg.is_baseline and self.recorder is None and not cfg.force_custom_path:
            # untouched openpi code path (class function, so an instance-level torch.compile is bypassed)
            return _pi0.PI0Pytorch.sample_actions(m, device, observation, noise=noise, num_steps=cfg.num_steps)

        bsize = observation.state.shape[0]
        if noise is None:
            noise = m.sample_noise((bsize, self.H, m.config.action_dim), device)
        return self.sample_from_prefix(device, self.encode_prefix(observation), noise)

    @torch.no_grad()
    def sample_from_prefix(self, device, pre: dict, noise: Tensor) -> Tensor:
        """Denoising loop only, given `encode_prefix(observation)` (lets analysis scripts reuse one prefix pass
        for many reuse plans). The prefix must have been built with the same prune_prefix setting."""
        cfg = self.cfg
        bsize = noise.shape[0]
        ctx = {
            "bsize": bsize,
            "device": device,
            "past_key_values": pre["past_key_values"],
            "prefix_pad_masks": pre["prefix_pad_masks"],
            "tconst": self.precompute_time_constants(device, bsize) if cfg.hoist_time else None,
            "st_static": None,
            "prefix_kv": None,
            "cache": [[None, None] for _ in range(self.L)],
        }
        if cfg.hoist_static:
            st = self.static_quantities(pre["prefix_pad_masks"], device)
            st["bias"] = st["mask4d"][:, :, :1, :]  # all suffix query rows share one mask row
            ctx["st_static"] = st
            pkv = pre["past_key_values"]
            ctx["prefix_kv"] = [(pkv[i][0], pkv[i][1]) for i in range(self.L)]

        x_t = noise
        if cfg.hoist_time or cfg.hoist_static:
            times, dt = self._grid(device)
            for k in range(cfg.num_steps):
                x_t = self._denoise_step(k, times[k], dt, x_t, ctx)
        else:
            # replica of openpi's loop control, including the per-step device->host sync on `time >= -dt / 2`
            dt = torch.tensor(-1.0 / cfg.num_steps, dtype=torch.float32, device=device)
            time = torch.tensor(1.0, dtype=torch.float32, device=device)
            k = 0
            while time >= -dt / 2:
                x_t = self._denoise_step(k, time, dt, x_t, ctx)
                time += dt
                k += 1
        return x_t

    def _denoise_step(self, k: int, t: Tensor, dt: Tensor, x_t: Tensor, ctx: dict) -> Tensor:
        cfg, m = self.cfg, self.model
        gated = cfg.reuse_mode == "gated"
        cache = ctx["cache"]
        # (a) timestep-only
        if ctx["tconst"] is not None:
            mods = ctx["tconst"][k]
        else:
            mods = self._mods_from_cond(self._time_conditioning(t, ctx["bsize"]))
        # (b) observation-only
        st = ctx["st_static"]
        if st is None:
            st = self.static_quantities(ctx["prefix_pad_masks"], ctx["device"])
        # (c) state-dependent
        h = m.action_in_proj(x_t)
        if self.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
            h = h.to(torch.bfloat16)
        for li, layer in enumerate(self.layers):
            s_in, b_in, g_in = mods["in"][li]
            s_po, b_po, g_po = mods["post"][li]
            g_in, g_po = g_in.to(h.dtype), g_po.to(h.dtype)
            plan = self._plan[k][li] if self._any_reuse else (False, False)  # no k-guard when unused
            # --- attention sub-layer
            residual = h
            if plan[ATTN] and cache[li][ATTN] is not None:
                branch = cache[li][ATTN]
            else:
                normed = _ada_rms(h, layer.input_layernorm.eps, s_in, b_in)
                if ctx["prefix_kv"] is not None:
                    branch = self._attn_static(layer, normed, st, *ctx["prefix_kv"][li])
                else:
                    branch = self._attn_reference(layer, normed, st, ctx["past_key_values"])
                if gated:
                    branch = branch * g_in
                cache[li][ATTN] = branch
                if self.recorder is not None:
                    self.recorder("branch", step=k, layer=li, sub=ATTN, out=branch, gate=g_in, resid=residual)
            h = residual + branch if gated else residual + branch * g_in
            # --- MLP sub-layer
            residual = h
            if plan[MLP] and cache[li][MLP] is not None:
                branch = cache[li][MLP]
            else:
                normed = _ada_rms(h, layer.post_attention_layernorm.eps, s_po, b_po)
                branch = layer.mlp(normed)
                if gated:
                    branch = branch * g_po
                cache[li][MLP] = branch
                if self.recorder is not None:
                    self.recorder("branch", step=k, layer=li, sub=MLP, out=branch, gate=g_po, resid=residual)
            h = residual + branch if gated else residual + branch * g_po
        s_f, b_f, _ = mods["final"]
        h = _ada_rms(h, self.expert.norm.eps, s_f, b_f)
        v_t = m.action_out_proj(h[:, -self.H :].to(dtype=torch.float32))
        if self.recorder is not None:
            self.recorder("velocity", step=k, v=v_t, x=x_t)
        return x_t + dt * v_t


def plan_compute_fraction(reuse: Optional[Tensor], w_attn: float = 1.0, w_mlp: float = 1.0) -> float:
    """Cost-weighted fraction of sub-layer evaluations that are computed (1.0 = no reuse)."""
    if reuse is None:
        return 1.0
    r = reuse.float()
    n = r.shape[0] * r.shape[1]
    saved = (r[..., ATTN].sum() * w_attn + r[..., MLP].sum() * w_mlp).item()
    return 1.0 - saved / (n * (w_attn + w_mlp))
```

### A.5 `fgvla/common.py` — 체크포인트/기록 로딩, 배치 구성, noise, 지표 공용 함수

```python
"""Shared helpers: load the real policy (or a tiny CPU model for smoke tests) and turn recorded LIBERO
observations into batched model inputs, deterministic noise, and un-normalised actions."""

from __future__ import annotations

import glob
import json
import pathlib
import random
from typing import Optional

import jax
import numpy as np
import torch

from openpi.models import model as _model

EXEC_STEPS = 5  # LIBERO protocol executes the first 5 actions of every chunk (replan_steps)
ACT_DIMS = 7  # LIBERO action dims (6 EEF deltas + gripper); the remaining 25 of 32 dims are padding


class Bundle:
    """model + transforms + metadata, identical for the real checkpoint and the tiny smoke-test model."""

    def __init__(self, model, input_transform, output_transform, action_horizon, action_dim, device, policy=None):
        self.model = model
        self.input_transform = input_transform
        self.output_transform = output_transform
        self.H = action_horizon
        self.A = action_dim
        self.device = torch.device(device)
        self.policy = policy


def load_bundle(args) -> Bundle:
    if getattr(args, "tiny", False):
        from tests.tiny_pi05 import build_tiny_pi05

        model, cfg = build_tiny_pi05()
        return Bundle(model, None, None, cfg.action_horizon, cfg.action_dim, "cpu")
    from fgvla.policy_utils import load_policy

    pol, train_cfg = load_policy(args.checkpoint, args.config_name)
    return Bundle(pol._model, pol._input_transform, pol._output_transform, train_cfg.model.action_horizon,  # noqa: SLF001
                  train_cfg.model.action_dim, "cuda", policy=pol)


def list_records(record_dir: str, n: Optional[int], seed: int = 0, split: Optional[str] = None) -> list[str]:
    """split='calib' keeps initial states with even index, 'heldout' odd ones (episode-level split)."""
    files = sorted(glob.glob(str(pathlib.Path(record_dir) / "*.npz")))
    if split is not None:
        def ep_of(f):
            return int(pathlib.Path(f).stem.split("_e")[1].split("_")[0])
        want = 0 if split == "calib" else 1
        files = [f for f in files if ep_of(f) % 2 == want]
    random.Random(seed).shuffle(files)
    return files[:n] if n else files


def _raw_from_npz(path: str) -> dict:
    d = np.load(path, allow_pickle=True)
    return {
        "observation/image": d["image"],
        "observation/wrist_image": d["wrist_image"],
        "observation/state": d["state"],
        "prompt": str(d["prompt"]),
        "_noise_seed": int(d["noise_seed"]),
    }


def noise_for(seeds: list[int], H: int, A: int, device) -> torch.Tensor:
    arr = [np.random.Generator(np.random.PCG64(int(s))).standard_normal((H, A)).astype(np.float32) for s in seeds]
    return torch.from_numpy(np.stack(arr)).to(device)


def make_batch_from_raw(bundle: Bundle, raws: list[dict]):
    """raw LIBERO client dicts ('observation/image', ..., 'prompt') -> batched Observation on device."""
    inputs = [bundle.input_transform(jax.tree.map(lambda x: x, dict(r))) for r in raws]
    batched = jax.tree.map(lambda *xs: torch.from_numpy(np.stack([np.asarray(x) for x in xs])).to(bundle.device),
                           *inputs)
    return _model.Observation.from_dict(batched)


def make_batch(bundle: Bundle, files: list[str]):
    """Returns (Observation on device with batch=len(files), noise seeds, prompts)."""
    if bundle.input_transform is None:  # tiny smoke-test mode: synthetic observations
        from tests.tiny_pi05 import make_observation

        class _C:
            max_token_len, action_dim = 200, bundle.A

        obs = make_observation(_C, batch=len(files), seed=len(files))
        return obs, list(range(len(files))), ["tiny"] * len(files)
    raws, seeds, prompts = [], [], []
    for f in files:
        raw = _raw_from_npz(f)
        seeds.append(raw.pop("_noise_seed"))
        prompts.append(raw["prompt"])
        raws.append(raw)
    return make_batch_from_raw(bundle, raws), seeds, prompts


def unnormalize(bundle: Bundle, actions: torch.Tensor) -> np.ndarray:
    """[B, H, A] normalised model output -> [B, H, 7] LIBERO actions (applies the policy output transforms)."""
    a = actions.detach().float().cpu().numpy()
    if bundle.output_transform is None:
        return a[..., :ACT_DIMS]
    out = []
    for i in range(a.shape[0]):
        o = bundle.output_transform({"state": np.zeros(8, dtype=np.float32), "actions": a[i]})
        out.append(np.asarray(o["actions"]))
    return np.stack(out)


def action_errors(a: torch.Tensor, ref: torch.Tensor) -> dict:
    """Relative L2 error on the executed part of the chunk (first 5 actions x 7 dims), normalised space."""
    x = a[:, :EXEC_STEPS, :ACT_DIMS].float()
    y = ref[:, :EXEC_STEPS, :ACT_DIMS].float()
    per = (x - y).flatten(1).norm(dim=1) / y.flatten(1).norm(dim=1).clamp_min(1e-8)
    return {"rel_l2_mean": per.mean().item(), "rel_l2_p90": per.quantile(0.9).item(), "per_sample": per.cpu().numpy()}


def save_json(path: str, obj):
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(path).write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
```

### A.6 `fgvla/policy_utils.py` — openpi Policy 로딩 + sampler 부착 + 결정적 noise

```python
"""Load an openpi pi0.5 PyTorch policy and attach an FGSampler (optionally torch.compile'd).

Deterministic noise: if the observation dict carries an integer `noise_seed`, the initial flow-matching noise is
drawn from numpy's PCG64(noise_seed). The same seed therefore gives the same x_1 for every configuration, which
makes closed-loop comparisons *paired* (same initial state, same simulator seed, same noise stream).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import pathlib
from typing import Optional

import numpy as np
import torch

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config
from openpi_client import base_policy as _base_policy

from fgvla.pi05_sampler import FGConfig, FGSampler

log = logging.getLogger("fgvla")


def load_plan(path: Optional[str]) -> Optional[torch.Tensor]:
    if not path:
        return None
    obj = torch.load(path, map_location="cpu")
    return obj["reuse"] if isinstance(obj, dict) else obj


def build_fg_config(args) -> FGConfig:
    reuse = load_plan(getattr(args, "plan", None))
    return FGConfig(
        num_steps=args.num_steps,
        prune_prefix=args.x1,
        prompt_bucket=args.prompt_bucket,
        hoist_time=args.x2,
        hoist_static=args.x3,
        reuse=reuse,
        reuse_mode=args.reuse_mode,
        validate_inputs=(args.compile == "none"),
    )


def load_policy(checkpoint_dir: str, config_name: str = "pi05_libero", device: str = "cuda"):
    """openpi policy with torch.compile disabled inside the model (we compile the sampler ourselves)."""
    train_cfg = _config.get_config(config_name)
    train_cfg = dataclasses.replace(train_cfg, model=dataclasses.replace(train_cfg.model, pytorch_compile_mode=None))
    pol = _policy_config.create_trained_policy(train_cfg, checkpoint_dir, pytorch_device=device)
    if not getattr(pol, "_is_pytorch_model", False):
        raise RuntimeError(f"{checkpoint_dir} is not a PyTorch checkpoint (model.safetensors missing).")
    return pol, train_cfg


def attach_sampler(pol, fg_cfg: FGConfig, compile_mode: str = "none", device: str = "cuda"):
    """Replace Policy._sample_actions with the FGSampler (eager or torch.compile'd)."""
    sampler = FGSampler(pol._model, fg_cfg).prepare(torch.device(device), bsize=1)
    fn = sampler.sample_actions
    if compile_mode != "none":
        torch._dynamo.config.cache_size_limit = 64  # noqa: SLF001
        fn = torch.compile(fn, mode=compile_mode, dynamic=False)
    pol._sample_actions = fn  # noqa: SLF001
    return sampler


class SeededPolicy(_base_policy.BasePolicy):
    """Pops `noise_seed` (int) from the request and feeds deterministic noise to the wrapped openpi Policy."""

    def __init__(self, pol: _policy.Policy, action_horizon: int, action_dim: int):
        self._pol = pol
        self._shape = (action_horizon, action_dim)

    def infer(self, obs: dict) -> dict:  # type: ignore[override]
        obs = dict(obs)
        seed = obs.pop("noise_seed", None)
        noise = None
        if seed is not None:
            rng = np.random.Generator(np.random.PCG64(int(seed)))
            noise = rng.standard_normal(self._shape).astype(np.float32)
        return self._pol.infer(obs, noise=noise)  # outputs are copied to host inside -> implicitly synced

    @property
    def metadata(self):
        return self._pol.metadata


def add_sampler_args(ap):
    ap.add_argument("--checkpoint", required=True, help="converted PyTorch checkpoint dir (model.safetensors)")
    ap.add_argument("--config-name", default="pi05_libero")
    ap.add_argument("--num-steps", type=int, default=10)
    ap.add_argument("--x1", action="store_true", help="prune masked prefix tokens (exact)")
    ap.add_argument("--prompt-bucket", type=int, default=48)
    ap.add_argument("--x2", action="store_true", help="hoist timestep-only computation (exact)")
    ap.add_argument("--x3", action="store_true", help="hoist observation-only computation (exact)")
    ap.add_argument("--plan", default=None, help="reuse plan .pt (from fgvla.schedules)")
    ap.add_argument("--reuse-mode", default="ungated", choices=["ungated", "gated"])
    ap.add_argument("--compile", default="none", choices=["none", "default", "reduce-overhead", "max-autotune"])
    return ap


def dump_run_meta(path: str, args, fg_cfg: FGConfig):
    meta = {"args": vars(args), "fg_config": fg_cfg.describe(), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(path).write_text(json.dumps(meta, indent=2, default=str))
```

### A.7 `fgvla/serve.py` — websocket 정책 서버 (openpi 프로토콜)

```python
"""Websocket policy server (openpi protocol) running pi0.5 with a chosen FGSampler configuration.

Example (exact stack, 10 steps, compiled):
  python -m fgvla.serve --checkpoint $CKPT --port 8001 --x1 --x2 --x3 --compile max-autotune
"""

import argparse
import logging
import time

import torch

from openpi.policies import libero_policy
from openpi.serving import websocket_policy_server

from fgvla.policy_utils import SeededPolicy, add_sampler_args, attach_sampler, build_fg_config, dump_run_meta, load_policy


def main():
    ap = add_sampler_args(argparse.ArgumentParser())
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--meta-out", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    torch.backends.cuda.matmul.allow_tf32 = True  # same as openpi (set_float32_matmul_precision("high"))

    pol, train_cfg = load_policy(args.checkpoint, args.config_name)
    fg_cfg = build_fg_config(args)
    attach_sampler(pol, fg_cfg, compile_mode=args.compile)
    policy = SeededPolicy(pol, train_cfg.model.action_horizon, train_cfg.model.action_dim)
    if args.meta_out:
        dump_run_meta(args.meta_out, args, fg_cfg)

    # warm-up (triggers torch.compile before the first real request)
    ex = libero_policy.make_libero_example()
    ex["prompt"] = "put both the alphabet soup and the tomato sauce in the basket"
    for i in range(args.warmup):
        t0 = time.time()
        policy.infer({**ex, "noise_seed": i})
        logging.info("warmup %d: %.1f ms", i, (time.time() - t0) * 1e3)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy, host="0.0.0.0", port=args.port, metadata=policy.metadata
    )
    logging.info("serving on port %d with %s", args.port, fg_cfg.describe())
    server.serve_forever()


if __name__ == "__main__":
    main()
```

### A.8 `fgvla/libero_eval.py` — LIBERO 클라이언트 (Python 3.8, LIBERO venv에서 실행)

```python
"""LIBERO closed-loop evaluation client (Python 3.8, LIBERO venv). Derived from openpi/examples/libero/main.py.

Differences from the openpi script (protocol is otherwise identical: 224x224 resize-with-pad, 180-degree flip,
replan every 5 steps, 10 settle steps, env seed 7, LIBERO's fixed initial states):
  * deterministic per-query `noise_seed` -> paired comparisons across configurations,
  * subsets of tasks / initial-state indices (for sharding over parallel workers and calibration splits),
  * one JSON line per episode, optional observation recording (for latency / redundancy analysis),
  * videos off by default.

Example:
  python fgvla/libero_eval.py --port 8001 --suite libero_10 --tasks 0 1 --ep-start 0 --ep-end 40 \
      --out results/libero/exact_all/libero_10_t0-1.jsonl
"""

import argparse
import collections
import json
import logging
import math
import os
import pathlib
import time

import numpy as np

from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
SUITE_CODE = {"libero_spatial": 1, "libero_object": 2, "libero_goal": 3, "libero_10": 4, "libero_90": 5}


def noise_seed(suite, task_id, episode, query):
    """Unique, configuration-independent seed for the flow-matching noise of one policy query."""
    return ((SUITE_CODE[suite] * 100 + task_id) * 1000 + episode) * 100000 + query


def quat2axisangle(quat):
    quat = quat.copy()
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def make_env(task, seed):
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=LIBERO_ENV_RESOLUTION,
                             camera_widths=LIBERO_ENV_RESOLUTION)
    env.seed(seed)  # also affects object placement on top of the fixed initial state
    return env


def preprocess(obs, size):
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, size, size))
    wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, size, size))
    state = np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))
    return img, wrist, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--suite", default="libero_10", choices=list(MAX_STEPS))
    ap.add_argument("--tasks", type=int, nargs="*", default=None, help="task ids (default: all)")
    ap.add_argument("--ep-start", type=int, default=0, help="first initial-state index (inclusive)")
    ap.add_argument("--ep-end", type=int, default=50, help="last initial-state index (exclusive)")
    ap.add_argument("--replan-steps", type=int, default=5)
    ap.add_argument("--resize", type=int, default=224)
    ap.add_argument("--num-steps-wait", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--seed-noise", type=int, default=1, help="1: deterministic noise_seed per query; 0: random")
    ap.add_argument("--noise-offset", type=int, default=0, help="added to every noise seed (seed-variance control)")
    ap.add_argument("--out", required=True, help="output JSONL (appended)")
    ap.add_argument("--record-dir", default=None, help="save every k-th query observation as .npz")
    ap.add_argument("--record-every", type=int, default=4)
    ap.add_argument("--video-dir", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task_ids = args.tasks if args.tasks else list(range(suite.n_tasks))
    max_steps = MAX_STEPS[args.suite]
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_keys = set()
    if out_path.exists():  # resume support: skip episodes already logged
        for line in out_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["suite"], r["task_id"], r["episode"]))
    if args.record_dir:
        pathlib.Path(args.record_dir).mkdir(parents=True, exist_ok=True)
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    for task_id in task_ids:
        task = suite.get_task(task_id)
        init_states = suite.get_task_init_states(task_id)
        env = make_env(task, args.seed)
        for ep in range(args.ep_start, min(args.ep_end, len(init_states))):
            if (args.suite, task_id, ep) in done_keys:
                continue
            np.random.seed(args.seed)
            env.reset()
            obs = env.set_init_state(init_states[ep])
            plan = collections.deque()
            t, q, done, err = 0, 0, False, None
            rtt, srv, frames = [], [], []
            t_ep = time.time()
            while t < max_steps + args.num_steps_wait:
                try:
                    if t < args.num_steps_wait:
                        obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                        t += 1
                        continue
                    img, wrist, state = preprocess(obs, args.resize)
                    if args.video_dir:
                        frames.append(img)
                    if not plan:
                        el = {"observation/image": img, "observation/wrist_image": wrist,
                              "observation/state": state, "prompt": str(task.language)}
                        if args.seed_noise:
                            el["noise_seed"] = noise_seed(args.suite, task_id, ep, q) + args.noise_offset
                        if args.record_dir and q % args.record_every == 0:
                            np.savez_compressed(
                                os.path.join(args.record_dir, "%s_t%02d_e%02d_q%03d.npz" % (args.suite, task_id, ep, q)),
                                image=img, wrist_image=wrist, state=state, prompt=str(task.language),
                                noise_seed=el.get("noise_seed", -1))
                        t0 = time.time()
                        res = client.infer(el)
                        rtt.append((time.time() - t0) * 1e3)
                        srv.append(float(res.get("server_timing", {}).get("infer_ms", float("nan"))))
                        chunk = res["actions"]
                        assert len(chunk) >= args.replan_steps
                        plan.extend(chunk[: args.replan_steps])
                        q += 1
                    obs, _, done, _ = env.step(plan.popleft().tolist())
                    if done:
                        break
                    t += 1
                except Exception as e:  # same behaviour as openpi: an exception ends the episode as a failure
                    err = repr(e)
                    logging.error("episode error: %s", err)
                    break
            rec = {"suite": args.suite, "task_id": task_id, "task": str(task.language), "episode": ep,
                   "success": bool(done), "env_steps": t, "queries": q, "error": err,
                   "rtt_ms_mean": float(np.mean(rtt)) if rtt else None,
                   "server_infer_ms_mean": float(np.nanmean(srv)) if srv else None,
                   "wall_s": time.time() - t_ep, "noise_offset": args.noise_offset}
            with open(out_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            logging.info("%s task %d ep %d success=%s steps=%d queries=%d", args.suite, task_id, ep, done, t, q)
            if args.video_dir and frames:
                import imageio
                pathlib.Path(args.video_dir).mkdir(parents=True, exist_ok=True)
                imageio.mimwrite(os.path.join(args.video_dir, "%s_t%02d_e%02d_%s.mp4" % (
                    args.suite, task_id, ep, "success" if done else "failure")), frames, fps=10)
        env.close()


if __name__ == "__main__":
    main()
```

### A.9 `fgvla/launch_eval.py` — 서버 S개 + 시뮬레이터 W개 병렬 오케스트레이터

```python
"""Run one configuration on LIBERO with S policy servers and W parallel simulator workers on a single GPU.

Work is split into units (suite, task, initial-state range) and scheduled dynamically over the W worker slots
(slot i talks to server i % S). Results: one JSONL per unit under <out-dir>/<name>/; clients resume from
existing lines, failed units are retried twice. Servers run in eager mode by default (accuracy runs); latency is
measured separately with fgvla.bench_latency.

Example:
  python -m fgvla.launch_eval --name exact_all --checkpoint $CKPT --server-args "--x1 --x2 --x3" \
      --suites libero_10 --ep-start 0 --ep-end 40 --num-servers 4 --workers 8 \
      --libero-python $OPENPI/examples/libero/.venv/bin/python --openpi-root $OPENPI
"""

import argparse
import glob
import json
import os
import pathlib
import shlex
import subprocess
import sys
import time
import urllib.request

FGVLA_ROOT = pathlib.Path(__file__).resolve().parents[1]
N_TASKS = {"libero_spatial": 10, "libero_object": 10, "libero_goal": 10, "libero_10": 10, "libero_90": 90}


def wait_healthy(port, procs, timeout=1800):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if any(p.poll() is not None for p in procs):
            raise RuntimeError("a policy server exited during start-up; see logs/")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(5)
    raise TimeoutError(f"server on port {port} not healthy after {timeout}s")


def count_lines(paths):
    n = s = 0
    for p in paths:
        for line in pathlib.Path(p).read_text().splitlines():
            if line.strip():
                n += 1
                s += json.loads(line)["success"]
    return n, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--server-args", default="", help="extra args for fgvla.serve, e.g. '--x1 --x2 --x3 --num-steps 5'")
    ap.add_argument("--suites", nargs="+", default=["libero_10"])
    ap.add_argument("--tasks", type=int, nargs="*", default=None)
    ap.add_argument("--ep-start", type=int, default=0)
    ap.add_argument("--ep-end", type=int, default=40)
    ap.add_argument("--chunk", type=int, default=10, help="initial states per work unit")
    ap.add_argument("--num-servers", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--base-port", type=int, default=8100)
    ap.add_argument("--libero-python", required=True)
    ap.add_argument("--openpi-root", required=True)
    ap.add_argument("--noise-offset", type=int, default=0)
    ap.add_argument("--record-dir", default=None)
    ap.add_argument("--record-every", type=int, default=4)
    ap.add_argument("--out-dir", default="results/libero")
    a = ap.parse_args()

    out = pathlib.Path(a.out_dir) / a.name
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    openpi = pathlib.Path(a.openpi_root).resolve()
    env_srv = dict(os.environ, PYTHONPATH=f"{FGVLA_ROOT}:{os.environ.get('PYTHONPATH', '')}")
    env_cli = dict(os.environ, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"), PYOPENGL_PLATFORM="egl",
                   MUJOCO_EGL_DEVICE_ID=os.environ.get("MUJOCO_EGL_DEVICE_ID", "0"),
                   PYTHONPATH=f"{openpi}/packages/openpi-client/src:{openpi}/third_party/libero")

    servers = []
    ports = [a.base_port + i for i in range(a.num_servers)]
    for i, port in enumerate(ports):
        cmd = [sys.executable, "-m", "fgvla.serve", "--checkpoint", a.checkpoint, "--port", str(port),
               "--meta-out", str(out / "server_meta.json"), *shlex.split(a.server_args)]
        servers.append(subprocess.Popen(cmd, stdout=open(logs / f"server_{i}.log", "w"), stderr=subprocess.STDOUT,
                                        env=env_srv, cwd=str(FGVLA_ROOT)))
        time.sleep(20)  # stagger model loading
    try:
        for port in ports:
            wait_healthy(port, servers)
        print(f"[{a.name}] {len(ports)} servers healthy", flush=True)

        units = []
        for suite in a.suites:
            for t in (a.tasks if a.tasks else range(N_TASKS[suite])):
                for e0 in range(a.ep_start, a.ep_end, a.chunk):
                    units.append((suite, t, e0, min(e0 + a.chunk, a.ep_end), 0))
        running = {}
        done_units, t_start = 0, time.time()
        while units or running:
            for slot in range(a.workers):
                if slot not in running and units:
                    suite, t, e0, e1, tries = units.pop(0)
                    path = out / f"{suite}_t{t:02d}_e{e0:02d}-{e1:02d}.jsonl"
                    cmd = [a.libero_python, str(FGVLA_ROOT / "fgvla" / "libero_eval.py"),
                           "--port", str(ports[slot % len(ports)]), "--suite", suite, "--tasks", str(t),
                           "--ep-start", str(e0), "--ep-end", str(e1), "--out", str(path),
                           "--noise-offset", str(a.noise_offset)]
                    if a.record_dir:
                        cmd += ["--record-dir", a.record_dir, "--record-every", str(a.record_every)]
                    lf = open(logs / f"client_{suite}_t{t:02d}_e{e0:02d}.log", "a")
                    running[slot] = (subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env_cli),
                                     (suite, t, e0, e1, tries))
            time.sleep(5)
            for slot in list(running):
                p, u = running[slot]
                if p.poll() is not None:
                    del running[slot]
                    if p.returncode != 0 and u[4] < 2:
                        units.append((*u[:4], u[4] + 1))
                        print(f"[{a.name}] unit {u[:4]} failed (rc={p.returncode}); retrying", flush=True)
                    else:
                        done_units += 1
                        n, s = count_lines(glob.glob(str(out / "*.jsonl")))
                        el = (time.time() - t_start) / 60
                        print(f"[{a.name}] units {done_units} | episodes {n} | success {s}/{n} "
                              f"({100 * s / max(n, 1):.1f}%) | {el:.1f} min", flush=True)
    finally:
        for p in servers:
            p.terminate()
        time.sleep(5)
        for p in servers:
            if p.poll() is None:
                p.kill()


if __name__ == "__main__":
    main()
```

### A.10 `fgvla/static_cost.py` — 분석 cost model (byte/FLOP, roofline 하한)

```python
"""Analytic per-step / per-inference cost model of pi0.5 (bytes moved and FLOPs) by dependency class.

No GPU or checkpoint is needed: parameter counts come from instantiating PI0Pytorch on the `meta` device.
Activation traffic other than attention K/V is ignored (it is < 2% of the weight traffic at batch 1).

Usage:
  python -m fgvla.static_cost --out results/static_cost.json
"""

import argparse
import collections
import json
import pathlib

import torch

from openpi.models import pi0_config
from openpi.models_pytorch import pi0_pytorch


def count_params():
    cfg = pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False, pytorch_compile_mode=None)
    with torch.device("meta"):
        m = pi0_pytorch.PI0Pytorch(cfg)
    m.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    n_par, n_bytes = collections.Counter(), collections.Counter()
    for name, p in m.named_parameters():
        if ".vision_tower." in name:
            c = "siglip"
        elif "multi_modal_projector" in name:
            c = "projector"
        elif "embed_tokens" in name:
            c = "vlm_embed_table"  # only gathered rows are read
        elif "gemma_expert.lm_head" in name:
            c = "unused_lm_head"  # never executed
        elif name.startswith("paligemma_with_expert.paligemma"):
            c = "vlm_llm"
        elif name.startswith("paligemma_with_expert.gemma_expert") and ".dense." in name:
            c = "expert_adarms"  # timestep-only
        elif name.startswith("paligemma_with_expert.gemma_expert"):
            c = "expert_core"  # state-dependent
        elif name.startswith("time_mlp"):
            c = "time_mlp"  # timestep-only
        else:
            c = "action_io"  # action_in_proj / action_out_proj (state-dependent)
        n_par[c] += p.numel()
        n_bytes[c] += p.numel() * p.element_size()
    ex = m.paligemma_with_expert.gemma_expert.config
    vlm = m.paligemma_with_expert.paligemma.config.text_config
    dims = dict(
        L=ex.num_hidden_layers, D=ex.head_dim, n_heads=ex.num_attention_heads, n_kv=ex.num_key_value_heads,
        W_exp=ex.hidden_size, W_vlm=vlm.hidden_size, H=cfg.action_horizon,
    )
    return dict(n_par), dict(n_bytes), dims


def kv_bytes_per_step(P, H, L, D, n_heads, n_kv, mode):
    """Attention K/V traffic of the action expert per denoising step (bf16)."""
    b = 2  # bytes per element
    g = n_heads // n_kv
    if mode == "reference":
        # torch.cat(prefix, suffix): read P, write P+H ; repeat_kv: read P+H, write g*(P+H);
        # QK^T and PV read the g*(P+H) expanded tensors. Same for K and V.
        per_tensor = n_kv * D * b * (P + (P + H) + (P + H) + g * (P + H) + g * (P + H))
    else:  # X3: prefix K/V read once by the matmuls, no concat, no expansion
        per_tensor = n_kv * D * b * (P + H)
    return 2 * per_tensor * L


HW = {  # datasheet peaks (dense BF16/FP16 tensor throughput, DRAM bandwidth); used only for lower bounds
    "H100 SXM (989 TFLOPS, 3.35 TB/s)": (989e12, 3.35e12),
    "H100 NVL (835 TFLOPS, 3.9 TB/s)": (835e12, 3.9e12),
    "Jetson AGX Thor (~258 TFLOPS FP16 dense, 273 GB/s)": (258e12, 273e9),
}


def per_inference(n_par, n_bytes, d, P, n_img, siglip_calls, num_steps, x2, x3):
    """Bytes and FLOPs of one inference, split into prefix and loop."""
    H, L = d["H"], d["L"]
    att_w = d["n_heads"] * d["D"]
    kv_write = P * L * 2 * d["n_kv"] * d["D"] * 2
    pre_bytes = siglip_calls * (n_bytes["siglip"] + n_bytes["projector"]) + n_bytes["vlm_llm"] + kv_write
    pre_flops = n_img * 2 * (n_par["siglip"] + n_par["projector"]) * 256 + 2 * n_par["vlm_llm"] * P + 4 * L * P * P * att_w
    w_core = n_bytes["expert_core"] + n_bytes["action_io"]
    w_time = n_bytes["expert_adarms"] + n_bytes["time_mlp"]
    kv = kv_bytes_per_step(P, H, L, d["D"], d["n_heads"], d["n_kv"], "static" if x3 else "reference")
    step_bytes = w_core + (0 if x2 else w_time) + kv
    step_flops = 2 * (n_par["expert_core"] + n_par["action_io"]) * H + 4 * L * H * (P + H) * att_w
    step_flops += 0 if x2 else 2 * (n_par["expert_adarms"] + n_par["time_mlp"])
    return {"prefix_bytes": pre_bytes, "prefix_flops": pre_flops,
            "loop_bytes": num_steps * step_bytes, "loop_flops": num_steps * step_flops}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-steps", type=int, default=10)
    ap.add_argument("--prefix-len", type=int, default=968, help="3x256 image tokens + 200 prompt tokens")
    ap.add_argument("--pruned-prefix-len", type=int, default=560, help="2x256 image tokens + 48 prompt tokens")
    ap.add_argument("--out", type=str, default="results/static_cost.json")
    a = ap.parse_args()

    n_par, n_bytes, d = count_params()
    MB = 1e6
    w_core = n_bytes["expert_core"] + n_bytes["action_io"]
    w_time = n_bytes["expert_adarms"] + n_bytes["time_mlp"]
    rows = {}
    for name, (P, x2, x3) in {
        "reference": (a.prefix_len, False, False),
        "X2 (hoist_time)": (a.prefix_len, True, False),
        "X3 (hoist_static)": (a.prefix_len, False, True),
        "X2+X3": (a.prefix_len, True, True),
        "X1+X2+X3": (a.pruned_prefix_len, True, True),
    }.items():
        kv = kv_bytes_per_step(P, d["H"], d["L"], d["D"], d["n_heads"], d["n_kv"], "static" if x3 else "reference")
        step = w_core + (0 if x2 else w_time) + kv
        rows[name] = dict(prefix_len=P, weights_core_MB=w_core / MB, weights_time_only_MB=(0 if x2 else w_time) / MB,
                          kv_MB=kv / MB, total_per_step_MB=step / MB)
    ref = rows["reference"]["total_per_step_MB"]
    for r in rows.values():
        r["ratio_vs_reference"] = r["total_per_step_MB"] / ref

    inf = {}
    for name, (P, n_img, calls, N, x2, x3) in {
        f"reference N={a.num_steps}": (a.prefix_len, 3, 3, a.num_steps, False, False),
        f"X1+X2+X3 N={a.num_steps}": (a.pruned_prefix_len, 2, 1, a.num_steps, True, True),
        "reference N=1": (a.prefix_len, 3, 3, 1, False, False),
        "X1+X2+X3 N=1": (a.pruned_prefix_len, 2, 1, 1, True, True),
    }.items():
        c = per_inference(n_par, n_bytes, d, P, n_img, calls, N, x2, x3)
        c["roofline_lower_bound_ms"] = {
            hw: 1e3 * (max(c["prefix_flops"] / fl, c["prefix_bytes"] / bw) + max(c["loop_flops"] / fl, c["loop_bytes"] / bw))
            for hw, (fl, bw) in HW.items()}
        inf[name] = c

    out = dict(params_M={k: v / 1e6 for k, v in n_par.items()}, weight_MB={k: v / MB for k, v in n_bytes.items()},
               dims=d, per_step=rows, per_inference=inf)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(out, indent=2))

    print("## Parameters (M) / weight bytes (MB)")
    for k in n_par:
        print(f"| {k:16s} | {n_par[k] / 1e6:9.2f} | {n_bytes[k] / MB:9.1f} |")
    print("\n## Action-expert memory traffic per denoising step (MB, bf16 activations)")
    print("| variant | P | core weights | time-only weights | attention K/V | total | vs ref |")
    print("|---|---|---|---|---|---|---|")
    for k, r in rows.items():
        print(f"| {k} | {r['prefix_len']} | {r['weights_core_MB']:.0f} | {r['weights_time_only_MB']:.0f} | "
              f"{r['kv_MB']:.0f} | {r['total_per_step_MB']:.0f} | {r['ratio_vs_reference']:.2f} |")
    ai = (2 * (n_par["expert_core"] + n_par["action_io"]) * d["H"]) / (rows["reference"]["total_per_step_MB"] * MB)
    print(f"\narithmetic intensity of one reference step ~ {ai:.1f} FLOP/byte (memory-bound if << ridge point)")
    print("\n## One inference: bytes / FLOPs and roofline LOWER BOUNDS (analytic, not measurements)")
    hws = list(HW)
    print("| config | prefix GB | prefix TFLOP | loop GB | loop TFLOP | " + " | ".join(f"LB {h.split(' (')[0]} (ms)" for h in hws) + " |")
    print("|---" * (5 + len(hws)) + "|")
    for k, c in inf.items():
        lbs = " | ".join(f"{c['roofline_lower_bound_ms'][h]:.1f}" for h in hws)
        print(f"| {k} | {c['prefix_bytes'] / 1e9:.2f} | {c['prefix_flops'] / 1e12:.2f} | {c['loop_bytes'] / 1e9:.2f} | "
              f"{c['loop_flops'] / 1e12:.3f} | {lbs} |")
    tf = rows["reference"]["weights_time_only_MB"] / rows["reference"]["total_per_step_MB"]
    print(f"\ntime-only share of per-step traffic (reference): {tf:.1%}")


if __name__ == "__main__":
    main()
```

### A.11 `fgvla/bench_latency.py` — 격리된 batch-1 latency 벤치마크 (eager/compiled)

```python
"""Isolated batch-1 latency benchmark of pi0.5 sampler configurations (no simulator, no network).

Config grammar (space separated list):  <flags>[:N=<steps>][:plan=<plan.pt>]
  flags: base (untouched openpi code) | replica (re-implemented path, all options off) | any combination of
         x1, x2, x3 written together, e.g. x2, x1x3, x1x2x3
Examples:
  base  base:N=5  x1  x2  x3  x1x2x3  x1x2x3:N=1  x1x2x3:plan=plans/selective_rho50.pt

Timing: CUDA events around one full `sample_actions` call (prefix + denoising loop) on GPU-resident inputs,
after warm-up; repeated `--repeats` times in interleaved order; median/p10/p90 over all samples.
The prefix (SigLIP + PaliGemma KV build) and the denoising loop (given a cached prefix) are also timed
separately (for `base` the loop is timed with the bit-exact re-implementation, since openpi has no loop-only entry).

Usage:
  python -m fgvla.bench_latency --checkpoint $CKPT --records data/records/calib --modes eager compiled \
      --compile-mode max-autotune --configs base x1 x2 x3 x1x2x3 base:N=5 x1x2x3:N=5 --out results/latency.csv
"""

import argparse
import csv
import pathlib
import time

import numpy as np
import torch

from fgvla.common import list_records, load_bundle, make_batch, noise_for
from fgvla.pi05_sampler import FGConfig, FGSampler
from fgvla.schedules import frac


def parse_config(spec: str, compiled: bool) -> tuple[str, FGConfig, float]:
    parts = spec.split(":")
    flags, n, plan_path = parts[0], 10, None
    for p in parts[1:]:
        k, v = p.split("=", 1)
        if k == "N":
            n = int(v)
        elif k == "plan":
            plan_path = v
        else:
            raise ValueError(f"unknown option {k} in {spec}")
    plan = torch.load(plan_path)["reuse"] if plan_path else None
    cfg = FGConfig(num_steps=n, reuse=plan, validate_inputs=not compiled)
    if flags == "replica":
        cfg.force_custom_path = True
    elif flags != "base":
        cfg.prune_prefix = "x1" in flags
        cfg.hoist_time = "x2" in flags
        cfg.hoist_static = "x3" in flags
    cf = (n / 10.0) * (frac(plan) if plan is not None else 1.0)
    return spec, cfg, cf


class Timer:
    def __init__(self, cuda: bool):
        self.cuda = cuda

    def __call__(self, fn):
        if self.cuda:
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            out = fn()
            e1.record()
            torch.cuda.synchronize()
            return out, e0.elapsed_time(e1)
        t0 = time.perf_counter()
        out = fn()
        return out, (time.perf_counter() - t0) * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint")
    ap.add_argument("--config-name", default="pi05_libero")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--records", default="data/records/calib")
    ap.add_argument("--n-obs", type=int, default=16, help="distinct observations cycled during timing")
    ap.add_argument("--configs", nargs="+", default=["base", "replica", "x1", "x2", "x3", "x1x2x3"])
    ap.add_argument("--modes", nargs="+", default=["eager"], choices=["eager", "compiled"])
    ap.add_argument("--compile-mode", default="max-autotune",
                    choices=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="results/latency.csv")
    a = ap.parse_args()
    torch._dynamo.config.cache_size_limit = 64  # noqa: SLF001

    bundle = load_bundle(a)
    dev = bundle.device
    cuda = dev.type == "cuda"
    timer = Timer(cuda)
    files = [None] * a.n_obs if a.tiny else list_records(a.records, a.n_obs)
    batches = []
    for i in range(len(files)):
        obs, seeds, _ = make_batch(bundle, files[i:i + 1])
        batches.append((obs, noise_for(seeds, bundle.H, bundle.A, dev)))

    # reference outputs (eager, base) for numerical comparison
    base_s = FGSampler(bundle.model, FGConfig()).prepare(dev, 1)
    ref_out = [base_s.sample_actions(dev, o, noise=n.clone()).clone() for o, n in batches]

    rows = []
    for mode in a.modes:
        compiled = mode == "compiled"
        entries = []
        for spec in a.configs:
            name, cfg, cfrac = parse_config(spec, compiled)
            s = FGSampler(bundle.model, cfg).prepare(dev, 1)
            # loop-only timing needs the re-implemented path; for `base` this is the bit-exact replica
            ls = s if not cfg.is_baseline else FGSampler(
                bundle.model, FGConfig(num_steps=cfg.num_steps, force_custom_path=True)).prepare(dev, 1)
            fn, pfn, lfn = s.sample_actions, s.encode_prefix, ls.sample_from_prefix
            if compiled:
                fn = torch.compile(fn, mode=a.compile_mode, dynamic=False)
                pfn = torch.compile(pfn, mode=a.compile_mode, dynamic=False)
                lfn = torch.compile(lfn, mode=a.compile_mode, dynamic=False)
            pres = [s.encode_prefix(o) for o, _ in batches]  # eager prefix outputs reused by loop timing
            t0 = time.time()
            for w in range(a.warmup):  # warm-up (+ compilation)
                o, n = batches[w % len(batches)]
                fn(dev, o, noise=n.clone())
                pfn(o)
                if lfn is not None:
                    try:
                        lfn(dev, pres[w % len(batches)], n.clone())
                    except Exception as ex:  # e.g. a compiler limitation with cache objects as inputs
                        print(f"[{mode}] {name}: loop-only timing disabled ({type(ex).__name__}); "
                              "loop will be estimated as e2e - prefix", flush=True)
                        lfn = None
            if cuda:
                torch.cuda.synchronize()
            print(f"[{mode}] {name}: warm-up/compile {time.time() - t0:.1f}s", flush=True)
            # numerical check vs eager base
            diffs = []
            for (o, n), r in zip(batches, ref_out):
                out = fn(dev, o, noise=n.clone()).clone()
                d = out[:, :5, :7].float() - r[:, :5, :7].float()
                diffs.append((d.norm() / r[:, :5, :7].float().norm()).item())
            entries.append(dict(name=name, cfg=cfg, cfrac=cfrac, fn=fn, pfn=pfn, lfn=lfn, pres=pres, e2e=[], pre=[], loop=[],
                                rel_diff=float(np.mean(diffs)), max_rel_diff=float(np.max(diffs))))
        for rep in range(a.repeats):  # interleaved repeats reduce clock/thermal drift bias
            for e in entries:
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                for it in range(a.iters):
                    o, n = batches[it % len(batches)]
                    _, ms = timer(lambda: e["fn"](dev, o, noise=n))
                    e["e2e"].append(ms)
                for it in range(a.iters):
                    o, n = batches[it % len(batches)]
                    _, ms = timer(lambda: e["pfn"](o))
                    e["pre"].append(ms)
                    if e["lfn"] is not None:
                        _, ms = timer(lambda: e["lfn"](dev, e["pres"][it % len(batches)], n))
                        e["loop"].append(ms)
                e["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9 if cuda else float("nan")
        for e in entries:
            e2e, pre, lp = np.asarray(e["e2e"]), np.asarray(e["pre"]), np.asarray(e["loop"])
            loop_method = "measured" if len(lp) else "e2e-minus-prefix"
            if not len(lp):
                lp = np.asarray([np.median(e2e) - np.median(pre)])
            loop = np.median(lp)
            c = e["cfg"]
            rows.append({
                "config": e["name"], "mode": mode if not compiled else f"compiled:{a.compile_mode}",
                "num_steps": c.num_steps, "x1": c.prune_prefix, "x2": c.hoist_time, "x3": c.hoist_static,
                "plan_compute_fraction": round(e["cfrac"] / (c.num_steps / 10.0), 4),
                "compute_fraction_vs_N10": round(e["cfrac"], 4),
                "e2e_ms_median": np.median(e2e), "e2e_ms_p10": np.percentile(e2e, 10),
                "e2e_ms_p90": np.percentile(e2e, 90), "prefix_ms_median": np.median(pre),
                "loop_ms_median": loop, "loop_ms_p90": np.percentile(lp, 90), "per_step_ms": loop / c.num_steps,
                "loop_method": loop_method,
                "rel_diff_vs_base_eager": e["rel_diff"], "max_rel_diff_vs_base_eager": e["max_rel_diff"],
                "peak_mem_gb": e["peak_mem_gb"], "n_samples": len(e2e),
                "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
            })
            r = rows[-1]
            print(f"{r['mode']:24s} {r['config']:40s} e2e={r['e2e_ms_median']:7.2f}ms prefix={r['prefix_ms_median']:6.2f} "
                  f"loop={r['loop_ms_median']:6.2f} step={r['per_step_ms']:5.2f} reldiff={r['rel_diff_vs_base_eager']:.1e}")
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
```

### A.12 `fgvla/redundancy.py` — step 간 중복 + single-unit sensitivity 분석, heatmap

```python
"""Fine-grained redundancy analysis of the pi0.5 action expert across denoising steps.

For every unit u = (step k, layer l, sub-layer s in {attn, mlp}) it measures, on calibration observations:
  rel_change[k,l,s]  = ||b_k - b_{k-1}|| / ||b_k||     (b = branch output before the adaRMS gate)
  cos[k,l,s]         = cos(b_k, b_{k-1})
  contrib[k,l,s]     = ||g_k * b_k|| / ||residual_k||   (how strongly the branch moves the residual stream)
  sensitivity[k,l,s] = rel. L2 error of the executed action chunk when ONLY unit (k,l,s) is reused
                       (single-unit ablation, same prefix and noise; k >= 1)

Usage:
  python -m fgvla.redundancy --checkpoint $CKPT --records data/records/calib --n-obs 64 --batch 16 \
      --out results/redundancy
  python -m fgvla.redundancy --tiny --n-obs 4 --batch 2 --out /tmp/red   # CPU smoke test
"""

import argparse
import pathlib
import time

import numpy as np
import torch

from fgvla.common import action_errors, list_records, load_bundle, make_batch, noise_for, save_json
from fgvla.pi05_sampler import ATTN, MLP, FGConfig, FGSampler


class BranchStats:
    def __init__(self, N, L):
        self.prev = {}
        z = lambda: np.zeros((N, L, 2))  # noqa: E731
        self.rel, self.cos, self.contrib, self.cnt = z(), z(), z(), z()
        self.cnt_contrib = z()

    def __call__(self, event, **kw):
        if event != "branch":
            return
        k, l, s = kw["step"], kw["layer"], kw["sub"]
        b = kw["out"].float().flatten(1)  # [B, H*W]
        g = kw["gate"].float()
        r = kw["resid"].float().flatten(1)
        gb = (kw["out"].float() * g).flatten(1)
        self.contrib[k, l, s] += (gb.norm(dim=1) / r.norm(dim=1).clamp_min(1e-8)).sum().item()
        self.cnt_contrib[k, l, s] += b.shape[0]
        if (l, s) in self.prev:
            p = self.prev[(l, s)]
            self.rel[k, l, s] += ((b - p).norm(dim=1) / b.norm(dim=1).clamp_min(1e-8)).sum().item()
            self.cos[k, l, s] += torch.nn.functional.cosine_similarity(b, p, dim=1).sum().item()
            self.cnt[k, l, s] += b.shape[0]
        self.prev[(l, s)] = b

    def reset_prev(self):
        self.prev = {}

    def result(self):
        c = np.maximum(self.cnt, 1)
        rel, cos = self.rel / c, self.cos / c
        rel[0], cos[0] = np.nan, np.nan  # undefined at the first step
        return {"rel_change": rel, "cos": cos, "contrib": self.contrib / np.maximum(self.cnt_contrib, 1)}


def plot_heatmaps(res: dict, out_dir: pathlib.Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for key, title, cmap in [("rel_change", "relative change vs previous step", "viridis"),
                             ("cos", "cosine similarity vs previous step", "magma"),
                             ("contrib", "branch contribution ||g*b|| / ||h||", "viridis"),
                             ("sensitivity", "single-unit reuse sensitivity (rel. action error)", "inferno")]:
        if key not in res:
            continue
        arr = np.asarray(res[key], dtype=float)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
        for ax, s, name in [(axes[0], ATTN, "attention"), (axes[1], MLP, "MLP")]:
            data = arr[:, :, s].T  # layers x steps
            im = ax.imshow(data, aspect="auto", origin="lower", cmap=cmap)
            ax.set_xlabel("denoising step k")
            ax.set_ylabel("layer l")
            ax.set_xticks(range(data.shape[1]))
            ax.set_yticks(range(0, data.shape[0], 2 if data.shape[0] > 10 else 1))
            ax.set_title(f"{name}: {title}", fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.savefig(out_dir / f"heatmap_{key}.png", dpi=160)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint")
    ap.add_argument("--config-name", default="pi05_libero")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--records", default="data/records/calib")
    ap.add_argument("--split", default="calib", choices=["calib", "heldout", "all"])
    ap.add_argument("--n-obs", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--num-steps", type=int, default=10)
    ap.add_argument("--no-sensitivity", action="store_true")
    ap.add_argument("--out", default="results/redundancy")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    bundle = load_bundle(a)
    dev = bundle.device
    files = [None] * a.n_obs if a.tiny else list_records(a.records, a.n_obs, split=None if a.split == "all" else a.split)
    base_cfg = dict(num_steps=a.num_steps, prune_prefix=not a.tiny, hoist_time=True, hoist_static=True)
    base = FGSampler(bundle.model, FGConfig(**base_cfg)).prepare(dev, a.batch)
    L = base.L
    stats = BranchStats(a.num_steps, L)
    sens = np.zeros((a.num_steps, L, 2))
    sens[0] = np.nan
    n_seen, t0 = 0, time.time()
    for i in range(0, len(files), a.batch):
        chunk = files[i:i + a.batch]
        obs, seeds, _ = make_batch(bundle, chunk)
        noise = noise_for(seeds, bundle.H, bundle.A, dev)
        pre = base.encode_prefix(obs)
        base.recorder = stats
        stats.reset_prev()
        ref = base.sample_from_prefix(dev, pre, noise.clone())
        base.recorder = None
        if not a.no_sensitivity:
            for k in range(1, a.num_steps):
                for l in range(L):
                    for s in (ATTN, MLP):
                        plan = torch.zeros(a.num_steps, L, 2, dtype=torch.bool)
                        plan[k, l, s] = True
                        smp = FGSampler(bundle.model, FGConfig(**base_cfg, reuse=plan))
                        smp._grid_cache, smp._time_cache = base._grid_cache, base._time_cache  # share constants
                        out_a = smp.sample_from_prefix(dev, pre, noise.clone())
                        sens[k, l, s] += action_errors(out_a, ref)["rel_l2_mean"] * len(chunk)
        n_seen += len(chunk)
        print(f"[redundancy] {n_seen}/{len(files)} obs, {time.time() - t0:.0f}s", flush=True)
    res = stats.result()
    if not a.no_sensitivity:
        res["sensitivity"] = sens / max(n_seen, 1)
    res["meta"] = {"n_obs": n_seen, "num_steps": a.num_steps, "layers": L, "base_cfg": base_cfg}
    save_json(str(out / "redundancy.json"), res)
    try:
        plot_heatmaps(res, out)
    except ImportError:
        print("matplotlib missing: skipped heatmaps (pip install matplotlib)")
    # concise text summary for the report
    rel = np.asarray(res["rel_change"])
    print("mean rel_change per step (attn, mlp):")
    for k in range(1, a.num_steps):
        print(f"  k={k}: {np.nanmean(rel[k, :, ATTN]):.3f}  {np.nanmean(rel[k, :, MLP]):.3f}")


if __name__ == "__main__":
    main()
```

### A.13 `fgvla/schedules.py` — 재사용 plan 생성 (periodic/uniform/selective/random)

```python
"""Build static reuse plans (bool [N, L, 2]) for a target compute fraction rho of the state-dependent
sub-layer cost at N steps (rho = 1 -> nothing reused).

Families (all at the same N, so they differ only in *where* computation is skipped):
  periodic  : EfficientVLA-style. Every sub-layer is recomputed at steps k % r == 0 and reused otherwise.
  uniform   : layer-strided. At each step k >= 1 a rotating subset of layers reuses its branches.
  selective : ours. Units ranked by single-unit sensitivity per unit cost; greedily reused until the budget
              is met, with a staleness cap (a unit cannot be reused more than --max-stale times in a row).
  random    : control. Random units under the same budget and staleness cap.
The coarse-grained baseline (fewer steps) is not a plan: run it with --num-steps.

Cost weights default to the bf16 weight bytes of one attention (q,k,v,o + prefix K/V read) vs one MLP block of
the pi0.5 action expert: 10.4 MB vs 25.2 MB -> w_attn=0.29, w_mlp=0.71.

Usage:
  python -m fgvla.schedules --redundancy results/redundancy/redundancy.json --rhos 0.7 0.5 0.4 0.3 0.2 --out plans
"""

import argparse
import json
import pathlib

import numpy as np
import torch

from fgvla.pi05_sampler import ATTN, MLP

W_ATTN, W_MLP = 0.29, 0.71


def unit_cost(s: int) -> float:
    return W_ATTN if s == ATTN else W_MLP


def total_cost(N: int, L: int) -> float:
    return N * L * (W_ATTN + W_MLP)


def frac(plan: torch.Tensor) -> float:
    N, L, _ = plan.shape
    saved = plan[..., ATTN].sum().item() * W_ATTN + plan[..., MLP].sum().item() * W_MLP
    return 1.0 - saved / total_cost(N, L)


def periodic(N: int, L: int, r: int, subs=(ATTN, MLP)) -> torch.Tensor:
    plan = torch.zeros(N, L, 2, dtype=torch.bool)
    for k in range(1, N):
        if k % r != 0:
            for s in subs:
                plan[k, :, s] = True
    return plan


def _column_ok(plan, l, s, max_stale):
    """A cached branch may be reused at most `max_stale` consecutive steps before it must be recomputed."""
    run = 0
    for kk in range(1, plan.shape[0]):
        run = run + 1 if bool(plan[kk, l, s]) else 0
        if run > max_stale:
            return False
    return True


def greedy(order, N, L, rho, max_stale):
    plan = torch.zeros(N, L, 2, dtype=torch.bool)
    budget = (1.0 - rho) * total_cost(N, L)
    saved = 0.0
    for (k, l, s) in order:
        if saved >= budget - 1e-9:
            break
        if k == 0:
            continue
        plan[k, l, s] = True
        if not _column_ok(plan, l, s, max_stale):
            plan[k, l, s] = False
            continue
        saved += unit_cost(s)
    return plan


def selective(sens: np.ndarray, rho: float, max_stale: int) -> torch.Tensor:
    N, L, _ = sens.shape
    units = [(k, l, s) for k in range(1, N) for l in range(L) for s in (ATTN, MLP)]
    units.sort(key=lambda u: sens[u] / unit_cost(u[2]))
    return greedy(units, N, L, rho, max_stale)


def random_plan(N: int, L: int, rho: float, max_stale: int, seed: int) -> torch.Tensor:
    units = [(k, l, s) for k in range(1, N) for l in range(L) for s in (ATTN, MLP)]
    rng = np.random.default_rng(seed)
    rng.shuffle(units)
    return greedy([tuple(u) for u in units], N, L, rho, max_stale)


def uniform(N: int, L: int, rho: float) -> torch.Tensor:
    """Layer-strided control: spread round((1-rho)*N*L) reused layers (attn+MLP together) evenly over steps
    1..N-1, rotating which layers are reused so that no layer is skipped twice in a row unless unavoidable."""
    plan = torch.zeros(N, L, 2, dtype=torch.bool)
    U = int(round((1.0 - rho) * N * L))
    U = max(0, min(U, (N - 1) * L))
    base, extra = divmod(U, N - 1)
    offset = 0
    for k in range(1, N):
        n_k = base + (1 if k - 1 < extra else 0)
        for j in range(n_k):
            plan[k, (offset + j) % L, :] = True
        offset = (offset + n_k) % L
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--redundancy", required=True)
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.7, 0.5, 0.4, 0.3, 0.2])
    ap.add_argument("--max-stale", type=int, default=3)
    ap.add_argument("--random-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="plans")
    a = ap.parse_args()
    red = json.loads(pathlib.Path(a.redundancy).read_text())
    sens = np.nan_to_num(np.asarray(red["sensitivity"], dtype=float), nan=np.inf)
    N, L, _ = sens.shape
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def save(name, plan, family, rho):
        f = frac(plan)
        torch.save({"reuse": plan, "family": family, "rho_target": rho, "compute_fraction": f}, out / f"{name}.pt")
        tgt = "  -  " if rho is None else f"{rho:.2f}"
        print(f"{name:28s} target={tgt} achieved compute fraction={f:.3f} reused units={int(plan.sum())}")

    for r in (2, 3, 4):
        save(f"periodic_r{r}", periodic(N, L, r), "periodic", 1.0 / r)
        save(f"periodic_mlp_r{r}", periodic(N, L, r, subs=(MLP,)), "periodic_mlp", None)
    for rho in a.rhos:
        tag = f"{int(round(rho * 100)):02d}"
        save(f"selective_rho{tag}", selective(sens, rho, a.max_stale), "selective", rho)
        save(f"uniform_rho{tag}", uniform(N, L, rho), "uniform", rho)
        for sd in a.random_seeds:
            save(f"random_rho{tag}_s{sd}", random_plan(N, L, rho, a.max_stale, sd), "random", rho)


if __name__ == "__main__":
    main()
```

### A.14 `fgvla/offline_eval.py` — offline fidelity (ODE 기준 오차, gripper flip)

```python
"""Offline fidelity of coarse- vs fine-grained compute reduction on held-out LIBERO observations.

For each observation and its recorded noise seed (paired across configs) it computes action chunks for:
  ref_ode : N=--ref-steps Euler steps (default 50)  -> numerical reference of the learned flow ODE
  base10  : N=10, exact stack                       -> deployment baseline
  coarse  : N in --coarse (exact stack)
  plans   : every plan in --plans-dir (N=10 + exact stack + reuse plan)
Metrics (executed part of the chunk = first 5 actions x 7 dims, normalised action space):
  err_vs_ode, err_vs_base10 : relative L2 error (mean, p90)
  grip_flip                 : fraction of executed actions whose gripper command sign differs from base10

Usage:
  python -m fgvla.offline_eval --checkpoint $CKPT --records data/records/calib --split heldout --n-obs 128 \
      --plans-dir plans --out results/offline/fidelity.csv
"""

import argparse
import csv
import glob
import pathlib
import time

import numpy as np
import torch

from fgvla.common import EXEC_STEPS, action_errors, list_records, load_bundle, make_batch, noise_for, unnormalize
from fgvla.pi05_sampler import FGConfig, FGSampler
from fgvla.schedules import frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint")
    ap.add_argument("--config-name", default="pi05_libero")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--records", default="data/records/calib")
    ap.add_argument("--split", default="heldout", choices=["calib", "heldout", "all"])
    ap.add_argument("--n-obs", type=int, default=128)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ref-steps", type=int, default=50)
    ap.add_argument("--coarse", type=int, nargs="+", default=[10, 5, 4, 3, 2, 1])
    ap.add_argument("--plans-dir", default="plans")
    ap.add_argument("--out", default="results/offline/fidelity.csv")
    a = ap.parse_args()

    bundle = load_bundle(a)
    dev = bundle.device
    files = [None] * a.n_obs if a.tiny else list_records(a.records, a.n_obs, split=None if a.split == "all" else a.split)
    x1 = not a.tiny
    configs = {"ref_ode": (a.ref_steps, None)}
    for n in a.coarse:
        configs[f"coarse_N{n}"] = (n, None)
    for p in sorted(glob.glob(str(pathlib.Path(a.plans_dir) / "*.pt"))):
        configs[pathlib.Path(p).stem] = (10, torch.load(p)["reuse"])
    samplers = {name: FGSampler(bundle.model, FGConfig(num_steps=n, prune_prefix=x1, hoist_time=True,
                                                       hoist_static=True, reuse=plan)).prepare(dev, a.batch)
                for name, (n, plan) in configs.items()}
    acc = {name: {"ode": [], "base": [], "flip": []} for name in configs}
    t0 = time.time()
    for i in range(0, len(files), a.batch):
        chunk = files[i:i + a.batch]
        obs, seeds, _ = make_batch(bundle, chunk)
        noise = noise_for(seeds, bundle.H, bundle.A, dev)
        pre = samplers["ref_ode"].encode_prefix(obs)
        outs = {name: s.sample_from_prefix(dev, pre, noise.clone()) for name, s in samplers.items()}
        base = outs["coarse_N10"]
        g_base = np.sign(unnormalize(bundle, base)[:, :EXEC_STEPS, 6])
        for name, o in outs.items():
            acc[name]["ode"].append(action_errors(o, outs["ref_ode"])["per_sample"])
            acc[name]["base"].append(action_errors(o, base)["per_sample"])
            g = np.sign(unnormalize(bundle, o)[:, :EXEC_STEPS, 6])
            acc[name]["flip"].append((g != g_base).mean(axis=1))
        print(f"[offline] {min(i + a.batch, len(files))}/{len(files)} obs, {time.time() - t0:.0f}s", flush=True)

    rows = []
    for name, (n, plan) in configs.items():
        ode = np.concatenate(acc[name]["ode"])
        bse = np.concatenate(acc[name]["base"])
        flp = np.concatenate(acc[name]["flip"])
        if plan is not None:
            fam = name.split("_rho")[0].split("_r")[0]
            cfrac = frac(plan)
        else:
            fam = "coarse" if name.startswith("coarse") else "reference"
            cfrac = n / 10.0
        rows.append({"config": name, "family": fam, "num_steps": n, "compute_fraction_vs_N10": round(cfrac, 4),
                     "err_vs_ode_mean": ode.mean(), "err_vs_ode_p90": np.quantile(ode, 0.9),
                     "err_vs_base10_mean": bse.mean(), "err_vs_base10_p90": np.quantile(bse, 0.9),
                     "grip_flip_rate": flp.mean(), "n_obs": len(ode)})
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in sorted(rows, key=lambda r: (r["family"], -r["compute_fraction_vs_N10"])):
        print(f"{r['config']:26s} frac={r['compute_fraction_vs_N10']:.2f} err_ode={r['err_vs_ode_mean']:.4f} "
              f"err_base={r['err_vs_base10_mean']:.4f} flip={r['grip_flip_rate']:.4f}")


if __name__ == "__main__":
    main()
```

### A.15 `fgvla/analyze.py` — 성공률·CI·McNemar·latency·그림 종합

```python
"""Aggregate closed-loop LIBERO results, latency and offline fidelity into tables + figures.

  * success rate per configuration and suite with Wilson 95% CIs
  * paired comparison with the baseline on identical (suite, task, initial state, noise seeds): McNemar exact test
  * Pareto plot (latency vs success), fidelity-vs-compute plot, latency anatomy plot

Usage:
  python -m fgvla.analyze --libero-dir results/libero --baseline base \
      --latency results/latency_*.csv --latency-mode compiled:max-autotune \
      --map base=base exact_all=x1x2x3 coarse_N5=x1x2x3:N=5 ... \
      --offline results/offline/fidelity.csv --out results/summary
"""

import argparse
import csv
import glob
import json
import math
import pathlib
from collections import defaultdict

import numpy as np


def wilson(s, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = s / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value on discordant pairs b (base ok, cfg fail) and c (base fail, cfg ok)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load_libero(root):
    res = defaultdict(dict)  # name -> {(suite, task, ep): success}
    for d in sorted(pathlib.Path(root).iterdir()):
        if not d.is_dir():
            continue
        for f in glob.glob(str(d / "*.jsonl")):
            for line in pathlib.Path(f).read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    res[d.name][(r["suite"], r["task_id"], r["episode"])] = bool(r["success"])
    return res


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libero-dir", default="results/libero")
    ap.add_argument("--baseline", default="base")
    ap.add_argument("--latency", nargs="*", default=[], help="one or more CSVs from fgvla.bench_latency")
    ap.add_argument("--latency-mode", default=None, help="e.g. eager or compiled:max-autotune")
    ap.add_argument("--map", nargs="*", default=[], help="libero_run_name=bench_config_spec")
    ap.add_argument("--offline", default=None)
    ap.add_argument("--out", default="results/summary")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    res = load_libero(a.libero_dir) if pathlib.Path(a.libero_dir).exists() else {}
    lat = {}
    for path in a.latency:
        for r in read_csv(path):
            if a.latency_mode is None or r["mode"] == a.latency_mode:
                lat[r["config"]] = r  # later files override earlier ones for the same config
    name2spec = dict(m.split("=", 1) for m in a.map)

    if res:
        suites = sorted({k[0] for v in res.values() for k in v})
        lines.append("## Closed-loop LIBERO success (%, Wilson 95% CI, n episodes)\n")
        lines.append("| config | " + " | ".join(suites) + " | all |")
        lines.append("|---" * (len(suites) + 2) + "|")
        for name, d in res.items():
            cells = []
            for s in suites + ["all"]:
                vals = [v for k, v in d.items() if s == "all" or k[0] == s]
                if not vals:
                    cells.append("-")
                    continue
                lo, hi = wilson(sum(vals), len(vals))
                cells.append(f"{100 * np.mean(vals):.1f} [{100 * lo:.1f},{100 * hi:.1f}] (n={len(vals)})")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        if a.baseline in res:
            base = res[a.baseline]
            lines.append(f"\n## Paired comparison vs `{a.baseline}` (same suite/task/initial state/noise seeds)\n")
            lines.append("| config | matched n | base SR | cfg SR | delta (pp) | b (base ok, cfg fail) | c (base fail, cfg ok) | McNemar p |")
            lines.append("|---|---|---|---|---|---|---|---|")
            for name, d in res.items():
                if name == a.baseline:
                    continue
                keys = sorted(set(d) & set(base))
                if not keys:
                    continue
                b = sum(base[k] and not d[k] for k in keys)
                c = sum((not base[k]) and d[k] for k in keys)
                sb, sc = np.mean([base[k] for k in keys]), np.mean([d[k] for k in keys])
                lines.append(f"| {name} | {len(keys)} | {100 * sb:.1f} | {100 * sc:.1f} | {100 * (sc - sb):+.1f} | "
                             f"{b} | {c} | {mcnemar_exact(b, c):.3f} |")

    if lat:
        lines.append(f"\n## Latency (batch 1, mode = {a.latency_mode or 'all'}; ms, median)\n")
        lines.append("| config | N | x1 | x2 | x3 | compute frac. | e2e | prefix | loop | per step | speedup e2e | rel. diff vs base |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        ref = lat.get("base")
        for k, r in lat.items():
            sp = float(ref["e2e_ms_median"]) / float(r["e2e_ms_median"]) if ref else float("nan")
            lines.append(f"| {k} | {r['num_steps']} | {r['x1']} | {r['x2']} | {r['x3']} | {float(r['compute_fraction_vs_N10']):.2f} | "
                         f"{float(r['e2e_ms_median']):.1f} | {float(r['prefix_ms_median']):.1f} | {float(r['loop_ms_median']):.1f} | "
                         f"{float(r['per_step_ms']):.2f} | {sp:.2f}x | {float(r['rel_diff_vs_base_eager']):.1e} |")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None
    if plt is not None and res and lat and name2spec:
        fig, ax = plt.subplots(figsize=(6.4, 4.4), constrained_layout=True)
        for name, spec in name2spec.items():
            if name not in res or spec not in lat:
                continue
            vals = list(res[name].values())
            s, n = sum(vals), len(vals)
            lo, hi = wilson(s, n)
            x = float(lat[spec]["e2e_ms_median"])
            ax.errorbar(x, 100 * s / n, yerr=[[100 * (s / n - lo)], [100 * (hi - s / n)]], fmt="o", capsize=3)
            ax.annotate(name, (x, 100 * s / n), textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax.set_xlabel(f"end-to-end latency, ms ({a.latency_mode or 'mode n/a'})")
        ax.set_ylabel("LIBERO success rate (%)")
        ax.grid(alpha=0.3)
        fig.savefig(out / "pareto_latency_success.png", dpi=170)
        plt.close(fig)
    if plt is not None and a.offline:
        rows = read_csv(a.offline)
        fam = defaultdict(list)
        for r in rows:
            if r["family"] in ("reference",):
                continue
            fam[r["family"]].append((float(r["compute_fraction_vs_N10"]), float(r["err_vs_ode_mean"])))
        fig, ax = plt.subplots(figsize=(6.4, 4.4), constrained_layout=True)
        for f, pts in sorted(fam.items()):
            pts = sorted(pts)
            xs = sorted({p[0] for p in pts})
            ys = [np.mean([p[1] for p in pts if p[0] == x]) for x in xs]  # average random seeds
            ax.plot(xs, ys, "o-", label=f)
        ax.set_xlabel("compute fraction of the denoising loop (vs N=10)")
        ax.set_ylabel("rel. L2 error of executed actions vs ODE reference")
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
        fig.savefig(out / "fidelity_vs_compute.png", dpi=170)
        plt.close(fig)
        lines.append("\n## Offline fidelity (held-out observations)\n")
        lines.append("| config | family | N | compute frac. | err vs ODE (mean) | err vs base10 (mean) | gripper flips |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in sorted(rows, key=lambda r: (r["family"], -float(r["compute_fraction_vs_N10"]))):
            lines.append(f"| {r['config']} | {r['family']} | {r['num_steps']} | {float(r['compute_fraction_vs_N10']):.2f} | "
                         f"{float(r['err_vs_ode_mean']):.4f} | {float(r['err_vs_base10_mean']):.4f} | {float(r['grip_flip_rate']):.4f} |")
    if plt is not None and lat:
        names = list(lat)
        fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(names)), 4), constrained_layout=True)
        pre = [float(lat[k]["prefix_ms_median"]) for k in names]
        loop = [float(lat[k]["loop_ms_median"]) for k in names]
        ax.bar(names, pre, label="prefix (SigLIP + PaliGemma)")
        ax.bar(names, loop, bottom=pre, label="denoising loop")
        ax.set_ylabel("ms (median)")
        ax.tick_params(axis="x", rotation=60, labelsize=7)
        ax.legend(fontsize=8)
        fig.savefig(out / "latency_anatomy.png", dpi=170)
        plt.close(fig)

    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}/summary.md and figures")


if __name__ == "__main__":
    main()
```

### A.16 `fgvla/gr00t_fast.py` — (Track B) GR00T N1.7 action head 의존성 기반 loop

```python
"""Dependency-aware denoising loop for the GR00T N1.7 action head (Gr00tN1d7ActionHead + AlternateVLDiT).

Same decomposition as for pi0.5:
  (a) timestep-only    : DiT timestep encoder, AdaLayerNorm modulation of every block, output modulation
                         (proj_out_1), sinusoidal time encoding of the action encoder            -> X2 (precompute)
  (b) observation-only : cross-attention K/V of the VL tokens (identical at every step), image / non-image
                         masks, prepared attention masks, action position embeddings          -> X3 (once/call)
  (c) state-dependent  : action encoder MLPs, query/self-attention/FF of every block, decoder  -> (optional reuse)
NVIDIA's own Thor TensorRT "optimized" profile applies (a) and the cross-K/V part of (b)
(scripts/deployment/trt/export_onnx_n1d7.py: CachedCrossKVDiT, save_action_head_constants); this module is a
PyTorch port used to measure each part separately on a GPU and to add cross-step reuse on top.

Supported path: no RTC inpainting and no strict action padding mask (the released N1.7 LIBERO checkpoints).
Install with:  Gr00tFastHead(policy.model.action_head, ...).install()
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import torch
from torch import Tensor
import torch.nn.functional as F

ATTN, FF = 0, 1


@dataclasses.dataclass
class G2Config:
    hoist_time: bool = False
    hoist_static: bool = False
    num_steps: Optional[int] = None  # None -> head.num_inference_timesteps (4 for N1.7)
    reuse: Optional[Tensor] = None  # bool [num_steps, n_blocks, 2]


def _swish(x):
    return x * torch.sigmoid(x)


class Gr00tFastHead:
    def __init__(self, head, cfg: G2Config):
        self.head = head
        self.dit = head.model
        self.cfg = cfg
        self.N = cfg.num_steps or head.num_inference_timesteps
        self.blocks = list(self.dit.transformer_blocks)
        self.nb = len(self.blocks)
        plan = cfg.reuse if cfg.reuse is not None else torch.zeros(self.N, self.nb, 2, dtype=torch.bool)
        if tuple(plan.shape) != (self.N, self.nb, 2) or bool(plan[0].any()):
            raise ValueError("reuse must be [num_steps, n_blocks, 2] with reuse[0] all False")
        self._plan = plan.cpu().bool().tolist()
        self._any_reuse = bool(plan.any())
        self._tconst = {}
        self._orig = None
        try:  # same SDPA backend context as BasicTransformerBlock (a no-op except on DGX Spark sm121)
            from gr00t.model.modules.dit import _sdpa_context
        except Exception:  # outside the GR00T env (unit tests)
            from contextlib import nullcontext as _sdpa_context
        self._sdpa_context = _sdpa_context

    # ------------------------------------------------------------------ helpers
    def _t_disc(self, k: int) -> int:
        return int(k / float(self.N) * self.head.num_timestep_buckets)

    def _cross_mask_for(self, idx: int, image_attention_mask, non_image_attention_mask):
        if idx % (2 * self.dit.attend_text_every_n_blocks) == 0:
            return non_image_attention_mask
        return image_attention_mask

    @torch.no_grad()
    def time_constants(self, device, bsize: int, H_act: int, act_dtype):
        key = (str(device), bsize, H_act, act_dtype)
        if key not in self._tconst:
            steps = []
            for k in range(self.N):
                ts = torch.full((bsize,), self._t_disc(k), device=device)
                temb = self.dit.timestep_encoder(ts)
                ada = [blk.norm1.linear(blk.norm1.silu(temb)).chunk(2, dim=1) for blk in self.blocks]
                out_shift, out_scale = self.dit.proj_out_1(F.silu(temb)).chunk(2, dim=1)
                tau = self.head.action_encoder.pos_encoding(ts.unsqueeze(1).expand(-1, H_act)).to(dtype=act_dtype)
                steps.append({"ts": ts, "temb": temb, "ada": ada, "out": (out_shift, out_scale), "tau": tau})
            self._tconst[key] = steps
        return self._tconst[key]

    def _action_features(self, actions, k_ts, embodiment_id, tau):
        enc = self.head.action_encoder
        if tau is None:
            return enc(actions, k_ts, embodiment_id)
        a_emb = enc.W1(actions, embodiment_id)  # same ops as MultiEmbodimentActionEncoder.forward
        x = torch.cat([a_emb, tau.to(dtype=a_emb.dtype)], dim=-1)
        x = _swish(enc.W2(x, embodiment_id))
        return enc.W3(x, embodiment_id)

    def _sdpa_ctx(self):
        return self._sdpa_context()

    def _prep_mask(self, attn, mask, S, B):
        if mask is None:
            return None
        m = attn.prepare_attention_mask(mask, S, B)
        return m.view(B, attn.heads, -1, m.shape[-1])

    def _cross_kv(self, attn, enc):
        B = enc.shape[0]
        if attn.norm_cross:
            enc = attn.norm_encoder_hidden_states(enc)
        key, value = attn.to_k(enc), attn.to_v(enc)
        hd = key.shape[-1] // attn.heads
        key = key.view(B, -1, attn.heads, hd).transpose(1, 2)
        value = value.view(B, -1, attn.heads, hd).transpose(1, 2)
        if attn.norm_k is not None:
            key = attn.norm_k(key)
        return key, value

    def _cross_attn_cached(self, attn, hs, key, value, mask4):
        """AttnProcessor2_0 math with precomputed K/V and prepared mask."""
        B = hs.shape[0]
        hd = key.shape[-1]
        q = attn.to_q(hs).view(B, -1, attn.heads, hd).transpose(1, 2)
        if attn.norm_q is not None:
            q = attn.norm_q(q)
        with self._sdpa_ctx():
            o = F.scaled_dot_product_attention(q, key, value, attn_mask=mask4, dropout_p=0.0, is_causal=False)
        o = o.transpose(1, 2).reshape(B, -1, attn.heads * hd).to(q.dtype)
        o = attn.to_out[1](attn.to_out[0](o))
        if attn.residual_connection:
            o = o + hs
        return o / attn.rescale_output_factor

    # ------------------------------------------------------------------ main loop
    @torch.no_grad()
    def get_action_with_features(self, backbone_features, state_features, embodiment_id, backbone_output,
                                 action_input, options=None, noise: Optional[Tensor] = None):
        head, dit, cfg = self.head, self.dit, self.cfg
        if head.config.strict_action_padding_mask or "action" in action_input:
            raise NotImplementedError("strict action padding masks / RTC are not supported by Gr00tFastHead")
        vl = backbone_features
        B, device = vl.shape[0], vl.device
        H = head.action_horizon
        actions = noise if noise is not None else torch.randn(
            size=(B, H, head.action_dim), dtype=vl.dtype, device=device)
        dt = 1.0 / self.N
        vel_strength = torch.ones_like(actions)
        image_mask = backbone_output.image_mask
        bb_mask = backbone_output.backbone_attention_mask
        img_m, txt_m = image_mask & bb_mask, (~image_mask) & bb_mask
        tconst = self.time_constants(device, B, H, head.action_encoder.W1.W.dtype) if cfg.hoist_time else None
        cross_kv, masks4, pos_embs = {}, {}, None
        if cfg.hoist_static:
            for idx, blk in enumerate(self.blocks):
                if idx % 2 == 0:
                    cross_kv[idx] = self._cross_kv(blk.attn1, vl.contiguous())
                    masks4[idx] = self._prep_mask(blk.attn1, self._cross_mask_for(idx, img_m, txt_m),
                                                  vl.shape[1], B)
            if head.config.add_pos_embed:
                pos_embs = head.position_embedding(torch.arange(H, dtype=torch.long, device=device)).unsqueeze(0)
        cache = [[None, None] for _ in range(self.nb)]
        for k in range(self.N):
            t_disc = self._t_disc(k)
            ts = torch.full(size=(B,), fill_value=t_disc, device=device)
            tc = tconst[k] if tconst is not None else None
            af = self._action_features(actions, ts, embodiment_id, tc["tau"] if tc else None)
            if head.config.add_pos_embed:
                pe = pos_embs if pos_embs is not None else head.position_embedding(
                    torch.arange(af.shape[1], dtype=torch.long, device=device)).unsqueeze(0)
                af = af + pe
            hs = torch.cat((state_features, af), dim=1).contiguous()
            temb = tc["temb"] if tc else dit.timestep_encoder(ts)
            for idx, blk in enumerate(self.blocks):
                plan = self._plan[k][idx] if self._any_reuse else (False, False)
                # --- attention sub-block (AdaLayerNorm -> attn1 -> residual)
                if plan[ATTN] and cache[idx][ATTN] is not None:
                    attn_out = cache[idx][ATTN]
                else:
                    if tc:
                        scale, shift = tc["ada"][idx]
                        nh = blk.norm1.norm(hs) * (1 + scale[:, None]) + shift[:, None]
                    else:
                        nh = blk.norm1(hs, temb)
                    if blk.pos_embed is not None:
                        nh = blk.pos_embed(nh)
                    if idx % 2 == 1:  # self-attention block (state-dependent K/V)
                        with self._sdpa_ctx():
                            attn_out = blk.attn1(nh, encoder_hidden_states=None, attention_mask=None)
                    elif cfg.hoist_static:
                        attn_out = self._cross_attn_cached(blk.attn1, nh, *cross_kv[idx], masks4[idx])
                    else:
                        with self._sdpa_ctx():
                            attn_out = blk.attn1(nh, encoder_hidden_states=vl.contiguous(),
                                                 attention_mask=self._cross_mask_for(idx, img_m, txt_m))
                    if blk.final_dropout:
                        attn_out = blk.final_dropout(attn_out)
                    cache[idx][ATTN] = attn_out
                hs = attn_out + hs
                if hs.ndim == 4:
                    hs = hs.squeeze(1)
                # --- feed-forward sub-block
                if plan[FF] and cache[idx][FF] is not None:
                    ff_out = cache[idx][FF]
                else:
                    ff_out = blk.ff(blk.norm3(hs))
                    cache[idx][FF] = ff_out
                hs = ff_out + hs
                if hs.ndim == 4:
                    hs = hs.squeeze(1)
            if tc:
                shift, scale = tc["out"]
            else:
                shift, scale = dit.proj_out_1(F.silu(temb)).chunk(2, dim=1)
            hs = dit.norm_out(hs) * (1 + scale[:, None]) + shift[:, None]
            model_output = dit.proj_out_2(hs)
            pred = head.action_decoder(model_output, embodiment_id)
            actions = actions + dt * pred[:, -H:] * vel_strength
        from transformers.feature_extraction_utils import BatchFeature

        return BatchFeature(data={"action_pred": actions, "backbone_features": vl, "state_features": state_features})

    # ------------------------------------------------------------------ monkey-patching
    def install(self):
        """Route head.get_action_with_features through this object (keeps the original for uninstall)."""
        self._orig = self.head.get_action_with_features
        fast = self

        def patched(*args, **kwargs):
            return fast.get_action_with_features(*args, **kwargs)

        self.head.get_action_with_features = patched
        return self

    def uninstall(self):
        if self._orig is not None:
            self.head.get_action_with_features = self._orig
```

### A.17 `fgvla/gr00t_bench.py` — (Track B) GR00T latency anatomy 벤치마크

```python
"""GR00T N1.7 (LIBERO checkpoint) latency anatomy and denoising-loop variants. Run inside the Isaac-GR00T env:

  cd $GR00T && uv run python $FGVLA/fgvla/gr00t_bench.py --gr00t-root $GR00T \
      --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10 --dataset-path demo_data/libero_demo \
      --configs orig x2 x3 x2x3 orig:N=2 orig:N=1 x2x3:N=2 --out $FGVLA/results/gr00t_latency.csv

Config grammar: <orig|x2|x3|x2x3>[:N=<steps>][:plan=<plan.pt>]  (plans: bool [N, n_blocks, 2])
Times one policy.get_action call (preprocessing + backbone + action head, no RPC) and, via CUDA-event wrappers,
the backbone and the action head separately. Noise is re-seeded before every call so outputs are comparable.
"""

import argparse
import csv
import pathlib
import sys
import time
from copy import deepcopy

import numpy as np
import torch


def parse(spec):
    parts = spec.split(":")
    flags, n, plan = parts[0], None, None
    for p in parts[1:]:
        k, v = p.split("=", 1)
        n = int(v) if k == "N" else n
        plan = torch.load(v)["reuse"] if k == "plan" else plan
    return flags, n, plan


class CudaTimer:
    def __init__(self):
        self.samples = []

    def wrap(self, fn):
        def inner(*a, **kw):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            out = fn(*a, **kw)
            e1.record()
            self._pending.append((e0, e1))
            return out
        self._pending = []
        return inner

    def flush(self):
        torch.cuda.synchronize()
        self.samples += [a.elapsed_time(b) for a, b in self._pending]
        self._pending = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gr00t-root", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--dataset-path", default="demo_data/libero_demo")
    ap.add_argument("--embodiment-tag", default="LIBERO_PANDA")
    ap.add_argument("--traj-ids", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--n-obs", type=int, default=16)
    ap.add_argument("--configs", nargs="+", default=["orig", "x2", "x3", "x2x3", "orig:N=2", "orig:N=1"])
    ap.add_argument("--compile", default="none", choices=["none", "max-autotune", "reduce-overhead"])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", default="results/gr00t_latency.csv")
    a = ap.parse_args()
    root = pathlib.Path(a.gr00t_root).resolve()
    sys.path[:0] = [str(root), str(root / "scripts" / "deployment"), str(pathlib.Path(__file__).resolve().parents[1])]
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from standalone_inference_script import prepare_observation_data

    from fgvla.gr00t_fast import G2Config, Gr00tFastHead

    tag = EmbodimentTag.resolve(a.embodiment_tag)
    policy = Gr00tPolicy(embodiment_tag=tag, model_path=a.model_path, device="cuda")
    head = policy.model.action_head
    n_default = head.num_inference_timesteps
    modality = policy.get_modality_config()
    loader = LeRobotEpisodeLoader(dataset_path=a.dataset_path, modality_configs=modality)
    mc = deepcopy(loader.modality_configs)
    mc.pop("action")
    obs_list = []
    for tid in a.traj_ids:
        traj = loader[tid]
        for step in range(0, len(traj), a.stride):
            obs_list.append(prepare_observation_data(traj, step, mc, tag, loader))
    obs_list = obs_list[: a.n_obs]
    print(f"{len(obs_list)} observations, default denoising steps = {n_default}", flush=True)

    orig_gawf = head.get_action_with_features
    orig_backbone_fwd = policy.model.backbone.forward
    rows, ref_actions = [], None
    for spec in a.configs:
        flags, n, plan = parse(spec)
        head.get_action_with_features = orig_gawf
        head.num_inference_timesteps = n or n_default
        fast = None
        if flags != "orig":
            fast = Gr00tFastHead(head, G2Config(hoist_time="x2" in flags, hoist_static="x3" in flags,
                                                num_steps=n or n_default, reuse=plan)).install()
        if a.compile != "none":
            head.get_action_with_features = torch.compile(head.get_action_with_features, mode=a.compile)
        t_bb, t_ah = CudaTimer(), CudaTimer()
        policy.model.backbone.forward = t_bb.wrap(orig_backbone_fwd)
        ah_fn = head.get_action_with_features
        head.get_action_with_features = t_ah.wrap(ah_fn)
        acts, e2e = [], []
        for it in range(a.warmup + a.iters):
            obs = obs_list[it % len(obs_list)]
            torch.manual_seed(1234 + it % len(obs_list))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            action, _ = policy.get_action(obs)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1e3
            if it < a.warmup:
                t_bb._pending, t_ah._pending = [], []
                continue
            t_bb.flush()
            t_ah.flush()
            e2e.append(dt_ms)
            if it - a.warmup < len(obs_list):
                acts.append(np.concatenate([np.asarray(v).reshape(-1) for v in action.values()]))
        policy.model.backbone.forward = orig_backbone_fwd
        if fast is not None:
            fast.uninstall()
        acts = np.stack(acts)
        if ref_actions is None and flags == "orig" and n is None:
            ref_actions = acts
        rel = float(np.linalg.norm(acts - ref_actions) / np.linalg.norm(ref_actions)) if ref_actions is not None else float("nan")
        rows.append({"config": spec, "compile": a.compile, "num_steps": n or n_default,
                     "e2e_ms_median": np.median(e2e), "e2e_ms_p90": np.percentile(e2e, 90),
                     "backbone_ms_median": np.median(t_bb.samples), "action_head_ms_median": np.median(t_ah.samples),
                     "action_head_share": np.median(t_ah.samples) / np.median(e2e), "rel_diff_vs_orig": rel,
                     "gpu": torch.cuda.get_device_name(0)})
        r = rows[-1]
        print(f"{spec:28s} e2e={r['e2e_ms_median']:7.2f} backbone={r['backbone_ms_median']:6.2f} "
              f"head={r['action_head_ms_median']:6.2f} ({100 * r['action_head_share']:.0f}%) rel={rel:.1e}", flush=True)
    head.num_inference_timesteps = n_default
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
```

### A.18 `tests/__init__.py` — 빈 파일

```python
# (empty file)
```

### A.19 `tests/tiny_pi05.py` — CPU 테스트용 작은 랜덤 π0.5 (실제 openpi/transformers 코드 경로)

```python
"""Build a tiny, randomly initialised openpi PI0Pytorch (pi0.5 variant) for CPU unit tests.

Only the sizes are shrunk; every code path (SigLIP -> PaliGemma prefix -> KV cache -> adaRMS action expert) is the
real openpi/transformers code with the openpi `transformers_replace` patch applied.
"""

import torch
from torch import nn

import openpi.models.gemma as _gemma
import openpi.models_pytorch.gemma_pytorch as _gp
from openpi.models import pi0_config
from openpi.models import model as _model
from openpi.models_pytorch import pi0_pytorch
from transformers import PaliGemmaConfig
from transformers.models.auto import CONFIG_MAPPING

_ORIG_GET_CONFIG = _gemma.get_config


def _tiny_get_config(variant):
    if variant == "gemma_2b":
        return _gemma.Config(width=64, depth=3, mlp_dim=128, num_heads=8, num_kv_heads=1, head_dim=16)
    if variant == "gemma_300m":
        return _gemma.Config(width=32, depth=3, mlp_dim=64, num_heads=8, num_kv_heads=1, head_dim=16)
    return _ORIG_GET_CONFIG(variant)


class _TinyConfigMapping(dict):
    def __getitem__(self, key):
        if key == "paligemma":
            return lambda: PaliGemmaConfig(
                vision_config=dict(
                    model_type="siglip_vision_model",
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    patch_size=14,
                    image_size=224,
                    vision_use_head=False,
                )
            )
        return CONFIG_MAPPING[key]


def build_tiny_pi05(seed: int = 0, action_horizon: int = 10):
    torch.manual_seed(seed)
    _gemma.get_config = _tiny_get_config
    _gp.CONFIG_MAPPING = _TinyConfigMapping()
    try:
        cfg = pi0_config.Pi0Config(
            pi05=True, action_horizon=action_horizon, discrete_state_input=False, pytorch_compile_mode=None
        )
        model = pi0_pytorch.PI0Pytorch(cfg)
    finally:
        _gemma.get_config = _ORIG_GET_CONFIG
        _gp.CONFIG_MAPPING = CONFIG_MAPPING
    pg = model.paligemma_with_expert.paligemma
    # vision hidden (32) -> text width (64); gemma_pytorch hard-codes projection_dim=2048 for the real model
    pg.model.multi_modal_projector.linear = nn.Linear(32, 64)
    # random init everywhere (HF zero-inits the adaRMS dense layers, which would make every gate 0)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.05)
    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    model.eval()
    return model, cfg


def make_observation(cfg, batch: int = 1, prompt_len: int = 17, seed: int = 0, mask_third_camera: bool = True):
    g = torch.Generator().manual_seed(seed)
    imgs = {
        k: torch.randint(0, 256, (batch, 224, 224, 3), generator=g, dtype=torch.uint8)
        for k in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    }
    if mask_third_camera:
        imgs["right_wrist_0_rgb"].zero_()
    masks = {
        "base_0_rgb": torch.ones(batch, dtype=torch.bool),
        "left_wrist_0_rgb": torch.ones(batch, dtype=torch.bool),
        "right_wrist_0_rgb": torch.full((batch,), not mask_third_camera, dtype=torch.bool),
    }
    tokens = torch.zeros(batch, cfg.max_token_len, dtype=torch.long)
    tokens[:, :prompt_len] = torch.randint(1, 1000, (batch, prompt_len), generator=g)
    tmask = torch.zeros(batch, cfg.max_token_len, dtype=torch.bool)
    tmask[:, :prompt_len] = True
    data = {
        "image": imgs,
        "image_mask": masks,
        "state": torch.randn(batch, cfg.action_dim, generator=g),
        "tokenized_prompt": tokens,
        "tokenized_prompt_mask": tmask,
    }
    return _model.Observation.from_dict(data)
```

### A.20 `tests/test_pi05_equivalence.py` — π0.5 sampler 동치성 테스트 (CPU)

```python
"""Equivalence tests for FGSampler on a tiny random pi0.5 (CPU).

  T1  custom path with every option off  == original openpi sample_actions   (bit-exact)
  T2  X2 (hoist_time)                    == original                         (bit-exact)
  T3  X3 (hoist_static)                  ~= original                         (bf16 round-off only)
  T4  X1 (prune_prefix)                  ~= original                         (bf16 round-off only)
  T5  X1+X2+X3                           ~= original
  T6  reuse plan: all-False plan == no plan; non-trivial plan changes output; reuse[0] must be False
  T7  coarse N=5 runs and differs from N=10
"""

import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tests.tiny_pi05 import build_tiny_pi05, make_observation  # noqa: E402
from fgvla.pi05_sampler import FGConfig, FGSampler, plan_compute_fraction  # noqa: E402
from openpi.models_pytorch import pi0_pytorch as _pi0  # noqa: E402


def run(model, cfg, obs, noise):
    s = FGSampler(model, cfg)
    return s.sample_actions(torch.device("cpu"), obs, noise=noise.clone())


def main():
    torch.set_num_threads(4)
    model, mcfg = build_tiny_pi05()
    obs = make_observation(mcfg, batch=2)
    noise = torch.randn(2, mcfg.action_horizon, mcfg.action_dim, generator=torch.Generator().manual_seed(1))
    ref = _pi0.PI0Pytorch.sample_actions(model, torch.device("cpu"), obs, noise=noise.clone(), num_steps=10)
    print("ref norm", ref.norm().item())

    def report(name, out, exact):
        d = (out - ref).abs().max().item()
        rel = ((out - ref).norm() / ref.norm()).item()
        ok = (d == 0.0) if exact else (rel < 2e-2)
        print(f"{name:34s} max|d|={d:.3e} rel={rel:.3e} -> {'OK' if ok else 'FAIL'}")
        assert ok, name

    report("T1 custom path, all off", run(model, FGConfig(force_custom_path=True), obs, noise), exact=True)
    report("T2 X2 hoist_time", run(model, FGConfig(hoist_time=True), obs, noise), exact=True)
    report("T3 X3 hoist_static", run(model, FGConfig(hoist_static=True), obs, noise), exact=False)
    report("T4 X1 prune_prefix", run(model, FGConfig(prune_prefix=True), obs, noise), exact=False)
    report(
        "T5 X1+X2+X3",
        run(model, FGConfig(prune_prefix=True, hoist_time=True, hoist_static=True), obs, noise),
        exact=False,
    )

    L = len(model.paligemma_with_expert.gemma_expert.model.layers)
    zero_plan = torch.zeros(10, L, 2, dtype=torch.bool)
    out0 = run(model, FGConfig(hoist_time=True, reuse=zero_plan), obs, noise)
    assert torch.equal(out0, run(model, FGConfig(hoist_time=True), obs, noise)), "T6a all-False plan must be a no-op"
    plan = zero_plan.clone()
    plan[1::2, :, 1] = True  # reuse every MLP at odd steps
    out1 = run(model, FGConfig(hoist_time=True, hoist_static=True, reuse=plan), obs, noise)
    base_x = run(model, FGConfig(hoist_time=True, hoist_static=True), obs, noise)
    rel = ((out1 - base_x).norm() / base_x.norm()).item()
    print(f"T6b reuse(odd-step MLPs) rel={rel:.3e} compute_frac={plan_compute_fraction(plan):.3f}")
    assert rel > 1e-7, "T6b non-trivial plan should change the output"
    try:
        bad = zero_plan.clone()
        bad[0, 0, 0] = True
        FGSampler(model, FGConfig(reuse=bad))
        raise AssertionError("T6c should have raised")
    except ValueError:
        print("T6c reuse[0] validation OK")
    # gated vs ungated reuse differ only when a cached branch is reused
    out_g = run(model, FGConfig(hoist_time=True, hoist_static=True, reuse=plan, reuse_mode="gated"), obs, noise)
    print(f"T6d gated vs ungated reuse rel diff={((out_g - out1).norm() / out1.norm()).item():.3e}")

    ref5 = _pi0.PI0Pytorch.sample_actions(model, torch.device("cpu"), obs, noise=noise.clone(), num_steps=5)
    out5 = run(model, FGConfig(num_steps=5, hoist_time=True, hoist_static=True, prune_prefix=True), obs, noise)
    print(f"T7 N=5 vs N=10 rel={((ref5 - ref).norm() / ref.norm()).item():.3e}; "
          f"N=5 exact-stack vs N=5 original rel={((out5 - ref5).norm() / ref5.norm()).item():.3e}")
    # T8 torch.compile (CPU inductor) of the full exact stack + a reuse plan: must trace and match eager
    s8 = FGSampler(model, FGConfig(prune_prefix=True, hoist_time=True, hoist_static=True, reuse=plan,
                                   validate_inputs=False)).prepare(torch.device("cpu"), bsize=2)
    eager8 = s8.sample_actions(torch.device("cpu"), obs, noise=noise.clone())
    comp = torch.compile(s8.sample_actions, mode="default", dynamic=False)
    out8 = comp(torch.device("cpu"), obs, noise=noise.clone())
    out8b = comp(torch.device("cpu"), obs, noise=noise.clone())
    rel8 = ((out8 - eager8).norm() / eager8.norm()).item()
    print(f"T8 torch.compile vs eager rel={rel8:.3e}; repeat-call identical={torch.equal(out8, out8b)}")
    assert rel8 < 2e-2
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
```

### A.21 `tests/test_gr00t_equivalence.py` — GR00T fast head 동치성 테스트 (CPU, 실제 DiT 모듈)

```python
"""Equivalence test of Gr00tFastHead against GR00T N1.7's real AlternateVLDiT / encoder modules (tiny, CPU).

The reference loop below is copied from Gr00tN1d7ActionHead.get_action_with_features (standard path: no RTC,
no action mask) so the test does not need the full GR00T environment (only diffusers + the two module files).
Run with:  python tests/test_gr00t_equivalence.py --gr00t-root /path/to/Isaac-GR00T
"""

import argparse
import importlib.util
import pathlib
import sys
import types

import torch
from torch import nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from fgvla.gr00t_fast import G2Config, Gr00tFastHead  # noqa: E402


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reference_loop(head, vl, state_features, emb_id, bo, noise):
    """Verbatim logic of Gr00tN1d7ActionHead.get_action_with_features (no action mask, no RTC)."""
    actions = noise.clone()
    B, device = vl.shape[0], vl.device
    dt = 1.0 / head.num_inference_timesteps
    vel_strength = torch.ones_like(actions)
    for t in range(head.num_inference_timesteps):
        t_cont = t / float(head.num_inference_timesteps)
        t_discretized = int(t_cont * head.num_timestep_buckets)
        timesteps_tensor = torch.full(size=(B,), fill_value=t_discretized, device=device)
        action_features = head.action_encoder(actions, timesteps_tensor, emb_id)
        if head.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            action_features = action_features + head.position_embedding(pos_ids).unsqueeze(0)
        sa_embs = torch.cat((state_features, action_features), dim=1)
        model_output = head.model(hidden_states=sa_embs, encoder_hidden_states=vl, timestep=timesteps_tensor,
                                  image_mask=bo.image_mask, backbone_attention_mask=bo.backbone_attention_mask,
                                  hidden_attention_mask=None)
        pred = head.action_decoder(model_output, emb_id)
        actions = actions + dt * pred[:, -head.action_horizon:] * vel_strength
    return actions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gr00t-root", required=True)
    a = ap.parse_args()
    root = pathlib.Path(a.gr00t_root)
    dit_mod = load(root / "gr00t/model/modules/dit.py", "g_dit")
    mlp_mod = load(root / "gr00t/model/modules/embodiment_conditioned_mlp.py", "g_mlp")
    torch.manual_seed(0)
    inner, hidden, act_dim, H, S, n_emb = 16, 12, 6, 5, 9, 2
    dit = dit_mod.AlternateVLDiT(num_attention_heads=2, attention_head_dim=8, output_dim=hidden, num_layers=4,
                                 dropout=0.0, final_dropout=True, positional_embeddings=None, norm_type="ada_norm",
                                 interleave_self_attention=True, cross_attention_dim=24,
                                 attend_text_every_n_blocks=2).eval()
    head = types.SimpleNamespace(
        model=dit,
        action_encoder=mlp_mod.MultiEmbodimentActionEncoder(act_dim, inner, n_emb),
        action_decoder=mlp_mod.CategorySpecificMLP(n_emb, hidden, hidden, act_dim),
        position_embedding=nn.Embedding(64, inner),
        config=types.SimpleNamespace(strict_action_padding_mask=False, add_pos_embed=True),
        action_horizon=H, action_dim=act_dim, num_inference_timesteps=4, num_timestep_buckets=1000,
    )
    with torch.no_grad():
        for m in (head.action_encoder, head.action_decoder, head.position_embedding, dit):
            for p in m.parameters():
                p.normal_(0, 0.2)
    B = 2
    vl = torch.randn(B, S, 24)
    state = torch.randn(B, 1, inner)
    emb_id = torch.tensor([0, 1])
    image_mask = torch.zeros(B, S, dtype=torch.bool)
    image_mask[:, :5] = True
    bo = types.SimpleNamespace(image_mask=image_mask, backbone_attention_mask=torch.ones(B, S, dtype=torch.bool))
    noise = torch.randn(B, H, act_dim)
    with torch.no_grad():
        ref = reference_loop(head, vl, state, emb_id, bo, noise)

    def run(cfg):
        f = Gr00tFastHead(head, cfg)
        return f.get_action_with_features(vl, state, emb_id, bo, {}, noise=noise.clone())["action_pred"]

    for name, cfg, exact in [("no hoist", G2Config(), True), ("X2 hoist_time", G2Config(hoist_time=True), True),
                             ("X3 hoist_static", G2Config(hoist_static=True), False),
                             ("X2+X3", G2Config(hoist_time=True, hoist_static=True), False)]:
        out = run(cfg)
        d = (out - ref).abs().max().item()
        rel = ((out - ref).norm() / ref.norm()).item()
        ok = d == 0.0 if exact else rel < 1e-4
        print(f"{name:16s} max|d|={d:.3e} rel={rel:.3e} -> {'OK' if ok else 'FAIL'}")
        assert ok, name
    plan = torch.zeros(4, 4, 2, dtype=torch.bool)
    plan[2:, :, 1] = True
    out = run(G2Config(hoist_time=True, hoist_static=True, reuse=plan))
    rel = ((out - ref).norm() / ref.norm()).item()
    print(f"reuse FF at k>=2   rel={rel:.3e} (must be > 0)")
    assert rel > 1e-6
    print("ALL GR00T TESTS PASSED")


if __name__ == "__main__":
    main()
```

### A.22 `tests/check_real.py` — D0 GPU 점검: 실제 체크포인트 동치성 + 간단 latency

```python
"""Day-0 GPU check with the real pi0.5 LIBERO checkpoint (no simulator needed).

  python tests/check_real.py --checkpoint $CKPT

Builds 4 observations (random images + real LIBERO prompts) through the policy input transforms and checks:
  replica == openpi (bit-exact), X2 == openpi (bit-exact), X1 / X3 / X1+X2+X3 ~= openpi (bf16 round-off),
then prints a quick eager latency for base vs X1+X2+X3 (not a substitute for fgvla.bench_latency).
"""

import argparse
import sys
import pathlib
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from fgvla.common import load_bundle, make_batch_from_raw, noise_for  # noqa: E402
from fgvla.pi05_sampler import FGConfig, FGSampler  # noqa: E402

PROMPTS = [
    "put both the alphabet soup and the tomato sauce in the basket",
    "turn on the stove and put the moka pot on it",
    "pick up the black bowl between the plate and the ramekin and place it on the plate",
    "open the top drawer and put the bowl inside",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config-name", default="pi05_libero")
    a = ap.parse_args()
    a.tiny = False
    b = load_bundle(a)
    rng = np.random.default_rng(0)
    raws = [{"observation/image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
             "observation/wrist_image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
             "observation/state": rng.standard_normal(8).astype(np.float32), "prompt": p} for p in PROMPTS]
    obs = make_batch_from_raw(b, raws)
    print("prompt tokens:", obs.tokenized_prompt_mask.sum(1).tolist(), "(must be <= prompt_bucket=48 for X1)")
    noise = noise_for([1, 2, 3, 4], b.H, b.A, b.device)
    dev = b.device
    ref = FGSampler(b.model, FGConfig()).sample_actions(dev, obs, noise=noise.clone())

    def rel(x):
        return ((x - ref).norm() / ref.norm()).item(), (x - ref).abs().max().item()

    for name, cfg, exact in [("replica", FGConfig(force_custom_path=True), True),
                             ("x2", FGConfig(hoist_time=True), True),
                             ("x1", FGConfig(prune_prefix=True), False),
                             ("x3", FGConfig(hoist_static=True), False),
                             ("x1x2x3", FGConfig(prune_prefix=True, hoist_time=True, hoist_static=True), False),
                             ("x1x2x3:N=5", FGConfig(num_steps=5, prune_prefix=True, hoist_time=True, hoist_static=True), None)]:
        out = FGSampler(b.model, cfg).sample_actions(dev, obs, noise=noise.clone())
        r, m = rel(out)
        verdict = "info" if exact is None else ("OK" if (m == 0.0 if exact else r < 1e-2) else "CHECK")
        print(f"{name:12s} rel={r:.2e} max|d|={m:.2e}  [{verdict}]")

    one = make_batch_from_raw(b, raws[:1])
    n1 = noise[:1]
    for name, cfg in [("base", FGConfig()), ("x1x2x3", FGConfig(prune_prefix=True, hoist_time=True, hoist_static=True))]:
        s = FGSampler(b.model, cfg).prepare(dev, 1)
        for _ in range(5):
            s.sample_actions(dev, one, noise=n1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            s.sample_actions(dev, one, noise=n1)
        torch.cuda.synchronize()
        print(f"eager latency {name:8s}: {(time.perf_counter() - t0) / 20 * 1e3:.1f} ms")


if __name__ == "__main__":
    main()
```

---

## Appendix B. 이 문서를 쓰면서 실행한 검증 로그 (참고용, GPU 결과 아님)

> 작은 랜덤 모델로 **코드 경로의 정확성**만 확인한 것이다. 수치 크기(오차, 시간)는 실제 모델의 결과가 아니다.

### B.1 `python tests/test_pi05_equivalence.py` (CPU, 작은 랜덤 π0.5)

```text
ref norm 26.842565536499023
T1 custom path, all off            max|d|=0.000e+00 rel=0.000e+00 -> OK
T2 X2 hoist_time                   max|d|=0.000e+00 rel=0.000e+00 -> OK
T3 X3 hoist_static                 max|d|=5.118e-04 rel=1.018e-04 -> OK
T4 X1 prune_prefix                 max|d|=0.000e+00 rel=0.000e+00 -> OK
T5 X1+X2+X3                        max|d|=5.118e-04 rel=1.018e-04 -> OK
T6b reuse(odd-step MLPs) rel=9.827e-05 compute_frac=0.750
T6c reuse[0] validation OK
T6d gated vs ungated reuse rel diff=1.215e-04
T7 N=5 vs N=10 rel=3.632e-03; N=5 exact-stack vs N=5 original rel=1.395e-04
T8 torch.compile vs eager rel=7.031e-04; repeat-call identical=True
ALL TESTS PASSED
```

### B.2 `python tests/test_gr00t_equivalence.py` (CPU, 실제 AlternateVLDiT 모듈)

```text
no hoist         max|d|=0.000e+00 rel=0.000e+00 -> OK
X2 hoist_time    max|d|=0.000e+00 rel=0.000e+00 -> OK
X3 hoist_static  max|d|=0.000e+00 rel=0.000e+00 -> OK
X2+X3            max|d|=0.000e+00 rel=0.000e+00 -> OK
reuse FF at k>=2   rel=8.756e-02 (must be > 0)
ALL GR00T TESTS PASSED
```

### B.3 `python -m fgvla.static_cost` (실제 π0.5 차원, meta device)

```text
## Parameters (M) / weight bytes (MB)
| siglip           |    412.44 |     826.8 |
| projector        |      2.36 |       4.7 |
| vlm_embed_table  |    526.65 |    1053.3 |
| vlm_llm          |   1981.88 |    3963.9 |
| expert_core      |    311.43 |     622.9 |
| expert_adarms    |    116.51 |     466.0 |
| unused_lm_head   |    263.32 |     526.6 |
| action_io        |      0.07 |       0.3 |
| time_mlp         |      2.10 |       8.4 |

## Action-expert memory traffic per denoising step (MB, bf16 activations)
| variant | P | core weights | time-only weights | attention K/V | total | vs ref |
|---|---|---|---|---|---|---|
| reference | 968 | 623 | 474 | 342 | 1440 | 1.00 |
| X2 (hoist_time) | 968 | 623 | 0 | 342 | 965 | 0.67 |
| X3 (hoist_static) | 968 | 623 | 474 | 18 | 1116 | 0.77 |
| X2+X3 | 968 | 623 | 0 | 18 | 641 | 0.45 |
| X1+X2+X3 | 560 | 623 | 0 | 11 | 634 | 0.44 |

arithmetic intensity of one reference step ~ 4.3 FLOP/byte (memory-bound if << ridge point)

## One inference: bytes / FLOPs and roofline LOWER BOUNDS (analytic, not measurements)
| config | prefix GB | prefix TFLOP | loop GB | loop TFLOP | LB H100 SXM (ms) | LB H100 NVL (ms) | LB Jetson AGX Thor (ms) |
|---|---|---|---|---|---|---|---|
| reference N=10 | 6.48 | 4.61 | 14.40 | 0.079 | 9.0 | 9.2 | 76.5 |
| X1+X2+X3 N=10 | 4.81 | 2.69 | 6.34 | 0.071 | 4.6 | 4.8 | 40.8 |
| reference N=1 | 6.48 | 4.61 | 1.44 | 0.008 | 5.1 | 5.9 | 29.0 |
| X1+X2+X3 N=1 | 4.81 | 2.69 | 0.63 | 0.007 | 2.9 | 3.4 | 19.9 |

time-only share of per-step traffic (reference): 32.9%
```

