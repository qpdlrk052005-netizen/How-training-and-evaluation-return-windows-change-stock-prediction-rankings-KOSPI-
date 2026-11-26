# AWS 실행 안내 (v2 개발 구간, 2시간 안)

이 묶음은 KOSPI 2016~2021년(개발 구간)만 학습합니다. 2022년 이후 평가는 하지 않습니다(`LOCK_V2_KO.md`).
AWS가 맡는 칸은 **Mamba(세 정답: 종가→종가, 장중, Qlib)**입니다. 나머지 모델은 노트북이 돌립니다. Mamba는 메모리 대역폭을 많이 써서 노트북(4GB)으로는 너무 느립니다.

- 업로드 파일: `$HOME\Downloads\KOSPI_v2_aws.zip` (511MB, API 키 없음)
- 과금은 인스턴스가 켜진 순간부터 시작됩니다. **0단계는 인스턴스를 켜기 전에** 하세요.

---

## 0단계. 켜기 전에 확인 (과금 없음, 약 5분)

### 0-1. 리전 고르기
- 콘솔 오른쪽 위에서 리전을 고릅니다. **미국 동부(버지니아 북부, us-east-1)**가 가장 싸고 GPU 재고도 많습니다.
- 서울(ap-northeast-2)도 되지만 더 비쌉니다. 데이터 위치는 상관없습니다(개발 구간 학습만 합니다).

### 0-2. GPU 한도(쿼터) 확인 ← 가장 중요
새 계정은 GPU 인스턴스 한도가 0이거나 작은 경우가 많습니다. 한도가 모자라면 인스턴스가 아예 켜지지 않습니다.
1. 콘솔 검색창에 **Service Quotas** → **AWS 서비스** → **Amazon Elastic Compute Cloud (Amazon EC2)**로 들어갑니다.
2. **Running On-Demand G and VT instances**를 검색해서 "적용된 할당량 값"(vCPU 수)을 봅니다.

| 값 | 쓸 수 있는 인스턴스 |
|---|---|
| **192 이상** | `g5.48xlarge` (GPU 8개, 권장, 학습 약 50~60분) |
| 48 이상 | `g5.12xlarge` (GPU 4개, 학습 약 95분, 일부 폴드는 노트북에서 마무리) |
| 48 미만 | **할당량 증가 요청**을 넣어야 합니다. 승인까지 몇 시간에서 하루 이상 걸릴 수 있습니다 |

### 0-3. 키 페어 만들기
1. **EC2** → **키 페어** → **키 페어 생성**을 누릅니다. 이름은 `kospi-aws`, 유형은 RSA, 형식은 **.pem**으로 합니다.
2. 내려받은 파일을 `$HOME\.ssh\kospi-aws.pem`으로 옮깁니다.
3. PowerShell에서 권한을 잠급니다. 이걸 안 하면 ssh가 키를 거부합니다.
```powershell
icacls "$HOME\.ssh\kospi-aws.pem" /inheritance:r
icacls "$HOME\.ssh\kospi-aws.pem" /grant:r "${env:USERNAME}:R"
```

---

## 1단계. 인스턴스 켜기 (여기서부터 과금, 약 5분)

**EC2** → **인스턴스 시작**에서 다음과 같이 고릅니다.

| 항목 | 값 |
|---|---|
| 이름 | `kospi-v2` |
| AMI | **다른 AMI 찾아보기**에서 `Deep Learning OSS Nvidia Driver AMI GPU PyTorch`를 검색하고, **Ubuntu 22.04** 최신판(x86_64)을 고릅니다 |
| 인스턴스 유형 | **`g5.48xlarge`** (한도가 모자라면 `g5.12xlarge`) |
| 키 페어 | `kospi-aws` |
| 네트워크 | **SSH 트래픽 허용**, 소스는 **내 IP** |
| 스토리지 | **100 GiB**, gp3 |

**인스턴스 시작**을 누르고, 상태가 **실행 중**이고 상태 검사가 **2/2 통과**가 될 때까지 기다립니다(2~3분). 그다음 **퍼블릭 IPv4 DNS**를 복사합니다. 예: `ec2-3-80-1-2.compute-1.amazonaws.com`. 아래에서는 이것을 `<주소>`라고 씁니다.

---

## 2단계. 올리고 준비하기 (약 5~10분)

**내 PC의 PowerShell에서 파일을 올립니다.** 인터넷 속도에 따라 2~10분 걸립니다.
```powershell
scp -i $HOME\.ssh\kospi-aws.pem $HOME\Downloads\KOSPI_v2_aws.zip ubuntu@<주소>:~/
```
처음 접속하면 `Are you sure you want to continue connecting`이 나옵니다. `yes`를 입력하세요.

**인스턴스에 접속해서 준비합니다.**
```powershell
ssh -i $HOME\.ssh\kospi-aws.pem ubuntu@<주소>
```
```bash
sudo apt-get install -y -qq unzip tmux
unzip -q KOSPI_v2_aws.zip
bash KOSPI_v2/rev4/aws/setup.sh
```
마지막에 `GPUs 8`(또는 4), `imports ok`, `setup done`이 나오면 준비가 끝났습니다.

---

## 3단계. 실행 (학습은 95분에서 강제로 멈춤)
```bash
tmux new -s v2 'bash KOSPI_v2/rev4/aws/run_aws.sh'
```
- 화면에 `[runner] ... start mamba ...` 줄이 여러 개 나오면 정상입니다.
- **창을 닫아도 계속 돌게 하려면** `Ctrl+B`를 누르고 손을 뗀 뒤 `D`를 누릅니다. 다시 볼 때는 `tmux attach -t v2`입니다.
- 진행을 볼 때는 `tail -f ~/run_aws.log`(나갈 때 `Ctrl+C`)나 `nvidia-smi`를 씁니다.
- 95분이 되면 남은 작업을 멈추고 `~/results_aws.tar.gz`를 만든 뒤 `DONE`을 출력합니다. 예상대로면 50~60분 안에 다 끝나고 바로 `DONE`이 나옵니다.
- **업로드가 오래 걸렸다면** 2시간을 넘지 않게 학습 시간을 줄입니다: `tmux new -s v2 'DEADLINE_MIN=80 bash KOSPI_v2/rev4/aws/run_aws.sh'`
- 처음 작업 3개가 바로 실패하면 스스로 멈춥니다. 그때는 `~/run_aws.log`를 내려받아 보내 주세요.

---

## 4단계. 내려받고 끄기 (약 3분)

**내 PC의 PowerShell에서 내려받습니다.**
```powershell
scp -i $HOME\.ssh\kospi-aws.pem ubuntu@<주소>:~/results_aws.tar.gz $HOME\Downloads\
scp -i $HOME\.ssh\kospi-aws.pem ubuntu@<주소>:~/run_aws.log $HOME\Downloads\
```

**바로 끕니다.** **EC2** → **인스턴스**에서 `kospi-v2`를 선택하고 **인스턴스 상태** → **인스턴스 종료(Terminate)**를 누릅니다.
- Stop(중지)이 아니라 **Terminate(종료)**를 고르세요. Stop은 디스크 비용이 계속 나갑니다.
- 종료하면 100GB 디스크도 함께 지워집니다(기본 설정).

---

## 5단계. 노트북에 합치기
PowerShell에서 결과를 풉니다.
```powershell
tar -xzf $HOME\Downloads\results_aws.tar.gz -C <프로젝트 폴더>\rev4\results\bench\
```
그다음 남은 칸이 있으면 이어서 돌리고 채점합니다(`run_v2.py --preset all` → `r4_v2_dev_eval.py`).

---

## 시간과 비용
| 단계 | 시간 |
|---|---|
| 인스턴스 켜기, 업로드, 설정 | 약 15분 |
| 학습 (예상 50~60분, 95분에서 강제 마감) | 최대 95분 |
| 묶기, 내려받기, 종료 | 약 5분 |

- `g5.48xlarge`는 us-east-1 온디맨드 기준 시간당 약 16달러로 알고 있습니다(2024~2025년 가격). 2시간이면 약 33달러이고, 정확한 가격은 콘솔에서 확인하세요.
- 스팟 인스턴스는 싸지만 중간에 끊길 수 있어서, 마감이 있는 이번 실행에는 권하지 않습니다.

## 문제가 생기면
| 증상 | 해결 |
|---|---|
| 인스턴스 시작 시 `VcpuLimitExceeded` | 0-2의 GPU 한도가 모자랍니다. 한도 증가를 요청하거나 `g5.12xlarge`를 씁니다 |
| `InsufficientInstanceCapacity` | 그 지역에 재고가 없습니다. 다른 가용 영역이나 리전(us-east-2, us-west-2)으로 다시 시도합니다 |
| ssh에서 `UNPROTECTED PRIVATE KEY FILE` | 0-3의 icacls 두 줄을 실행합니다 |
| ssh 접속이 멈춤 | 보안 그룹의 SSH 소스가 "내 IP"인지 확인합니다(와이파이를 바꾸면 IP가 바뀝니다) |
| setup에서 `no CUDA` | AMI를 잘못 골랐습니다. "GPU PyTorch" AMI인지 확인합니다 |
