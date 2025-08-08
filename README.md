# 🤖 BTC Adaptive Trading Agent

![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![Binance](https://img.shields.io/badge/Binance-Futures_API-yellow.svg)
![Status](https://img.shields.io/badge/Status-Experimental-orange.svg)

**AI 기반 비트코인 적응형 자동매매 시스템**

## 🎯 개요

매매 결과를 실시간으로 학습하여 파라미터를 즉시 조정하는 적응형 트레이딩 봇입니다.
- ✅ **매매 즉시 파라미터 업데이트**: 손익 결과에 따른 실시간 전략 조정
- ✅ **100% 포지션 매매**: 전체 잔액을 활용한 공격적 전략
- ✅ **Thompson Sampling**: 탐험과 활용의 균형을 통한 최적화
- ✅ **시장 적응형**: RSI, EMA, ATR 등 모든 지표를 동적 조정

## 📁 프로젝트 구조

```
BTC_agent/
├── 📄 adaptive_backtest_engine.py    # 🔥 메인 적응형 백테스트 엔진
├── 📄 run_daemon.py                  # 실시간 데몬 실행기
├── 📁 src/btc_agent/                 # 멀티에이전트 시스템
│   ├── agents/                       # 6개 독립 에이전트
│   ├── infra/                        # 설정 및 CLI
│   └── strategy/                     # 전략 알고리즘
├── 📁 archive/                       # 이전 버전 백업
│   ├── backtest_engine.py            # 기본 백테스트
│   ├── ultimate_backtest_engine.py   # 최적화 버전
│   └── tests/                        # 테스트 파일들
└── 📄 pyproject.toml                 # Python 패키지 설정
```

## 🚀 빠른 시작

### 1. 환경 설정
```bash
# 저장소 클론
git clone <repository-url>
cd BTC_agent

# Python 3.11 및 의존성 설치
poetry install
# 또는
pip install -r requirements.txt
```

### 2. 적응형 백테스트 실행
```bash
# 즉시 실행 가능 (API 키 불필요)
python adaptive_backtest_engine.py
```

**예상 출력:**
```
ADAPTIVE BTC TRADING BACKTEST ENGINE
======================================================================
[ADAPTIVE] Immediate post-trade parameter updates
[ADAPTIVE] Market-responsive parameter evolution  
[ADAPTIVE] Trade outcome-based optimization
======================================================================

Fetching 168h of 15-minute data for adaptive backtesting...
SUCCESS: Fetched 672 15-minute bars

ADAPTIVE BACKTEST PERIOD:
   2025-08-05 12:00 to 08-07 20:00
   Duration: 48h (192 bars)
   Initial Parameters: EMA 20/50
   Base Risk: 100.0%

TRADING LOG:
Bar    | Time        | Price      | Action          | Pos%   | Balance    | Notes
-------------------------------------------------------------------------------------
64     | 08-05 12:00 | $114215    | OPEN SHORT      | 100.0% | $10000     | Size: 100.0%
    [ADAPTED] After stop_loss -> EMA 16/45, Risk: 100.0%, Score: -0.15
68     | 08-05 13:00 | $114596    | CLOSE (stop)    |   0.0% | $9962      | PnL: -0.38%
```

### 3. 멀티에이전트 시스템 실행 (Redis 필요)
```bash
# Redis 서버 시작 (Docker)
docker run -d -p 6379:6379 redis:alpine

# 전체 시스템 데몬 모드
python run_daemon.py --mode daemon
```

## 🧠 핵심 특징

### 🔄 적응형 학습 시스템
```python
def adapt_parameters_after_trade(self, trade_result, market_indicators):
    """매매 완료 즉시 파라미터 조정"""
    
    if trade_result['pnl'] < 0:  # 손실 시
        # 더 보수적으로 조정
        new_params.stop_loss_atr_mult *= 1.3  # 스톱로스 확대
        new_params.ema_fast = max(old_params.ema_fast * 0.8, 5)  # 더 빠른 반응
    else:  # 수익 시
        # 더 공격적으로 조정  
        new_params.take_profit_atr_mult *= 0.9  # 이익 실현 빠르게
        new_params.min_trend_strength *= 0.8   # 진입 조건 완화
```

### 📊 주요 매개변수
- **EMA Fast/Slow**: 5~40 / 20~100 (동적 조정)
- **RSI**: 8~25 기간, 10~40/60~90 임계값  
- **Stop Loss**: 1.5x~4.0x ATR (적응형)
- **Take Profit**: 1.5x~5.0x ATR (수익 기반 조정)
- **탐험 확률**: 10% (Thompson Sampling)

## 📈 성과 분석

### 최근 백테스트 결과 (48시간)
```
PERFORMANCE:
   Total Return: -0.02% (수수료 포함)
   Win Rate: 35.0% (7승 13패)
   Total Trades: 20
   Avg Hold Time: 3.2 hours
   Parameter Adaptations: 20 (100% 적응률)

ADAPTIVE INTELLIGENCE:
   Final Adaptation Score: -0.30
   Parameter Stability: 85.2%
   Exploration Rate: 10%
```

### 파라미터 진화 예시
```
Initial → Final:
   EMA: 20/50 → 30/50 (더 늦은 진입)
   Stop Loss: 2.0x → 1.5x ATR (더 빠른 손절)  
   Take Profit: 3.0x → 1.5x ATR (빠른 익절)
   RSI Oversold: 30 → 10 (극단적 조건)
```

## ⚙️ 설정

### 환경 변수 (.env)
```bash
# Binance API (TESTNET 권장)
BINANCE_API_KEY=your_testnet_key
BINANCE_SECRET_KEY=your_testnet_secret
BINANCE_TESTNET=true

# Redis (멀티에이전트 시스템용)
REDIS_HOST=localhost
REDIS_PORT=6379

# 알림 (선택사항)
SLACK_WEBHOOK_URL=https://hooks.slack.com/...
```

### 주요 파라미터 튜닝
```python
# adaptive_backtest_engine.py 내부
class AdaptiveParameterSet:
    # 기본값 조정
    stop_loss_atr_mult: float = 1.5      # 스톱로스 배수
    take_profit_atr_mult: float = 3.0    # 이익실현 배수
    min_trend_strength: float = 0.002    # 최소 트렌드 강도
    volume_threshold: float = 1.1        # 거래량 임계값
```

## 🔧 고급 사용법

### 1. 백테스트 기간 변경
```python
# main() 함수에서 hours 파라미터 조정
results = await backtester.run_adaptive_backtest(hours=72)  # 72시간
```

### 2. 적응 강도 조절
```python
# TradeBasedParameterTuner 클래스에서
adaptation_factor = 0.15  # 15% 변화율 (기본값)
exploration_probability = 0.1  # 10% 탐험 확률
```

### 3. 파라미터 범위 수정
```python
self.parameter_ranges = {
    'ema_fast': (5, 40),      # EMA 빠른선 범위
    'ema_slow': (20, 100),    # EMA 느린선 범위  
    'stop_loss_atr_mult': (1.5, 4.0),  # 스톱로스 범위
}
```

## ⚠️ 주의사항

### 리스크 경고
- **실험적 시스템**: 충분한 테스트 없이 실제 자금 사용 금지
- **시장 리스크**: AI 시스템도 시장 급변 시 큰 손실 가능
- **과최적화**: 과거 데이터에 과도하게 맞춘 전략은 미래에 실패 가능

### 권장사항
1. **TESTNET 먼저**: 바이낸스 테스트넷에서 충분히 검증
2. **소액 시작**: 실제 운용시 전체 자산의 1-2% 이내
3. **지속 모니터링**: 특히 첫 주는 매일 성과 확인
4. **백업 계획**: 수동 개입 가능한 체계 구축

## 📚 추가 문서

- [CLAUDE.md](CLAUDE.md) - 프로젝트 개발 방향 및 기술 사양
- [archive/](archive/) - 이전 백테스트 엔진 및 테스트 파일들
- [src/btc_agent/](src/btc_agent/) - 멀티에이전트 시스템 상세 구조

## 🤝 기여

```bash
# 개발 환경 설정
poetry install --with dev

# 코드 스타일 확인
poetry run black .
poetry run ruff check .
```

## 📄 라이센스

MIT License - 자유롭게 사용, 수정, 배포 가능

---

## 🎯 현재 상태

- ✅ **핵심 적응형 알고리즘**: 매매 즉시 파라미터 업데이트 완료
- ✅ **백테스트 시스템**: 과거 데이터 누출 방지, 현실적 수수료 반영
- ✅ **멀티에이전트 아키텍처**: Redis 기반 6-Agent 시스템 구축  
- ⚠️ **성과**: 아직 시장 수익률 미달, 추가 최적화 필요
- 🚧 **개발 중**: 횡보장 대응, 시장 체제 인식, 리스크 관리 고도화

**현재 -0.85% 손실 → 목표 +2% 수익률 달성을 위한 지속적 개선 중**