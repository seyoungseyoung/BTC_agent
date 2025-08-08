"""MacroDataAgent 테스트 스크립트."""

import asyncio
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src"))

import time
from btc_agent.agents.macro.agent import MacroDataAgent

async def test_macro_data_collection():
    """MacroDataAgent 데이터 수집 테스트."""
    print("=" * 60)
    print("MACRO DATA AGENT TEST")
    print("=" * 60)
    
    config = {
        "redis_url": "redis://localhost:6379",
        "update_interval_seconds": 30  # 테스트를 위해 30초로 단축
    }
    
    agent = MacroDataAgent(config)
    
    try:
        print("🚀 MacroDataAgent 시작...")
        
        # 에이전트 시작 (Redis 연결 및 데이터 수집 시작)
        await agent.start()
        
        print("📊 수집 중인 지표들:")
        symbols_info = agent.get_symbols_info()
        for symbol, description in symbols_info.items():
            print(f"  - {symbol}: {description}")
        
        print(f"\n⏰ {config['update_interval_seconds']}초마다 데이터 업데이트...")
        print("✋ 60초 후 자동 종료 (또는 Ctrl+C로 중단)")
        
        # 60초간 실행
        start_time = time.time()
        while time.time() - start_time < 60:
            await asyncio.sleep(5)
            
            # 최신 데이터 상태 확인
            latest = agent.get_latest_indicators()
            if latest:
                print(f"\n📈 최신 데이터 (수집된 지표: {len(latest)}개):")
                for name, data in list(latest.items())[:5]:  # 처음 5개만 표시
                    price = data.get('price', 0)
                    change = data.get('pct_change', 0)
                    print(f"  {name}: ${price:.2f} ({change:+.2f}%)")
                print("  ...")
            else:
                print("⏳ 데이터 수집 대기 중...")
        
        print("\n✅ 테스트 완료!")
        
    except KeyboardInterrupt:
        print("\n🛑 사용자가 중단함")
    except Exception as e:
        print(f"\n❌ 에러 발생: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("🔄 MacroDataAgent 정리 중...")
        await agent.stop()
        print("✨ 테스트 종료")

async def test_yfinance_simple():
    """yfinance 라이브러리 간단 테스트."""
    print("\n" + "=" * 40)
    print("YFINANCE 라이브러리 테스트")
    print("=" * 40)
    
    try:
        import yfinance as yf
        print("✅ yfinance 라이브러리 사용 가능")
        
        # 간단한 데이터 수집 테스트
        test_symbols = ["DX-Y.NYB", "^VIX", "GC=F", "^GSPC", "BTC-USD"]
        
        print("📊 테스트 심볼들:")
        for symbol in test_symbols:
            try:
                ticker = yf.Ticker(symbol)
                hist = ticker.history(period="1d", interval="1h")
                if not hist.empty:
                    latest_price = hist['Close'].iloc[-1]
                    print(f"  ✅ {symbol}: ${latest_price:.2f}")
                else:
                    print(f"  ❌ {symbol}: 데이터 없음")
            except Exception as e:
                print(f"  ⚠️ {symbol}: 에러 - {e}")
                
    except ImportError:
        print("❌ yfinance 라이브러리가 설치되지 않았습니다")
        print("   설치: pip install yfinance")

def main():
    """메인 테스트 실행."""
    print("🤖 BTC 에이전트 - 거시경제 데이터 수집 테스트\n")
    
    # yfinance 라이브러리 테스트
    asyncio.run(test_yfinance_simple())
    
    # MacroDataAgent 테스트 (Redis 필요)
    try:
        asyncio.run(test_macro_data_collection())
    except Exception as e:
        print(f"\n⚠️ MacroDataAgent 테스트 실패: {e}")
        print("💡 Redis 서버가 실행 중인지 확인하세요:")
        print("   docker run -d -p 6379:6379 redis:alpine")

if __name__ == "__main__":
    main()