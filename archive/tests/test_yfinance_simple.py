"""간단한 yfinance 테스트"""

import time

def test_yfinance():
    """yfinance로 요청한 데이터들 수집 테스트"""
    print("=" * 60)
    print("YFINANCE 데이터 수집 테스트")
    print("=" * 60)
    
    try:
        import yfinance as yf
        print("[OK] yfinance 라이브러리 import 성공")
        
        # 사용자가 요청한 심볼들
        symbols = {
            "달러 인덱스": "DX-Y.NYB",
            "달러/위안화": "CNY=X", 
            "유로/달러": "EURUSD=X",
            "파운드/달러": "GBPUSD=X",
            "3개월 국채": "^IRX",
            "10년 국채": "^TNX", 
            "금 가격": "GC=F",
            "VIX": "^VIX",
            "S&P 500": "^GSPC",
            "나스닥 100": "^NDX",
            "비트코인": "BTC-USD"
        }
        
        print(f"\n[DATA] {len(symbols)}개 심볼 데이터 수집 중...")
        start_time = time.time()
        
        results = {}
        for name, symbol in symbols.items():
            try:
                ticker = yf.Ticker(symbol)
                hist = ticker.history(period="1d", interval="1h")
                
                if not hist.empty:
                    latest_price = hist['Close'].iloc[-1]
                    prev_price = hist['Close'].iloc[-2] if len(hist) > 1 else latest_price
                    change_pct = ((latest_price - prev_price) / prev_price * 100) if prev_price != 0 else 0
                    
                    results[name] = {
                        "symbol": symbol,
                        "price": latest_price,
                        "change_pct": change_pct,
                        "status": "OK"
                    }
                    print(f"  [OK] {name:15} ({symbol:10}): ${latest_price:8.2f} ({change_pct:+5.2f}%)")
                else:
                    results[name] = {"symbol": symbol, "status": "NO_DATA"}
                    print(f"  [ERR] {name:15} ({symbol:10}): 데이터 없음")
                    
            except Exception as e:
                results[name] = {"symbol": symbol, "status": "ERROR", "error": str(e)}
                print(f"  [WARN] {name:15} ({symbol:10}): 에러 - {e}")
        
        collection_time = time.time() - start_time
        successful = len([r for r in results.values() if r.get("status") == "OK"])
        
        print(f"\n[RESULT] 수집 결과:")
        print(f"  성공: {successful}/{len(symbols)} 심볼")
        print(f"  소요시간: {collection_time:.2f}초")
        
        if successful >= len(symbols) * 0.7:  # 70% 이상 성공
            print("\n[SUCCESS] 거시경제 데이터 수집 시스템 준비 완료!")
            
            # 주요 상관관계 힌트 제공
            print("\n[HINT] BTC 거래에 영향을 미치는 주요 지표들:")
            if "VIX" in [r.get("status") for r in results.values()]:
                vix_data = next(r for r in results.values() if r.get("symbol") == "^VIX")
                if vix_data.get("status") == "OK":
                    vix_level = vix_data["price"]
                    if vix_level > 30:
                        print("  [DOWN] VIX 높음 (공포) → BTC 변동성 증가 예상")
                    elif vix_level < 15:
                        print("  [UP] VIX 낮음 (안정) → 리스크온 환경, BTC 상승 가능")
            
            dxy_data = next((r for r in results.values() if r.get("symbol") == "DX-Y.NYB"), None)
            if dxy_data and dxy_data.get("status") == "OK":
                dxy_change = dxy_data["change_pct"]
                if dxy_change > 0.5:
                    print("  [BEAR] 달러 강세 → BTC에 부정적 영향 가능")
                elif dxy_change < -0.5:
                    print("  [BULL] 달러 약세 → BTC에 긍정적 영향 가능")
        else:
            print(f"\n[WARNING] 수집 성공률이 낮습니다 ({successful}/{len(symbols)})")
            print("   인터넷 연결이나 심볼 문제를 확인하세요")
            
        return results
        
    except ImportError:
        print("❌ yfinance 라이브러리가 설치되지 않았습니다")
        print("   설치 명령: pip install yfinance")
        return None
    except Exception as e:
        print(f"❌ 예상치 못한 에러: {e}")
        return None

def test_macro_data_integration():
    """거시경제 데이터가 BTC 전략에 미치는 영향 시뮬레이션"""
    print("\n" + "=" * 60)
    print("거시경제 → BTC 전략 통합 시뮬레이션")
    print("=" * 60)
    
    # 가상의 거시경제 상황들
    scenarios = [
        {
            "name": "리스크온 환경",
            "vix": 12,
            "dxy_change": -0.8,
            "sp500_change": 1.5,
            "gold_change": -0.5,
            "expected_btc_impact": "긍정적"
        },
        {
            "name": "리스크오프 환경", 
            "vix": 35,
            "dxy_change": 1.2,
            "sp500_change": -2.1,
            "gold_change": 2.3,
            "expected_btc_impact": "부정적"
        },
        {
            "name": "중립 환경",
            "vix": 18,
            "dxy_change": 0.1,
            "sp500_change": 0.3,
            "gold_change": -0.1,
            "expected_btc_impact": "중립"
        }
    ]
    
    print("시나리오별 BTC 전략 조정 예시:\n")
    
    for i, scenario in enumerate(scenarios, 1):
        print(f"{i}. {scenario['name']}")
        print(f"   VIX: {scenario['vix']}, DXY: {scenario['dxy_change']:+.1f}%, "
              f"S&P500: {scenario['sp500_change']:+.1f}%, Gold: {scenario['gold_change']:+.1f}%")
        
        # 간단한 점수 계산 (실제 MacroDataAgent 로직과 유사)
        macro_score = 0
        if scenario['vix'] < 20:
            macro_score += 1
        if scenario['dxy_change'] < 0:
            macro_score += 1
        if scenario['sp500_change'] > 0.5:
            macro_score += 1
        if scenario['gold_change'] < 1:
            macro_score += 0.5
            
        confidence_adjustment = (macro_score - 1.75) * 0.2  # -0.35 to +0.35
        
        print(f"   → 매매 신호 신뢰도 조정: {confidence_adjustment:+.2f}")
        print(f"   → 예상 BTC 영향: {scenario['expected_btc_impact']}")
        print()
    
    print("[INFO] 실제 시스템에서는 이러한 조정이 자동으로 매매 전략에 반영됩니다!")

if __name__ == "__main__":
    print("[BTC Agent] 거시경제 데이터 통합 테스트\n")
    
    # yfinance 데이터 수집 테스트
    results = test_yfinance()
    
    # 거시경제 → BTC 전략 통합 시뮬레이션
    test_macro_data_integration()
    
    print("\n" + "=" * 60)
    print("테스트 완료!")
    print("=" * 60)
    
    if results:
        successful = len([r for r in results.values() if r.get("status") == "OK"])
        print(f"[OK] 거시경제 데이터 수집: {successful}/{len(results)} 성공")
        print("[OK] BTC 전략 통합 시뮬레이션: 완료")
        print("\n[NEXT] 다음 단계: 전체 시스템에서 MacroDataAgent 실행")
        print("   python run_daemon.py --mode test")
    else:
        print("[WARN] yfinance 설치 필요: pip install yfinance")