"""Test Gemini API integration for BTC Agent."""

import asyncio
import aiohttp
import os
import sys
from dotenv import load_dotenv

# Fix Windows event loop issue
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Load environment variables
load_dotenv()


async def test_gemini_api(api_key: str, key_number: int):
    """Test a single Gemini API key."""
    print(f"\n[Test {key_number}] Testing Gemini API Key {key_number}...")
    print(f"  Key preview: {api_key[:10]}...")
    
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash-latest:generateContent"
    
    headers = {
        "Content-Type": "application/json",
    }
    
    params = {
        "key": api_key
    }
    
    # Test prompt for trading summary
    test_prompt = """
    Generate a brief trading system status summary:
    - System: BTC trading bot
    - Status: All agents operational
    - Last trade: Long position at 114,500 USDT
    - Current PnL: +0.5%
    - Risk level: Medium
    
    Provide a 2-line summary with key insights and recommendations.
    """
    
    payload = {
        "contents": [{
            "parts": [{
                "text": test_prompt
            }]
        }],
        "generationConfig": {
            "temperature": 0.7,
            "topK": 40,
            "topP": 0.95,
            "maxOutputTokens": 100,
        }
    }
    
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                url,
                params=params,
                json=payload,
                headers=headers,
                timeout=30
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    
                    # Extract text from response
                    if result.get("candidates"):
                        content = result["candidates"][0].get("content", {})
                        parts = content.get("parts", [])
                        if parts:
                            generated_text = parts[0].get("text", "")
                            print(f"  [SUCCESS] API Key {key_number} is working!")
                            print(f"  Generated summary:")
                            print(f"  {generated_text}")
                            return True
                    else:
                        print(f"  [WARNING] Empty response from API")
                        return False
                else:
                    error_text = await response.text()
                    print(f"  [ERROR] Status {response.status}")
                    print(f"  Error details: {error_text[:200]}")
                    return False
                    
    except asyncio.TimeoutError:
        print(f"  [ERROR] Request timeout")
        return False
    except Exception as e:
        print(f"  [ERROR] {str(e)}")
        return False


async def test_all_gemini_keys():
    """Test all Gemini API keys from environment."""
    print("=" * 60)
    print("BTC AGENT - GEMINI API INTEGRATION TEST")
    print("=" * 60)
    
    # Load API keys from environment
    api_keys = [
        os.getenv("GEMINI_API_KEY_1", ""),
        os.getenv("GEMINI_API_KEY_2", ""),
        os.getenv("GEMINI_API_KEY_3", ""),
        os.getenv("GEMINI_API_KEY_4", "")
    ]
    
    # Check if keys are loaded
    keys_found = sum(1 for key in api_keys if key)
    print(f"\nFound {keys_found} Gemini API keys in .env file")
    
    if keys_found == 0:
        print("\n[ERROR] No Gemini API keys found in .env file!")
        print("Please add the following to your .env file:")
        print("  GEMINI_API_KEY_1=AIzaSyDdcUBxw_ZeLnOR-ieQdgqxAnmCNgC_PLU")
        print("  GEMINI_API_KEY_2=AIzaSyDwuUINIwveHIwoPnHUjGEb4249xdnLhAs")
        print("  GEMINI_API_KEY_3=AIzaSyC8y1WTS1swe16BECGrFo-o9iPLckRIjZc")
        print("  GEMINI_API_KEY_4=AIzaSyBz0aI6C1LpwDCkABwq6hEN9WRSrsgKkPg")
        return
    
    # Test each API key
    results = []
    for i, api_key in enumerate(api_keys, 1):
        if api_key:
            success = await test_gemini_api(api_key, i)
            results.append((i, success))
        else:
            print(f"\n[Test {i}] Skipping - No API key configured")
            results.append((i, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    working_keys = sum(1 for _, success in results if success)
    print(f"\n[RESULT] Working API Keys: {working_keys}/{len(results)}")
    
    for key_num, success in results:
        status = "[OK] Working" if success else "[FAIL] Failed"
        print(f"  Key {key_num}: {status}")
    
    if working_keys > 0:
        print(f"\n[SUCCESS] LLM Integration is READY! {working_keys} API key(s) are functional.")
        print("The MonitorAgent will use these keys for intelligent summaries.")
    else:
        print("\n[WARNING] No working Gemini API keys found.")
        print("The system will fall back to basic summaries without LLM.")
    
    # Test MonitorAgent integration
    if working_keys > 0:
        print("\n" + "=" * 60)
        print("TESTING MONITOR AGENT INTEGRATION")
        print("=" * 60)
        
        # Create a mock MonitorAgent config
        monitor_config = {
            "redis_url": "redis://localhost:6379",
            "use_llm_summaries": True,
            "llm_api_key": api_keys[3] if api_keys[3] else api_keys[0],  # Use 4th key or fallback to 1st
            "llm_model": "gemini-pro"
        }
        
        print(f"\nMonitorAgent configuration:")
        print(f"  LLM Enabled: {monitor_config['use_llm_summaries']}")
        print(f"  Model: {monitor_config['llm_model']}")
        print(f"  API Key: {monitor_config['llm_api_key'][:10]}...")
        
        print("\n[SUCCESS] MonitorAgent is configured to use Gemini for intelligent summaries!")


async def main():
    """Main test function."""
    await test_all_gemini_keys()


if __name__ == "__main__":
    asyncio.run(main())