"""Quick test runner for virtual trading."""
import asyncio
import sys
import os

# Add src to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from test_virtual_trading import main

if __name__ == "__main__":
    print("🚀 Starting BTC Agent Virtual Trading Test...")
    asyncio.run(main())