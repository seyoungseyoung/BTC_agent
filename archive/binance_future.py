"""바이낸스 선물 거래 자동매매 시스템"""
import os
import requests
import hmac
import hashlib
import time
import logging
from typing import Dict, List, Optional, Union
from decimal import Decimal, ROUND_DOWN
import json
from datetime import datetime
from pathlib import Path

# python-dotenv 임포트 (없으면 기본 환경변수 사용)
try:
    from dotenv import load_dotenv
    # 프로젝트 루트의 .env 파일 로드
    project_root = Path(__file__).parent.parent
    env_path = project_root / '.env'
    if env_path.exists():
        load_dotenv(env_path)
        print(f".env 파일 로드됨: {env_path}")
    else:
        print(f".env 파일을 찾을 수 없음: {env_path}")
except ImportError:
    print("python-dotenv가 설치되지 않음. 기본 환경변수를 사용합니다.")
    print("설치 명령어: pip install python-dotenv")

# 이메일 알림 기능 임포트
try:
    import sys
    project_root = Path(__file__).parent.parent
    if str(project_root) not in sys.path:
        sys.path.append(str(project_root))
    
    from utils.email_notifier import EmailSender
    EMAIL_AVAILABLE = True
    print("이메일 알림 기능 활성화됨")
except ImportError as e:
    EMAIL_AVAILABLE = False
    print(f"이메일 알림 기능 비활성화: {e}")

logger = logging.getLogger(__name__)

# 레거시 환경변수 키 (이전 코드와의 호환성 유지)
LEGACY_SMTP_ENV_KEYS = {
    'host': ['SMTP_SERVER', 'SMTP_HOST'],
    'user': ['SMTP_USERNAME', 'SMTP_USER'],
    'pass': ['SMTP_PASSWORD', 'SMTP_PASS'],
    'recipient': ['SMTP_RECIPIENT']
}

def get_env_with_fallback(key: str, legacy_keys: List[str] = None) -> Optional[str]:
    """표준 환경변수 키를 먼저 확인하고, 없으면 레거시 키를 확인"""
    value = os.getenv(key)
    if value is not None:
        return value
    
    if legacy_keys:
        for legacy_key in legacy_keys:
            value = os.getenv(legacy_key)
            if value is not None:
                logger.warning(f"레거시 환경변수 키 '{legacy_key}' 대신 '{key}' 사용을 권장합니다.")
                return value
    
    return None

class BinanceFuturesTrader:
    """바이낸스 선물 거래 클래스"""
    
    def __init__(self, enable_email_notifications: bool = True):
        """
        .env 파일 또는 환경변수에서 API 키를 로드하여 초기화
        
        Args:
            enable_email_notifications: 이메일 알림 기능 사용 여부
        
        .env 파일 형식:
        BINANCE_API_KEY=your_api_key
        BINANCE_SECRET_KEY=your_secret_key
        SMTP_HOST=smtp.gmail.com
        SMTP_PORT=587
        SMTP_USER=your_email@gmail.com
        SMTP_PASS=your_app_password
        SMTP_RECIPIENT=recipient@gmail.com
        """
        self.api_key = os.getenv('BINANCE_API_KEY')
        self.secret_key = os.getenv('BINANCE_SECRET_KEY') or os.getenv('BINANCE_API_SECRET')  # 레거시 호환
        
        if not self.api_key or not self.secret_key:
            raise ValueError(
                "API 키가 설정되지 않았습니다.\n"
                "다음 중 하나의 방법으로 설정해주세요:\n\n"
                "1. .env 파일에 추가:\n"
                "   BINANCE_API_KEY=your_api_key\n"
                "   BINANCE_SECRET_KEY=your_secret_key\n\n"
                "2. 환경변수로 설정:\n"
                "   export BINANCE_API_KEY='your_api_key'\n"
                "   export BINANCE_SECRET_KEY='your_secret_key'"
            )
        
        self.base_url = 'https://fapi.binance.com'
        self.headers = {
            'X-MBX-APIKEY': self.api_key,
            'Content-Type': 'application/json'
        }
        
        # 심볼별 최소 주문 수량 정보 (소액 테스트용으로 매우 낮게 설정)
        self.min_quantities = {
            'BTCUSDT': 0.001,    # 기존 0.1에서 0.001로 대폭 감소 (소액 테스트용)
            'BTCUSDT': 0.0001,   # 기존 0.001에서 0.0001로 감소
            'ETHUSDT': 0.0001,   # 기존 0.001에서 0.0001로 감소
            'BNBUSDT': 0.001     # 기존 0.01에서 0.001로 감소
        }
        
        # 이메일 알림 기능 초기화
        self.enable_email_notifications = enable_email_notifications
        self.email_sender = None
        
        if self.enable_email_notifications:
            try:
                # SMTP 설정 확인
                smtp_host = get_env_with_fallback('SMTP_HOST', LEGACY_SMTP_ENV_KEYS['host'])
                smtp_port = get_env_with_fallback('SMTP_PORT')
                smtp_user = get_env_with_fallback('SMTP_USER', LEGACY_SMTP_ENV_KEYS['user'])
                smtp_pass = get_env_with_fallback('SMTP_PASS', LEGACY_SMTP_ENV_KEYS['pass'])
                smtp_recipient = get_env_with_fallback('SMTP_RECIPIENT', LEGACY_SMTP_ENV_KEYS['recipient'])
                
                if all([smtp_host, smtp_port, smtp_user, smtp_pass, smtp_recipient]):
                    self.email_sender = EmailSender(
                        smtp_host=smtp_host,
                        smtp_port=int(smtp_port),
                        smtp_user=smtp_user,
                        smtp_pass=smtp_pass,
                        default_recipients=[smtp_recipient]
                    )
                    logger.info("이메일 알림 기능 초기화 완료")
                else:
                    logger.warning("이메일 알림을 위한 SMTP 설정이 불완전합니다.")
                    self.enable_email_notifications = False
            except Exception as e:
                logger.warning(f"이메일 알림 기능 초기화 실패: {e}")
                self.enable_email_notifications = False
        
        logger.info("바이낸스 선물 거래 시스템 초기화 완료")
        logger.info(f"API 키: {self.api_key[:10]}...")
        logger.info(f"이메일 알림: {'활성화' if self.enable_email_notifications else '비활성화'}")
    
    def _get_server_time(self) -> int:
        """바이낸스 서버 시간 조회"""
        try:
            response = requests.get('https://fapi.binance.com/fapi/v1/time', timeout=10)
            response.raise_for_status()
            return response.json()['serverTime']
        except Exception as e:
            logger.error(f"서버 시간 조회 실패: {e}")
            return int(time.time() * 1000)
    
    def _create_signature(self, message: str) -> str:
        """HMAC SHA256 서명 생성"""
        return hmac.new(
            key=self.secret_key.encode('utf-8'),
            msg=message.encode('utf-8'),
            digestmod=hashlib.sha256
        ).hexdigest()
    
    def _make_request(self, method: str, endpoint: str, params: Dict = None, signed: bool = False) -> Dict:
        """API 요청 실행"""
        if params is None:
            params = {}
        
        url = f"{self.base_url}{endpoint}"
        
        if signed:
            # 서명이 필요한 요청
            timestamp = self._get_server_time()
            params['timestamp'] = timestamp
            
            # 쿼리 스트링 생성
            query_string = '&'.join([f"{k}={v}" for k, v in params.items()])
            signature = self._create_signature(query_string)
            params['signature'] = signature
        
        try:
            if method.upper() == 'GET':
                response = requests.get(url, params=params, headers=self.headers, timeout=10)
            elif method.upper() == 'POST':
                response = requests.post(url, params=params, headers=self.headers, timeout=10)
            elif method.upper() == 'DELETE':
                response = requests.delete(url, params=params, headers=self.headers, timeout=10)
            else:
                raise ValueError(f"지원되지 않는 HTTP 메서드: {method}")
            
            response.raise_for_status()
            return response.json()
            
        except requests.exceptions.RequestException as e:
            logger.error(f"API 요청 실패 ({method} {endpoint}): {e}")
            if hasattr(e, 'response') and e.response is not None:
                try:
                    error_data = e.response.json()
                    logger.error(f"에러 상세: {error_data}")
                except:
                    logger.error(f"응답 내용: {e.response.text}")
            raise
    
    def get_account_info(self) -> Dict:
        """계좌 정보 조회"""
        try:
            account_info = self._make_request('GET', '/fapi/v2/account', signed=True)
            logger.info("계좌 정보 조회 성공")
            return account_info
        except Exception as e:
            logger.error(f"계좌 정보 조회 실패: {e}")
            raise
    
    def get_balance(self) -> List[Dict]:
        """계좌 잔고 조회"""
        try:
            balance = self._make_request('GET', '/fapi/v2/balance', signed=True)
            logger.info("잔고 조회 성공")
            return balance
        except Exception as e:
            logger.error(f"잔고 조회 실패: {e}")
            raise
    
    def get_spot_balance(self) -> List[Dict]:
        """현물 계좌 잔고 조회"""
        try:
            # 현물 계좌 API 엔드포인트 사용
            spot_url = 'https://api.binance.com'
            headers = {'X-MBX-APIKEY': self.api_key}
            
            timestamp = self._get_server_time()
            params = {'timestamp': timestamp}
            query_string = '&'.join([f"{k}={v}" for k, v in params.items()])
            signature = self._create_signature(query_string)
            params['signature'] = signature
            
            response = requests.get(f"{spot_url}/api/v3/account", params=params, headers=headers, timeout=10)
            response.raise_for_status()
            
            spot_account = response.json()
            balances = spot_account.get('balances', [])
            
            # 0이 아닌 잔고만 필터링
            non_zero_balances = []
            for balance in balances:
                free = float(balance['free'])
                locked = float(balance['locked'])
                if free > 0 or locked > 0:
                    non_zero_balances.append({
                        'asset': balance['asset'],
                        'free': free,
                        'locked': locked,
                        'total': free + locked
                    })
            
            logger.info(f"현물 계좌 잔고 조회 성공: {len(non_zero_balances)}개 자산")
            return non_zero_balances
            
        except Exception as e:
            logger.error(f"현물 계좌 잔고 조회 실패: {e}")
            return []
    
    def transfer_to_futures(self, asset: str, amount: float) -> Dict:
        """현물에서 선물로 자금 이체"""
        try:
            # 현물 API 엔드포인트 사용
            spot_url = 'https://api.binance.com'
            headers = {'X-MBX-APIKEY': self.api_key}
            
            timestamp = self._get_server_time()
            params = {
                'asset': asset,
                'amount': str(amount),
                'type': 1,  # 1: 현물 → 선물, 2: 선물 → 현물
                'timestamp': timestamp
            }
            
            query_string = '&'.join([f"{k}={v}" for k, v in params.items()])
            signature = self._create_signature(query_string)
            params['signature'] = signature
            
            response = requests.post(f"{spot_url}/sapi/v1/futures/transfer", params=params, headers=headers, timeout=10)
            response.raise_for_status()
            
            result = response.json()
            logger.info(f"선물 계좌로 이체 성공: {amount} {asset}")
            return result
            
        except Exception as e:
            logger.error(f"선물 계좌 이체 실패: {e}")
            if hasattr(e, 'response') and e.response is not None:
                try:
                    error_data = e.response.json()
                    logger.error(f"이체 에러 상세: {error_data}")
                except:
                    logger.error(f"이체 응답 내용: {e.response.text}")
            raise
    
    def get_positions(self) -> List[Dict]:
        """포지션 정보 조회"""
        try:
            account_info = self.get_account_info()
            positions = [pos for pos in account_info['positions'] if float(pos['positionAmt']) != 0]
            logger.info(f"활성 포지션 {len(positions)}개 조회")
            return positions
        except Exception as e:
            logger.error(f"포지션 조회 실패: {e}")
            raise
    
    def get_position_entry_price(self, symbol: str) -> Optional[float]:
        """특정 심볼의 포지션 진입가 조회"""
        try:
            positions = self.get_positions()
            for pos in positions:
                if pos['symbol'] == symbol:
                    entry_price = float(pos['entryPrice'])
                    position_amt = float(pos['positionAmt'])
                    logger.info(f"{symbol} 포지션 진입가: {entry_price:.4f} (수량: {position_amt})")
                    return entry_price
            
            logger.debug(f"{symbol} 포지션이 없습니다")
            return None
            
        except Exception as e:
            logger.error(f"진입가 조회 실패: {e}")
            return None
    
    def get_order_history(self, symbol: str = None, limit: int = 100) -> List[Dict]:
        """주문 내역 조회"""
        try:
            params = {'limit': limit}
            if symbol:
                params['symbol'] = symbol
            
            orders = self._make_request('GET', '/fapi/v1/allOrders', params=params, signed=True)
            logger.info(f"주문 내역 {len(orders)}개 조회")
            return orders
        except Exception as e:
            logger.error(f"주문 내역 조회 실패: {e}")
            raise
    
    def get_symbol_info(self, symbol: str) -> Dict:
        """심볼 정보 조회"""
        try:
            exchange_info = self._make_request('GET', '/fapi/v1/exchangeInfo')
            for symbol_info in exchange_info['symbols']:
                if symbol_info['symbol'] == symbol:
                    return symbol_info
            raise ValueError(f"심볼 {symbol}을 찾을 수 없습니다")
        except Exception as e:
            logger.error(f"심볼 정보 조회 실패: {e}")
            raise
    
    def get_current_price(self, symbol: str) -> float:
        """현재 가격 조회"""
        try:
            ticker = self._make_request('GET', '/fapi/v1/ticker/price', {'symbol': symbol})
            price = float(ticker['price'])
            logger.info(f"{symbol} 현재 가격: {price}")
            return price
        except Exception as e:
            logger.error(f"가격 조회 실패: {e}")
            raise
    
    def _format_quantity(self, symbol: str, quantity: float) -> str:
        """수량 포맷팅 (바이낸스 규칙에 맞게, 소액 테스트 모드 지원)"""
        try:
            # 소액 테스트 모드에서는 매우 작은 수량도 허용
            if quantity <= 0:
                logger.error(f"잘못된 수량: {quantity}")
                return "0.001"  # 기본 최소값 반환
            
            # 심볼 정보에서 정확한 정밀도 가져오기
            symbol_info = self.get_symbol_info(symbol)
            
            # LOT_SIZE 필터에서 stepSize 확인
            step_size = None
            for filter_info in symbol_info['filters']:
                if filter_info['filterType'] == 'LOT_SIZE':
                    step_size = float(filter_info['stepSize'])
                    break
            
            if step_size is None:
                # 기본값 사용 (소액 테스트용으로 더 유연하게)
                if quantity >= 1:
                    return str(int(quantity))
                else:
                    # 소액 테스트를 위해 더 많은 소수점 자리 허용
                    formatted = f"{quantity:.6f}".rstrip('0').rstrip('.')
                    return formatted if formatted else "0.001"
            
            # stepSize에 맞춰 수량 조정 (소액 테스트를 위해 관대하게)
            try:
                decimal_places = len(str(step_size).split('.')[-1]) if '.' in str(step_size) else 0
                adjusted_quantity = Decimal(str(quantity)).quantize(
                    Decimal(str(step_size)), 
                    rounding=ROUND_DOWN
                )
                
                # 조정된 수량이 0이면 최소 스텝 사이즈 사용
                if adjusted_quantity <= 0:
                    logger.info(f"🧪 수량이 0이 되어 최소 스텝 사이즈 {step_size} 사용")
                    adjusted_quantity = Decimal(str(step_size))
                
                return str(adjusted_quantity)
            except:
                # 예외 발생시 기본 포맷팅
                return f"{quantity:.6f}".rstrip('0').rstrip('.') or "0.001"
            
        except Exception as e:
            logger.warning(f"수량 포맷팅 실패, 기본 방식 사용: {e}")
            # 기본 포맷팅 (소액 테스트용으로 관대하게)
            if quantity >= 1:
                return str(int(quantity))
            else:
                formatted = f"{quantity:.6f}".rstrip('0').rstrip('.')
                return formatted if formatted else "0.001"
    
    def place_market_order(self, symbol: str, side: str, quantity: float, 
                          reduce_only: bool = False, send_notification: bool = True) -> Dict:
        """
        시장가 주문 실행
        
        Args:
            symbol: 거래 심볼 (예: 'BTCUSDT')
            side: 'BUY' 또는 'SELL'
            quantity: 주문 수량
            reduce_only: 포지션 감소 전용 주문 여부
            send_notification: 이메일 알림 발송 여부
        
        Returns:
            주문 결과 딕셔너리
        """
        try:
            # 입력값 검증
            if side.upper() not in ['BUY', 'SELL']:
                raise ValueError("side는 'BUY' 또는 'SELL'이어야 합니다")
            
            if quantity <= 0:
                raise ValueError("수량은 0보다 커야 합니다")
            
            # 수량 포맷팅
            formatted_quantity = self._format_quantity(symbol, quantity)
            
            # 주문 파라미터
            params = {
                'symbol': symbol,
                'side': side.upper(),
                'type': 'MARKET',
                'quantity': formatted_quantity
            }
            
            if reduce_only:
                params['reduceOnly'] = 'true'
            
            logger.info(f"시장가 주문 실행: {symbol} {side} {formatted_quantity}")
            
            # 현재 가격 조회 (알림용)
            current_price = None
            try:
                current_price = self.get_current_price(symbol)
            except:
                pass
            
            # 주문 실행
            result = self._make_request('POST', '/fapi/v1/order', params=params, signed=True)
            
            logger.info(f"주문 성공: OrderId={result.get('orderId')}, Status={result.get('status')}")
            
            # 이메일 알림 발송
            if send_notification:
                trade_type = 'EXIT' if reduce_only else 'ENTRY'
                self.send_trade_notification(
                    trade_type=trade_type,
                    symbol=symbol,
                    side=side.upper(),
                    quantity=quantity,
                    price=current_price,
                    reason="시장가 주문 실행",
                    order_result=result
                )
            
            return result
            
        except Exception as e:
            logger.error(f"주문 실패: {e}")
            
            # 오류 알림 발송
            if send_notification:
                self.send_trade_notification(
                    trade_type='ERROR',
                    symbol=symbol,
                    side=side,
                    quantity=quantity,
                    reason=f"시장가 주문 실패: {str(e)}"
                )
            raise
    
    def place_limit_order(self, symbol: str, side: str, quantity: float, price: float,
                         time_in_force: str = 'GTC', reduce_only: bool = False, 
                         send_notification: bool = True) -> Dict:
        """
        지정가 주문 실행
        
        Args:
            symbol: 거래 심볼
            side: 'BUY' 또는 'SELL'
            quantity: 주문 수량
            price: 주문 가격
            time_in_force: 'GTC', 'IOC', 'FOK'
            reduce_only: 포지션 감소 전용 주문 여부
            send_notification: 이메일 알림 발송 여부
        
        Returns:
            주문 결과 딕셔너리
        """
        try:
            # 입력값 검증
            if side.upper() not in ['BUY', 'SELL']:
                raise ValueError("side는 'BUY' 또는 'SELL'이어야 합니다")
            
            if quantity <= 0 or price <= 0:
                raise ValueError("수량과 가격은 0보다 커야 합니다")
            
            # 수량 포맷팅
            formatted_quantity = self._format_quantity(symbol, quantity)
            
            # 주문 파라미터
            params = {
                'symbol': symbol,
                'side': side.upper(),
                'type': 'LIMIT',
                'quantity': formatted_quantity,
                'price': str(price),
                'timeInForce': time_in_force
            }
            
            if reduce_only:
                params['reduceOnly'] = 'true'
            
            logger.info(f"지정가 주문 실행: {symbol} {side} {formatted_quantity} @ {price}")
            
            # 주문 실행
            result = self._make_request('POST', '/fapi/v1/order', params=params, signed=True)
            
            logger.info(f"주문 성공: OrderId={result.get('orderId')}, Status={result.get('status')}")
            
            # 이메일 알림 발송
            if send_notification:
                trade_type = 'EXIT' if reduce_only else 'ENTRY'
                self.send_trade_notification(
                    trade_type=trade_type,
                    symbol=symbol,
                    side=side.upper(),
                    quantity=quantity,
                    price=price,
                    reason="지정가 주문 실행",
                    order_result=result
                )
            
            return result
            
        except Exception as e:
            logger.error(f"주문 실패: {e}")
            
            # 오류 알림 발송
            if send_notification:
                self.send_trade_notification(
                    trade_type='ERROR',
                    symbol=symbol,
                    side=side,
                    quantity=quantity,
                    price=price,
                    reason=f"지정가 주문 실패: {str(e)}"
                )
            
            raise
    
    def cancel_order(self, symbol: str, order_id: int) -> Dict:
        """주문 취소"""
        try:
            params = {
                'symbol': symbol,
                'orderId': order_id
            }
            
            result = self._make_request('DELETE', '/fapi/v1/order', params=params, signed=True)
            logger.info(f"주문 취소 성공: OrderId={order_id}")
            return result
            
        except Exception as e:
            logger.error(f"주문 취소 실패: {e}")
            raise
    
    def cancel_all_orders(self, symbol: str) -> Dict:
        """특정 심볼의 모든 주문 취소"""
        try:
            params = {'symbol': symbol}
            result = self._make_request('DELETE', '/fapi/v1/allOpenOrders', params=params, signed=True)
            logger.info(f"{symbol} 모든 주문 취소 성공")
            return result
            
        except Exception as e:
            logger.error(f"모든 주문 취소 실패: {e}")
            raise
    
    def close_position(self, symbol: str, send_notification: bool = True) -> Dict:
        """포지션 전체 청산"""
        try:
            positions = self.get_positions()
            target_position = None
            
            for pos in positions:
                if pos['symbol'] == symbol:
                    target_position = pos
                    break
            
            if not target_position:
                logger.info(f"{symbol} 포지션이 없습니다")
                return {'message': 'No position to close'}
            
            position_amt = float(target_position['positionAmt'])
            
            if position_amt == 0:
                logger.info(f"{symbol} 포지션이 없습니다")
                return {'message': 'No position to close'}
            
            # 포지션 방향에 따라 반대 주문
            side = 'SELL' if position_amt > 0 else 'BUY'
            quantity = abs(position_amt)
            
            logger.info(f"{symbol} 포지션 청산: {side} {quantity}")
            
            # 청산 주문 실행 (알림 포함)
            return self.place_market_order(symbol, side, quantity, reduce_only=True, 
                                         send_notification=send_notification)
            
        except Exception as e:
            logger.error(f"포지션 청산 실패: {e}")
            
            # 오류 알림 발송
            if send_notification:
                self.send_trade_notification(
                    trade_type='ERROR',
                    symbol=symbol,
                    side='CLOSE',
                    reason=f"포지션 청산 실패: {str(e)}"
                )
            
            raise
    
    def set_leverage(self, symbol: str, leverage: int) -> Dict:
        """레버리지 설정"""
        try:
            params = {
                'symbol': symbol,
                'leverage': leverage
            }
            
            result = self._make_request('POST', '/fapi/v1/leverage', params=params, signed=True)
            logger.info(f"{symbol} 레버리지 {leverage}배 설정 완료")
            return result
            
        except Exception as e:
            logger.error(f"레버리지 설정 실패: {e}")
            raise
    
    def get_open_orders(self, symbol: str = None) -> List[Dict]:
        """미체결 주문 조회"""
        try:
            params = {}
            if symbol:
                params['symbol'] = symbol
            
            orders = self._make_request('GET', '/fapi/v1/openOrders', params=params, signed=True)
            logger.info(f"미체결 주문 {len(orders)}개 조회")
            return orders
            
        except Exception as e:
            logger.error(f"미체결 주문 조회 실패: {e}")
            raise
    
    def send_trade_notification(self, trade_type: str, symbol: str, side: str, 
                              quantity: float = None, price: float = None, 
                              leverage: int = None, reason: str = "", 
                              order_result: Dict = None) -> bool:
        """
        거래 실행 시 이메일 알림 발송
        
        Args:
            trade_type: 거래 유형 ('ENTRY', 'EXIT', 'ERROR')
            symbol: 거래 심볼
            side: 거래 방향 ('BUY', 'SELL', 'CLOSE')
            quantity: 거래 수량
            price: 거래 가격
            leverage: 레버리지
            reason: 거래 사유
            order_result: 주문 결과 딕셔너리
        
        Returns:
            bool: 이메일 발송 성공 여부
        """
        if not self.enable_email_notifications or not self.email_sender:
            return False
        
        try:
            now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            # 거래 유형별 이모지 및 제목
            if trade_type == 'ENTRY':
                emoji = "🚀" if side == 'BUY' else "📉" if side == 'SELL' else "⚡"
                action = "진입"
            elif trade_type == 'EXIT':
                emoji = "🔚"
                action = "청산"
            else:  # ERROR
                emoji = "❌"
                action = "오류"
            
            subject = f"{emoji} [{symbol}] {action} 알림 - {now}"
            
            # 현재 계좌 정보 조회
            try:
                account_info = self.get_account_info()
                portfolio_stats = self.get_portfolio_stats()
                current_price = self.get_current_price(symbol) if symbol else None
                
                # 진입 시에는 포지션이 업데이트될 시간을 주기 위해 잠깐 대기
                if trade_type == 'ENTRY':
                    import time
                    time.sleep(1)  # 1초 대기
                
                positions = self.get_positions()
                open_orders = self.get_open_orders(symbol)
            except Exception as e:
                logger.error(f"계좌 정보 조회 실패: {e}")
                account_info = {}
                portfolio_stats = {}
                current_price = None
                positions = []
                open_orders = []
            
            # 거래 정보 구성
            trade_info = {
                "거래 유형": action,
                "심볼": symbol,
                "방향": side,
                "수량": f"{quantity:.6f}" if quantity else "N/A",
                "가격": f"{price:.4f} USDT" if price else "시장가",
                "레버리지": f"{leverage}배" if leverage else "N/A",
                "거래 사유": reason,
                "실행 시간": now
            }
            
            # 주문 결과 정보
            order_info = {}
            if order_result:
                order_info = {
                    "주문 ID": order_result.get('orderId', 'N/A'),
                    "주문 상태": order_result.get('status', 'N/A'),
                    "체결 수량": order_result.get('executedQty', 'N/A'),
                    "체결 가격": order_result.get('avgPrice', order_result.get('price', 'N/A'))
                }
            
            # 현재 계좌 상태
            account_status = {}
            if portfolio_stats:
                account_status = {
                    "총 지갑 잔고": f"{portfolio_stats.get('total_wallet_balance', 0):.4f} USDT",
                    "사용 가능한 잔고": f"{portfolio_stats.get('available_balance', 0):.4f} USDT",
                    "사용 중인 마진": f"{portfolio_stats.get('used_margin', 0):.4f} USDT",
                    "마진 사용률": f"{portfolio_stats.get('margin_ratio_percent', 0):.1f}%",
                    "총 미실현 손익": f"{portfolio_stats.get('total_unrealized_pnl', 0):.4f} USDT",
                    "총 포지션 가치": f"{portfolio_stats.get('total_position_value', 0):.4f} USDT"
                }
            
            # 현재 포지션 정보
            position_info = []
            if positions:
                for pos in positions:
                    size = float(pos['positionAmt'])
                    entry_price = float(pos['entryPrice'])
                    mark_price = float(pos.get('markPrice', 0))
                    if mark_price == 0:
                        mark_price = self.get_current_price(pos['symbol'])
                    unrealized_pnl = float(pos.get('unRealizedProfit', 0))
                    pnl_percentage = (unrealized_pnl / (size * entry_price) * 100) if size != 0 else 0
                    
                    position_info.append({
                        "심볼": pos['symbol'],
                        "방향": "LONG" if size > 0 else "SHORT",
                        "수량": f"{abs(size):.6f}",
                        "진입가": f"{entry_price:.4f}",
                        "현재가": f"{mark_price:.4f}",
                        "미실현 손익": f"{unrealized_pnl:.4f} USDT ({pnl_percentage:.2f}%)"
                    })
            
            # 미체결 주문 정보
            pending_orders = []
            if open_orders:
                for order in open_orders:
                    pending_orders.append({
                        "심볼": order['symbol'],
                        "방향": order['side'],
                        "유형": order['type'],
                        "수량": order['origQty'],
                        "가격": order.get('price', '시장가'),
                        "상태": order['status']
                    })
            
            # 시장 정보
            market_info = {}
            if current_price:
                market_info[f"{symbol} 현재가"] = f"{current_price:.4f} USDT"
            
            # HTML 본문 구성
            content = f"""
            <h2>{emoji} {symbol} {action} 알림</h2>
            <p><strong>거래가 실행되었습니다!</strong></p>
            
            <div style="background-color: #f8f9fa; padding: 20px; border-radius: 10px; margin: 20px 0;">
                <h3 style="margin-top: 0;">거래 정보</h3>
                <table style="width: 100%; border-collapse: collapse;">
                    <tr><td style="padding: 8px; font-weight: bold;">거래 유형</td><td style="padding: 8px;">{trade_info['거래 유형']}</td></tr>
                    <tr><td style="padding: 8px; font-weight: bold;">심볼</td><td style="padding: 8px;">{trade_info['심볼']}</td></tr>
                    <tr><td style="padding: 8px; font-weight: bold;">방향</td><td style="padding: 8px;">{trade_info['방향']}</td></tr>
                    <tr><td style="padding: 8px; font-weight: bold;">수량</td><td style="padding: 8px;">{trade_info['수량']}</td></tr>
                    <tr><td style="padding: 8px; font-weight: bold;">가격</td><td style="padding: 8px;">{trade_info['가격']}</td></tr>
                    <tr><td style="padding: 8px; font-weight: bold;">레버리지</td><td style="padding: 8px;">{trade_info['레버리지']}</td></tr>
                    <tr><td style="padding: 8px; font-weight: bold;">거래 사유</td><td style="padding: 8px;">{trade_info['거래 사유']}</td></tr>
                    <tr><td style="padding: 8px; font-weight: bold;">실행 시간</td><td style="padding: 8px;">{trade_info['실행 시간']}</td></tr>
                </table>
            </div>
            """
            
            if order_info:
                content += f"""
                <div style="background-color: #e3f2fd; padding: 20px; border-radius: 10px; margin: 20px 0;">
                    <h3 style="margin-top: 0;">주문 결과</h3>
                    <table style="width: 100%; border-collapse: collapse;">
                        <tr><td style="padding: 8px; font-weight: bold;">주문 ID</td><td style="padding: 8px;">{order_info['주문 ID']}</td></tr>
                        <tr><td style="padding: 8px; font-weight: bold;">주문 상태</td><td style="padding: 8px;">{order_info['주문 상태']}</td></tr>
                        <tr><td style="padding: 8px; font-weight: bold;">체결 수량</td><td style="padding: 8px;">{order_info['체결 수량']}</td></tr>
                        <tr><td style="padding: 8px; font-weight: bold;">체결 가격</td><td style="padding: 8px;">{order_info['체결 가격']}</td></tr>
                    </table>
                </div>
                """
            
            if account_status:
                content += f"""
                <div style="background-color: #fff3e0; padding: 20px; border-radius: 10px; margin: 20px 0;">
                    <h3 style="margin-top: 0;">계좌 상태</h3>
                    <table style="width: 100%; border-collapse: collapse;">
                        {''.join(f'<tr><td style="padding: 8px; font-weight: bold;">{k}</td><td style="padding: 8px;">{v}</td></tr>' for k, v in account_status.items())}
                    </table>
                </div>
                """
            
            if position_info:
                content += f"""
                <div style="background-color: #e8f5e9; padding: 20px; border-radius: 10px; margin: 20px 0;">
                    <h3 style="margin-top: 0;">현재 포지션</h3>
                    <table style="width: 100%; border-collapse: collapse;">
                        <tr style="background-color: #f5f5f5;">
                            <th style="padding: 8px; text-align: left;">심볼</th>
                            <th style="padding: 8px; text-align: left;">방향</th>
                            <th style="padding: 8px; text-align: left;">수량</th>
                            <th style="padding: 8px; text-align: left;">진입가</th>
                            <th style="padding: 8px; text-align: left;">현재가</th>
                            <th style="padding: 8px; text-align: left;">미실현 손익</th>
                        </tr>
                        {''.join(f'''
                        <tr>
                            <td style="padding: 8px;">{pos['심볼']}</td>
                            <td style="padding: 8px;">{pos['방향']}</td>
                            <td style="padding: 8px;">{pos['수량']}</td>
                            <td style="padding: 8px;">{pos['진입가']}</td>
                            <td style="padding: 8px;">{pos['현재가']}</td>
                            <td style="padding: 8px;">{pos['미실현 손익']}</td>
                        </tr>
                        ''' for pos in position_info)}
                    </table>
                </div>
                """
            
            if pending_orders:
                content += f"""
                <div style="background-color: #fce4ec; padding: 20px; border-radius: 10px; margin: 20px 0;">
                    <h3 style="margin-top: 0;">미체결 주문</h3>
                    <table style="width: 100%; border-collapse: collapse;">
                        <tr style="background-color: #f5f5f5;">
                            <th style="padding: 8px; text-align: left;">심볼</th>
                            <th style="padding: 8px; text-align: left;">방향</th>
                            <th style="padding: 8px; text-align: left;">유형</th>
                            <th style="padding: 8px; text-align: left;">수량</th>
                            <th style="padding: 8px; text-align: left;">가격</th>
                            <th style="padding: 8px; text-align: left;">상태</th>
                        </tr>
                        {''.join(f'''
                        <tr>
                            <td style="padding: 8px;">{order['심볼']}</td>
                            <td style="padding: 8px;">{order['방향']}</td>
                            <td style="padding: 8px;">{order['유형']}</td>
                            <td style="padding: 8px;">{order['수량']}</td>
                            <td style="padding: 8px;">{order['가격']}</td>
                            <td style="padding: 8px;">{order['상태']}</td>
                        </tr>
                        ''' for order in pending_orders)}
                    </table>
                </div>
                """
            
            if market_info:
                content += f"""
                <div style="background-color: #e8eaf6; padding: 20px; border-radius: 10px; margin: 20px 0;">
                    <h3 style="margin-top: 0;">시장 정보</h3>
                    <table style="width: 100%; border-collapse: collapse;">
                        {''.join(f'<tr><td style="padding: 8px; font-weight: bold;">{k}</td><td style="padding: 8px;">{v}</td></tr>' for k, v in market_info.items())}
                    </table>
                </div>
                """
            
            content += f"""
            <div style="font-size: 12px; color: #666; margin-top: 30px; text-align: center;">
                <p>이 메일은 자동으로 생성되었습니다.</p>
                <p>발송 시간: {now}</p>
            </div>
            """
            
            if trade_type == 'ERROR':
                content = f"""
                <h2>❌ 거래 오류 알림</h2>
                <p><strong>거래 실행 중 오류가 발생했습니다.</strong></p>
                <p>오류 내용: {reason}</p>
                """
            
            # 템플릿 데이터 구성
            template_data = {
                "거래 정보": trade_info
            }
            
            if order_info:
                template_data["주문 결과"] = order_info
            
            if market_info:
                template_data["시장 정보"] = market_info
            
            if account_status:
                template_data["계좌 상태"] = account_status
            
            if position_info:
                template_data["현재 포지션"] = position_info
            
            if pending_orders:
                template_data["미체결 주문"] = pending_orders
            
            # 이메일 발송
            success = self.email_sender.send_email(
                subject=subject,
                body=content,
                html=True,
                template_data=template_data
            )
            
            if success:
                logger.info(f"거래 알림 이메일 발송 성공: {action} - {symbol}")
            else:
                logger.error(f"거래 알림 이메일 발송 실패: {action} - {symbol}")
            
            return success
            
        except Exception as e:
            logger.error(f"거래 알림 이메일 발송 중 오류: {e}")
            return False
    
    def print_account_summary(self, symbol: str = 'SOLUSDT', leverage: int = None):
        """계좌 요약 정보 출력 (최대 포지션 크기 정보 포함)"""
        try:
            print("\n" + "="*60)
            print("바이낸스 선물 계좌 요약 (최대 잔고 투입 모드)")
            print("="*60)
            
            # 계좌 정보 조회
            account = self.get_account_info()
            available_balance = float(account['availableBalance'])
            total_wallet_balance = float(account['totalWalletBalance'])
            total_unrealized_profit = float(account['totalUnrealizedProfit'])
            
            # 기본 계좌 정보 출력
            print(f"총 지갑 잔고: {total_wallet_balance:.4f} USDT")
            print(f"사용 가능한 잔고: {available_balance:.4f} USDT")
            print(f"총 미실현 손익: {total_unrealized_profit:.4f} USDT")
            
            # 최대 포지션 크기 정보 (leverage 파라미터가 제공된 경우)
            if leverage and available_balance > 0:
                print(f"\n🚀 최대 포지션 크기 정보 ({symbol}):")
                try:
                    current_price = self.get_current_price(symbol)
                    max_quantity = self.get_max_position_size(symbol, leverage, 0.95)
                    max_value = max_quantity * current_price
                    
                    print(f"  현재 가격: {current_price:.4f} USDT")
                    print(f"  레버리지: {leverage}배")
                    print(f"  최대 주문 수량: {max_quantity:.6f} {symbol.replace('USDT', '')}")
                    print(f"  최대 포지션 가치: {max_value:.4f} USDT")
                    print(f"  필요 마진: {max_value/leverage:.4f} USDT")
                except Exception as e:
                    print(f"  최대 포지션 크기 계산 실패: {e}")
            
            # 활성 포지션
            positions = self.get_positions()
            if positions:
                print(f"\n📈 활성 포지션 ({len(positions)}개):")
                for pos in positions:
                    if float(pos['positionAmt']) != 0:  # 포지션이 있는 경우만
                        side = "LONG" if float(pos['positionAmt']) > 0 else "SHORT"
                        side_emoji = "🟢" if side == "LONG" else "🔴"
                        size = abs(float(pos['positionAmt']))
                        entry_price = float(pos['entryPrice'])
                        
                        # 현재 가격 조회 (markPrice가 없는 경우 대체)
                        try:
                            current_price = float(pos.get('markPrice', self.get_current_price(symbol)))
                        except:
                            current_price = self.get_current_price(symbol)
                        
                        # 미실현 손익 계산
                        try:
                            unrealized_pnl = float(pos.get('unRealizedProfit', 0))
                        except:
                            unrealized_pnl = (current_price - entry_price) * size if side == "LONG" else (entry_price - current_price) * size
                        
                        position_value = size * current_price
                        pnl_percentage = (unrealized_pnl / (size * entry_price) * 100) if size != 0 else 0
                        
                        print(f"  {side_emoji} {pos['symbol']}: {side} {size:.6f}")
                        print(f"     진입가: {entry_price:.4f} | 현재가: {current_price:.4f}")
                        print(f"     {'💰' if unrealized_pnl > 0 else '📉' if unrealized_pnl < 0 else '➖'} PnL: {unrealized_pnl:.4f} USDT ({pnl_percentage:.2f}%)")
                        print(f"     포지션 가치: {position_value:.4f} USDT")
            else:
                print("\n📈 활성 포지션: 없음")
            
            # 미체결 주문
            open_orders = self.get_open_orders()
            if open_orders:
                print(f"\n⏳ 미체결 주문 ({len(open_orders)}개):")
                for order in open_orders:
                    order_type = order.get('type', 'UNKNOWN')
                    print(f"  {order['symbol']}: {order['side']} {order['origQty']} @ {order['price']} ({order_type})")
            else:
                print("\n⏳ 미체결 주문: 없음")
            
            # 투자 가능 현황
            if available_balance > 0:
                print(f"\n💡 투자 가능 현황:")
                print(f"  사용 가능 잔고: {available_balance:.4f} USDT")
                
                # 다양한 레버리지별 최대 투자 가능액
                for lev in [1, 3, 5, 10, 20]:
                    max_investment = available_balance * lev * 0.95
                    print(f"  {lev:2d}배 레버리지: 최대 {max_investment:,.0f} USDT 투자 가능")
            
            print("="*60)
            
        except Exception as e:
            logger.error(f"계좌 요약 출력 실패: {e}")
            # 기본 정보라도 출력 시도
            try:
                account = self.get_account_info()
                print(f"\n기본 계좌 정보:")
                print(f"사용 가능한 잔고: {float(account['availableBalance']):.4f} USDT")
                print(f"총 미실현 손익: {float(account['totalUnrealizedProfit']):.4f} USDT")
            except:
                print("계좌 정보를 가져올 수 없습니다.")
    
    def get_max_position_size(self, symbol: str, leverage: int = 1, margin_ratio: float = 0.95) -> float:
        """
        사용 가능한 최대 포지션 크기 계산
        
        Args:
            symbol: 거래 심볼
            leverage: 레버리지 배수
            margin_ratio: 마진 사용 비율 (0.95 = 95%, 안전 마진 고려)
        
        Returns:
            최대 주문 가능 수량
        """
        try:
            # 계좌 정보 조회
            account = self.get_account_info()
            available_balance = float(account['availableBalance'])
            
            # 현재 가격 조회
            current_price = self.get_current_price(symbol)
            
            # 바이낸스 선물 최소 명목가치 (5 USDT)
            MIN_NOTIONAL_VALUE = 5.0
            
            # 최대 포지션 가치 계산 (레버리지 적용)
            max_position_value = available_balance * leverage * margin_ratio
            
            # 수량 계산
            max_quantity = max_position_value / current_price
            
            # 바이낸스 최소 명목가치 확인 및 조정
            if max_quantity * current_price < MIN_NOTIONAL_VALUE:
                # 소액 테스트 모드: 최소 명목가치를 만족하는 수량으로 조정
                min_quantity_for_notional = MIN_NOTIONAL_VALUE / current_price
                
                if available_balance > 0:
                    logger.warning(f"🧪 소액 테스트 모드: 최소 명목가치({MIN_NOTIONAL_VALUE} USDT) 만족을 위해 수량 조정")
                    logger.warning(f"   원래 수량: {max_quantity:.6f} → 조정 수량: {min_quantity_for_notional:.6f}")
                    logger.warning(f"   명목가치: {min_quantity_for_notional * current_price:.2f} USDT")
                    max_quantity = min_quantity_for_notional
                else:
                    # 잔고가 0이면 최소 수량 사용
                    min_qty = self.min_quantities.get(symbol, 0.001)
                    logger.warning(f"🧪 소액 테스트 모드: 잔고 부족이지만 최소 수량 {min_qty}로 강제 실행 시도")
                    max_quantity = min_qty
            
            logger.info(f"최대 포지션 크기 계산: {symbol}")
            logger.info(f"  사용 가능 잔고: {available_balance:.4f} USDT")
            logger.info(f"  레버리지: {leverage}배")
            logger.info(f"  현재 가격: {current_price:.4f}")
            logger.info(f"  최대 포지션 가치: {max_position_value:.4f} USDT")
            logger.info(f"  최대 수량: {max_quantity:.6f}")
            logger.info(f"  명목가치: {max_quantity * current_price:.2f} USDT")
            
            return max_quantity
            
        except Exception as e:
            logger.error(f"최대 포지션 크기 계산 실패: {e}")
            return 0
    
    def place_max_market_order(self, symbol: str, side: str, leverage: int = 1, 
                              margin_ratio: float = 0.95, reduce_only: bool = False,
                              send_notification: bool = True) -> Dict:
        """
        최대 잔고로 시장가 주문 실행
        
        Args:
            symbol: 거래 심볼 (예: 'SOLUSDT')
            side: 'BUY' 또는 'SELL'
            leverage: 레버리지 배수
            margin_ratio: 마진 사용 비율 (0.95 = 95%)
            reduce_only: 포지션 감소 전용 주문 여부
            send_notification: 이메일 알림 발송 여부
        
        Returns:
            주문 결과 딕셔너리
        """
        try:
            # 레버리지 설정
            self.set_leverage(symbol, leverage)
            
            # 최대 포지션 크기 계산
            max_quantity = self.get_max_position_size(symbol, leverage, margin_ratio)
            
            # 소액 테스트 모드: 수량이 0이거나 매우 작아도 최소 수량으로 강제 실행
            if max_quantity <= 0:
                min_qty = self.min_quantities.get(symbol, 0.001)
                logger.warning(f"🧪 소액 테스트 모드: 잔고 부족이지만 최소 수량 {min_qty}로 강제 실행 시도")
                max_quantity = min_qty
            
            if max_quantity <= 0:
                raise ValueError("주문 가능한 수량이 없습니다")
            
            logger.info(f"최대 잔고 시장가 주문: {symbol} {side} {max_quantity:.6f} (레버리지 {leverage}배)")
            
            # 현재 가격 조회 (알림용)
            current_price = None
            try:
                current_price = self.get_current_price(symbol)
            except:
                pass
            
            # 시장가 주문 실행 (기본 알림 비활성화)
            result = self.place_market_order(symbol, side, max_quantity, reduce_only, 
                                           send_notification=False)
            
            # 최대 잔고 주문 전용 알림 발송
            if send_notification:
                trade_type = 'EXIT' if reduce_only else 'ENTRY'
                reason = f"최대 잔고 투입 ({margin_ratio*100:.0f}% 마진 사용, 레버리지 {leverage}배)"
                
                self.send_trade_notification(
                    trade_type=trade_type,
                    symbol=symbol,
                    side=side.upper(),
                    quantity=max_quantity,
                    price=current_price,
                    leverage=leverage,
                    reason=reason,
                    order_result=result
                )
            
            return result
            
        except Exception as e:
            logger.error(f"최대 잔고 주문 실패: {e}")
            
            # 오류 알림 발송
            if send_notification:
                self.send_trade_notification(
                    trade_type='ERROR',
                    symbol=symbol,
                    side=side,
                    leverage=leverage,
                    reason=f"최대 잔고 주문 실패: {str(e)}"
                )
            
            raise
    
    def place_max_limit_order(self, symbol: str, side: str, price: float, leverage: int = 1,
                             margin_ratio: float = 0.95, time_in_force: str = 'GTC', 
                             reduce_only: bool = False, send_notification: bool = True) -> Dict:
        """
        최대 잔고로 지정가 주문 실행
        
        Args:
            symbol: 거래 심볼
            side: 'BUY' 또는 'SELL'
            price: 주문 가격
            leverage: 레버리지 배수
            margin_ratio: 마진 사용 비율 (0.95 = 95%)
            time_in_force: 'GTC', 'IOC', 'FOK'
            reduce_only: 포지션 감소 전용 주문 여부
            send_notification: 이메일 알림 발송 여부
        
        Returns:
            주문 결과 딕셔너리
        """
        try:
            # 레버리지 설정
            self.set_leverage(symbol, leverage)
            
            # 최대 포지션 크기 계산 (지정 가격 기준, 소액 테스트용)
            account = self.get_account_info()
            available_balance = float(account['availableBalance'])
            max_position_value = available_balance * leverage * margin_ratio
            max_quantity = max_position_value / price
            
            # 최소 주문 수량 확인 (소액 테스트용으로 매우 관대하게)
            min_qty = self.min_quantities.get(symbol, 0.0001)
            if max_quantity < min_qty:
                logger.warning(f"계산된 수량({max_quantity:.6f})이 최소 주문 수량({min_qty})보다 작습니다")
                # 소액 테스트를 위해 최소 수량 강제 사용
                if available_balance > 0:
                    logger.info(f"소액 테스트 모드: 강제로 최소 수량 {min_qty} 사용")
                    max_quantity = min_qty
                else:
                    raise ValueError(f"잔고 부족: 사용 가능한 잔고 {available_balance} USDT")
            
            logger.info(f"최대 잔고 지정가 주문: {symbol} {side} {max_quantity:.6f} @ {price} (레버리지 {leverage}배)")
            
            # 지정가 주문 실행 (기본 알림 비활성화)
            result = self.place_limit_order(symbol, side, max_quantity, price, time_in_force, 
                                          reduce_only, send_notification=False)
            
            # 최대 잔고 주문 전용 알림 발송
            if send_notification:
                trade_type = 'EXIT' if reduce_only else 'ENTRY'
                reason = f"최대 잔고 지정가 주문 ({margin_ratio*100:.0f}% 마진 사용, 레버리지 {leverage}배)"
                
                self.send_trade_notification(
                    trade_type=trade_type,
                    symbol=symbol,
                    side=side.upper(),
                    quantity=max_quantity,
                    price=price,
                    leverage=leverage,
                    reason=reason,
                    order_result=result
                )
            
            return result
            
        except Exception as e:
            logger.error(f"최대 잔고 지정가 주문 실패: {e}")
            
            # 오류 알림 발송
            if send_notification:
                self.send_trade_notification(
                    trade_type='ERROR',
                    symbol=symbol,
                    side=side,
                    price=price,
                    leverage=leverage,
                    reason=f"최대 잔고 지정가 주문 실패: {str(e)}"
                )
            
            raise
    
    def get_portfolio_stats(self) -> Dict:
        """포트폴리오 통계 정보"""
        try:
            account = self.get_account_info()
            positions = self.get_positions()
            
            total_wallet = float(account['totalWalletBalance'])
            total_unrealized = float(account['totalUnrealizedProfit'])
            available_balance = float(account['availableBalance'])
            
            # 사용 중인 마진 계산
            used_margin = total_wallet - available_balance
            margin_ratio = (used_margin / total_wallet * 100) if total_wallet > 0 else 0
            
            # 포지션별 통계
            position_stats = []
            total_position_value = 0
            
            for pos in positions:
                size = float(pos['positionAmt'])
                entry_price = float(pos['entryPrice'])
                mark_price = float(pos.get('markPrice', 0))
                if mark_price == 0:
                    mark_price = self.get_current_price(pos['symbol'])
                unrealized_pnl = float(pos.get('unRealizedProfit', 0))
                
                position_value = abs(size) * mark_price
                total_position_value += position_value
                
                position_stats.append({
                    'symbol': pos['symbol'],
                    'side': 'LONG' if size > 0 else 'SHORT',
                    'size': abs(size),
                    'entry_price': entry_price,
                    'current_price': mark_price,
                    'position_value': position_value,
                    'unrealized_pnl': unrealized_pnl,
                    'pnl_percentage': (unrealized_pnl / (abs(size) * entry_price) * 100) if size != 0 else 0
                })
            
            return {
                'total_wallet_balance': total_wallet,
                'available_balance': available_balance,
                'used_margin': used_margin,
                'margin_ratio_percent': margin_ratio,
                'total_unrealized_pnl': total_unrealized,
                'total_position_value': total_position_value,
                'position_count': len(positions),
                'positions': position_stats
            }
            
        except Exception as e:
            logger.error(f"포트폴리오 통계 조회 실패: {e}")
            return {}
    
    def check_symbol_availability(self, symbol: str) -> Dict:
        """
        심볼 거래 가능 여부 및 상세 정보 확인
        
        Args:
            symbol: 확인할 심볼 (예: 'SOLUSDT', 'SOLUSDT')
        
        Returns:
            심볼 정보 및 거래 가능 여부
        """
        try:
            # 거래소 정보 조회
            exchange_info = self._make_request('GET', '/fapi/v1/exchangeInfo')
            
            # 해당 심볼 찾기
            symbol_info = None
            for info in exchange_info['symbols']:
                if info['symbol'] == symbol:
                    symbol_info = info
                    break
            
            if not symbol_info:
                logger.warning(f"심볼 {symbol}을 찾을 수 없습니다")
                return {
                    'available': False,
                    'reason': f'심볼 {symbol}이 존재하지 않습니다',
                    'alternative': f"{symbol.replace('USDT', 'USDT')}" if 'USDT' in symbol else None
                }
            
            # 거래 상태 확인
            status = symbol_info.get('status', 'UNKNOWN')
            is_trading = status == 'TRADING'
            
            # 최소/최대 주문 수량 정보 추출
            lot_size_filter = None
            price_filter = None
            
            for filter_info in symbol_info.get('filters', []):
                if filter_info['filterType'] == 'LOT_SIZE':
                    lot_size_filter = filter_info
                elif filter_info['filterType'] == 'PRICE_FILTER':
                    price_filter = filter_info
            
            result = {
                'available': is_trading,
                'symbol': symbol,
                'status': status,
                'base_asset': symbol_info.get('baseAsset', ''),
                'quote_asset': symbol_info.get('quoteAsset', ''),
                'contract_type': symbol_info.get('contractType', ''),
                'delivery_date': symbol_info.get('deliveryDate', 0),
                'filters': {
                    'min_qty': float(lot_size_filter['minQty']) if lot_size_filter else None,
                    'max_qty': float(lot_size_filter['maxQty']) if lot_size_filter else None,
                    'step_size': float(lot_size_filter['stepSize']) if lot_size_filter else None,
                    'min_price': float(price_filter['minPrice']) if price_filter else None,
                    'max_price': float(price_filter['maxPrice']) if price_filter else None,
                    'tick_size': float(price_filter['tickSize']) if price_filter else None,
                }
            }
            
            if not is_trading:
                result['reason'] = f'심볼 {symbol}이 현재 거래 중단 상태입니다 (상태: {status})'
                # USDT -> USDT 대안 제안
                if 'USDT' in symbol:
                    result['alternative'] = symbol.replace('USDT', 'USDT')
                    logger.info(f"대안 심볼 제안: {result['alternative']}")
            
            return result
            
        except Exception as e:
            logger.error(f"심볼 정보 조회 실패: {e}")
            return {
                'available': False,
                'reason': f'심볼 정보 조회 실패: {str(e)}',
                'alternative': symbol.replace('USDT', 'USDT') if 'USDT' in symbol else None
            }


def main():
    """테스트 및 예제 실행"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    try:
        # 거래 시스템 초기화
        trader = BinanceFuturesTrader()
        
        # USDT 기반 심볼 사용 가능 여부 확인
        usdt_symbol = 'SOLUSDT'
        
        print(f"\n=== 심볼 사용 가능 여부 확인 ===")
        
        # SOLUSDT 확인
        usdt_info = trader.check_symbol_availability(usdt_symbol)
        print(f"\n{usdt_symbol} 정보:")
        print(f"  거래 가능: {'✓' if usdt_info['available'] else '✗'}")
        if usdt_info['available']:
            print(f"  기초자산: {usdt_info.get('base_asset', 'N/A')}")
            print(f"  기준통화: {usdt_info.get('quote_asset', 'N/A')}")
            print(f"  최소 수량: {usdt_info['filters'].get('min_qty', 'N/A')}")
            print(f"  계약 타입: {usdt_info.get('contract_type', 'N/A')}")
        else:
            print(f"  사유: {usdt_info.get('reason', 'N/A')}")
            if usdt_info.get('alternative'):
                print(f"  대안: {usdt_info['alternative']}")
        
        # 계좌 요약 출력 (선택된 심볼 사용)
        trader.print_account_summary(symbol=usdt_symbol)
        
        # 현재 가격 조회
        try:
            current_price = trader.get_current_price(usdt_symbol)
            print(f"\n{usdt_symbol} 현재 가격: {current_price}")
        except Exception as e:
            print(f"\n가격 조회 실패: {e}")
        
        # 예제: 0.1개 매수 (실제 실행하려면 주석 해제)
        # result = trader.place_market_order(usdt_symbol, 'BUY', 0.1)
        # print(f"주문 결과: {result}")
        
    except Exception as e:
        logger.error(f"실행 중 오류 발생: {e}")


if __name__ == "__main__":
    main() 