"""BTC 자동매매 전략 - 최적화된 Switch 전략"""
import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import time
from pathlib import Path
import sys
import json
import schedule
import os
from dotenv import load_dotenv
import subprocess

# 프로젝트 루트 디렉토리를 Python path에 추가
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.append(project_root)

from utils.email_notifier import EmailSender
from trading.binance_futures import BinanceFuturesTrader
from data.data_loader import FuturesDataLoader

logger = logging.getLogger(__name__)

# .env 파일 로드
load_dotenv()

class BTCTradingStrategy:
    """BTC 자동매매 전략 클래스 - 최적화된 Switch 전략"""
    
    def __init__(self, config: Dict = None):
        """
        전략 초기화
        
        Args:
            config: 전략 설정 딕셔너리
        """
        # 최적화된 파라미터 기본값
        self.default_config = {
            'symbol': 'BTCUSDT',
            'BTC_ma_window': 33,  # 최적화된 BTC_ma_window
            'corr_window': 52,    # 최적화된 corr_window
            'stop_pct': 4.243494848199831,  # 최적화된 stop_pct
            'slope_thresh': 18.308092146232248,  # 최적화된 slope_thresh
            'leverage': 5,        # 기본 레버리지
            'position_size_pct': 0.1,
            'max_positions': 1,
            'min_interval': 180,
            'warmup_periods': 300
        }
        
        # 설정 병합
        self.config = self.default_config.copy()
        if config:
            self.config.update(config)
        
        # 거래 시스템 초기화
        self.trader = BinanceFuturesTrader()
        self.data_loader = FuturesDataLoader('data')
        
        # 이메일 발신자 초기화
        self.email_sender = self._init_email_sender()
        
        # 상태 변수
        self.last_trade_time = 0
        self.current_position = None
        self.entry_price = None
        self.in_stop = False
        self.stop_last_signal = None
        
        logger.info(f"BTC Switch 자동매매 전략 초기화 완료: {self.config}")
        logger.info(f"최적화된 파라미터 적용: MA({self.config['BTC_ma_window']}), "
                   f"상관계수({self.config['corr_window']}), 손절{self.config['stop_pct']}%, "
                   f"레버리지{self.config['leverage']}배")
    
    def _init_email_sender(self) -> Optional[EmailSender]:
        """이메일 발신자 초기화"""
        try:
            smtp_server = os.getenv('SMTP_SERVER')
            smtp_port = int(os.getenv('SMTP_PORT', 587))
            smtp_username = os.getenv('SMTP_USERNAME')
            smtp_password = os.getenv('SMTP_PASSWORD')
            recipient = os.getenv('SMTP_RECIPIENT')
            
            if not all([smtp_server, smtp_port, smtp_username, smtp_password, recipient]):
                logger.warning("SMTP 설정이 불완전합니다. 이메일 알림이 비활성화됩니다.")
                return None
                
            recipients = [email.strip() for email in recipient.split(',')]
            return EmailSender(
                smtp_host=smtp_server,
                smtp_port=smtp_port,
                smtp_user=smtp_username,
                smtp_pass=smtp_password,
                default_recipients=recipients
            )
        except Exception as e:
            logger.error(f"이메일 발신자 초기화 실패: {e}")
            return None

    def send_trade_notification(self, signal: Dict, trade_result: bool):
        """매매 실행 결과 이메일 전송"""
        if not self.email_sender:
            return
            
        try:
            # 현재 시간 (KST)
            now = datetime.now()
            today = now.strftime('%Y-%m-%d')
            time_str = now.strftime('%H:%M:%S')
            
            # 신호 텍스트 매핑
            signal_text_map = {
                5: "5배 레버리지 BTC 매수/유지",
                3: "3배 레버리지 BTC 매수/유지",
                -3: "3배 레버리지 BTC 매도/유지",
                0: "현금"
            }
            
            signal_text = signal_text_map.get(signal['signal'], str(signal['signal']))
            signal_color = {
                5: "#1976D2",  # 파랑
                3: "#388E3C",  # 녹색
                -3: "#D32F2F", # 빨강
                0: "#757575"   # 회색
            }.get(signal['signal'], "#757575")
            
            # 신호 아이콘 설정
            signal_icon = {
                5: "⬆️⬆️⬆️", # 5배 매수는 화살표 3개
                3: "⬆️",     # 3배 매수는 화살표 1개
                -3: "⬇️",    # 3배 매도는 아래 화살표
                0: "⏹️"      # 현금은 정지 아이콘
            }.get(signal['signal'], "❓")
            
            subject = f"BTC 매매 실행: {signal_text} {signal_icon} - {today}"
            
            # HTML 본문 생성
            body = f"""
            <html>
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
            </head>
            <body style="font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; color: #333; line-height: 1.6;">
                <div style="background-color: #f8f9fa; padding: 20px; border-radius: 10px; margin-bottom: 25px; box-shadow: 0 2px 5px rgba(0,0,0,0.1);">
                    <div style="display: flex; align-items: center; margin: 15px 0;">
                        <div style="width: 60px; height: 60px; border-radius: 50%; background-color: {signal_color}; color: white; display: flex; align-items: center; justify-content: center; font-size: 24px; font-weight: bold; margin-right: 15px; box-shadow: 0 2px 5px rgba(0,0,0,0.2);">{signal['signal']}</div>
                        <div style="flex-grow: 1;">
                            <h2 style="font-size: 20px; font-weight: bold; color: {signal_color}; margin: 0;">
                                <span style="font-size: 24px; margin-right: 10px;">{signal_icon}</span>
                                {signal_text}
                            </h2>
                            <p style="font-size: 14px; color: #666; margin: 5px 0 0 0;">실행 시간: {today} {time_str}</p>
                            <p style="font-size: 14px; color: #666; margin: 5px 0 0 0;">실행 결과: {'성공' if trade_result else '실패'}</p>
                        </div>
                    </div>
                </div>
                
                <div style="background-color: #e3f2fd; padding: 20px; border-radius: 10px; margin-bottom: 25px; box-shadow: 0 2px 5px rgba(0,0,0,0.1);">
                    <h3 style="margin-top: 0;">매매 상세 정보</h3>
                    <div style="display: flex; margin: 10px 0;"><div style="width: 180px; font-weight: bold; color: #555;">현재 가격:</div><div style="flex-grow: 1;">{signal['price']:.2f} USDT</div></div>
                    <div style="display: flex; margin: 10px 0;"><div style="width: 180px; font-weight: bold; color: #555;">BTC 이동평균 기울기:</div><div style="flex-grow: 1;">{signal['BTC_ma_slope']:.4f}</div></div>
                    <div style="display: flex; margin: 10px 0;"><div style="width: 180px; font-weight: bold; color: #555;">상관계수 기울기:</div><div style="flex-grow: 1;">{signal['corr_ma_slope']:.4f}</div></div>
                    <div style="display: flex; margin: 10px 0;"><div style="width: 180px; font-weight: bold; color: #555;">현재 포지션:</div><div style="flex-grow: 1;">{signal['current_position']}</div></div>
                </div>
                
                <div style="background-color: #f5f5f5; padding: 20px; border-radius: 10px; margin-bottom: 25px; box-shadow: 0 2px 5px rgba(0,0,0,0.1);">
                    <h3 style="margin-top: 0;">전략 파라미터</h3>
                    <div style="display: flex; margin: 10px 0;"><div style="width: 180px; font-weight: bold; color: #555;">이동평균 윈도우:</div><div style="flex-grow: 1;">{self.config['BTC_ma_window']}일</div></div>
                    <div style="display: flex; margin: 10px 0;"><div style="width: 180px; font-weight: bold; color: #555;">상관계수 윈도우:</div><div style="flex-grow: 1;">{self.config['corr_window']}일</div></div>
                    <div style="display: flex; margin: 10px 0;"><div style="width: 180px; font-weight: bold; color: #555;">손절 비율:</div><div style="flex-grow: 1;">{self.config['stop_pct']}%</div></div>
                    <div style="display: flex; margin: 10px 0;"><div style="width: 180px; font-weight: bold; color: #555;">기울기 임계값:</div><div style="flex-grow: 1;">{self.config['slope_thresh']}</div></div>
                </div>
                
                <div style="font-size: 12px; color: #888; margin-top: 30px; text-align: center;">
                    <p>이 메일은 자동으로 생성되었습니다. 이 신호는 투자 조언이 아니며, 투자 결정 전에 항상 자체 분석을 수행하십시오.</p>
                </div>
            </body>
            </html>
            """
            
            self.email_sender.send_email(subject, body, html=True)
            logger.info("매매 실행 결과 이메일 전송 완료")
            
        except Exception as e:
            logger.error(f"이메일 전송 중 오류: {e}")

    def get_market_data(self) -> pd.DataFrame:
        """최신 시장 데이터 조회"""
        try:
            # 데이터 업데이트
            logger.info("데이터 업데이트 시작...")
            try:
                subprocess.run(['python', 'data/data_loader.py', '--all'], check=True)
                logger.info("데이터 업데이트 완료")
            except subprocess.CalledProcessError as e:
                logger.error(f"데이터 업데이트 실패: {e}")
                logger.info("기존 데이터로 진행합니다.")
            except Exception as e:
                logger.error(f"데이터 업데이트 중 오류 발생: {e}")
                logger.info("기존 데이터로 진행합니다.")
            
            # 데이터 로드
            vix_df = self.data_loader.load_data('VIX_future')
            BTC_df = self.data_loader.load_data('BTC')
            tr_df = self.data_loader.load_data('3MO_future')
            
            if vix_df is None or vix_df.empty:
                raise ValueError("VIX 데이터를 로드할 수 없거나 데이터가 비어있습니다.")
            if BTC_df is None or BTC_df.empty:
                raise ValueError("BTC 데이터를 로드할 수 없거나 데이터가 비어있습니다.")
            if tr_df is None or tr_df.empty:
                raise ValueError("3개월물 금리(3MO_future) 데이터를 로드할 수 없거나 데이터가 비어있습니다.")
            
            # 날짜 형식 변환 및 인덱스 설정
            vix_df['Date'] = pd.to_datetime(vix_df['Date'])
            vix_df.set_index('Date', inplace=True)
            
            BTC_df['Date'] = pd.to_datetime(BTC_df['Date'])
            BTC_df.set_index('Date', inplace=True)
            
            tr_df['Date'] = pd.to_datetime(tr_df['Date'])
            tr_df.set_index('Date', inplace=True)
            
            # 컬럼명 변경 - 이제 모든 파일에서 'Price' 컬럼 사용
            vix = vix_df['Price']
            BTC = BTC_df['Price']
            tr = tr_df['Price']
            
            vix.name = 'VIX'
            BTC.name = 'BTC'
            tr.name = 'TR'
            
            logger.info(f"VIX 데이터: {len(vix)} 행, 날짜 범위: {vix.index[0]} ~ {vix.index[-1]}")
            logger.info(f"BTC 데이터: {len(BTC)} 행, 날짜 범위: {BTC.index[0]} ~ {BTC.index[-1]}")
            logger.info(f"TR 데이터: {len(tr)} 행, 날짜 범위: {tr.index[0]} ~ {tr.index[-1]}")
            
            # 데이터 병합
            df = pd.concat([vix, BTC, tr], axis=1, join='outer')
            df.columns = ['VIX', 'BTC', 'TR']
            df = df.sort_index()  # 과거->최신 순으로 정렬
            df = df.interpolate(method='linear')  # 결측치 처리
            
            logger.info(f"결합 후 데이터: {df.shape}")
            logger.info(f"NaN values in data:\n{df.isna().sum()}")
            
            return df
            
        except Exception as e:
            logger.error(f"시장 데이터 조회 실패: {e}")
            raise
    
    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Switch 전략 지표 계산"""
        try:
            # BTC 이동평균 및 기울기 계산
            df['BTC_ma'] = df['BTC'].rolling(window=self.config['BTC_ma_window'], min_periods=self.config['BTC_ma_window']).mean()
            df['BTC_ma_slope'] = df['BTC_ma'] - df['BTC_ma'].shift(1)
            
            # VIX와 TR의 상관계수 계산
            df['corr'] = df['VIX'].rolling(window=self.config['corr_window'], min_periods=self.config['corr_window']).corr(df['TR'])
            df['corr_ma'] = df['corr'].rolling(window=5, min_periods=1).mean()  # smoothing (5일 고정)
            df['corr_ma_slope'] = df['corr_ma'] - df['corr_ma'].shift(1)
            
            return df
            
        except Exception as e:
            logger.error(f"지표 계산 실패: {e}")
            raise
    
    def generate_signals(self, df: pd.DataFrame) -> Dict:
        """Switch 전략 매매 신호 생성"""
        try:
            if len(df) < max(self.config['BTC_ma_window'], self.config['corr_window'], self.config['warmup_periods']):
                return {'signal': 0, 'reason': '데이터 부족'}
            
            # 현재 포지션 확인
            positions = self.trader.get_positions()
            current_position_amt = 0
            
            for pos in positions:
                position_amt = float(pos.get('positionAmt', 0))
                if pos['symbol'] == self.config['symbol']:
                    current_position_amt = position_amt
                    break
            
            latest = df.iloc[-1]
            current_price = latest['BTC']
            BTC_ma_slope = latest['BTC_ma_slope']
            corr_ma_slope = latest['corr_ma_slope']
            
            logger.info(f"현재 지표값:")
            logger.info(f"- BTC 가격: {current_price:.2f}")
            logger.info(f"- BTC MA 기울기: {BTC_ma_slope:.4f}")
            logger.info(f"- 상관계수 기울기: {corr_ma_slope:.4f}")
            logger.info(f"- 기울기 임계값: {self.config['slope_thresh']}")
            
            # NaN 체크
            if pd.isna(BTC_ma_slope) or pd.isna(corr_ma_slope):
                logger.info("지표값이 NaN이어서 현금 신호 반환")
                return {'signal': 0, 'reason': '지표 계산 불가'}
            
            # 손절 체크
            if self.entry_price is not None and current_position_amt != 0:
                if current_position_amt > 0:  # 롱 포지션
                    cum_return = (current_price / self.entry_price - 1) * abs(current_position_amt)
                else:  # 숏 포지션
                    cum_return = (self.entry_price / current_price - 1) * abs(current_position_amt)
                
                logger.info(f"현재 수익률: {cum_return*100:.2f}%")
                
                if cum_return <= -self.config['stop_pct'] / 100:
                    logger.info(f"손절 조건 충족: {cum_return*100:.2f}% <= -{self.config['stop_pct']}%")
                    self.in_stop = True
                    self.stop_last_signal = current_position_amt
                    self.entry_price = None  # 손절 후 진입가격 초기화
                    cum_return = 0.0  # 손절 후 누적수익률 초기화
                    return {
                        'signal': 0,
                        'reason': f'손절 발동: {cum_return*100:.2f}%, 포지션={current_position_amt}',
                        'price': current_price,
                        'BTC_ma_slope': BTC_ma_slope,
                        'corr_ma_slope': corr_ma_slope,
                        'current_position': current_position_amt
                    }
            
            # 신호 생성
            if self.in_stop:
                logger.info("손절 후 대기 중...")
                # 손절 후 대기: 손절 당시 신호와 다른 신호가 나오면 진입, 아니면 현금(0)
                if abs(BTC_ma_slope) <= self.config['slope_thresh']:
                    candidate_pos = 0
                    logger.info(f"기울기가 임계값 이하여 현금 신호: {BTC_ma_slope:.4f} <= {self.config['slope_thresh']}")
                elif BTC_ma_slope > 0 and corr_ma_slope > 0:
                    candidate_pos = 5
                    logger.info("BTC와 상관계수 기울기가 모두 양수여서 5배 레버리지 매수 신호")
                elif BTC_ma_slope > 0:
                    candidate_pos = 3
                    logger.info("BTC 기울기만 양수여서 3배 레버리지 매수 신호")
                elif BTC_ma_slope < 0 and corr_ma_slope < 0:
                    candidate_pos = -3
                    logger.info("BTC와 상관계수 기울기가 모두 음수여서 3배 레버리지 매도 신호")
                else:
                    candidate_pos = 0
                    logger.info("기타 조건에 해당하지 않아 현금 신호")
            else:
                if abs(BTC_ma_slope) <= self.config['slope_thresh']:
                    signal = 0
                    logger.info(f"기울기가 임계값 이하여 현금 신호: {BTC_ma_slope:.4f} <= {self.config['slope_thresh']}")
                elif BTC_ma_slope > 0 and corr_ma_slope > 0:
                    signal = 5
                    logger.info("BTC와 상관계수 기울기가 모두 양수여서 5배 레버리지 매수 신호")
                elif BTC_ma_slope > 0:
                    signal = 3
                    logger.info("BTC 기울기만 양수여서 3배 레버리지 매수 신호")
                elif BTC_ma_slope < 0 and corr_ma_slope < 0:
                    signal = -3
                    logger.info("BTC와 상관계수 기울기가 모두 음수여서 3배 레버리지 매도 신호")
                else:
                    signal = 0
                    logger.info("기타 조건에 해당하지 않아 현금 신호")
            
            # 신호 텍스트 매핑
            signal_text_map = {
                5: "5배 레버리지 BTC 매수/유지",
                3: "3배 레버리지 BTC 매수/유지",
                -3: "3배 레버리지 BTC 매도/유지",
                0: "현금"
            }
            
            return {
                'signal': signal,
                'reason': signal_text_map.get(signal, str(signal)),
                'price': current_price,
                'BTC_ma_slope': BTC_ma_slope,
                'corr_ma_slope': corr_ma_slope,
                'current_position': current_position_amt
            }
            
        except Exception as e:
            logger.error(f"신호 생성 실패: {e}")
            return {'signal': 0, 'reason': f'오류: {e}'}
    
    def calculate_position_size(self, symbol, signal):
        """
        Calculate position size based on signal and current portfolio weight.
        Now uses target percentage as MARGIN investment (more aggressive approach)
        """
        try:
            # Get leverage from signal
            if signal == 5:
                leverage = 5
            elif signal == 3:
                leverage = 3
            elif signal == -3:
                leverage = 3  # Short with 3x leverage
            else:
                leverage = 1
                
            logger.info(f"=== Position Size Calculation ===")
            logger.info(f"Signal: {signal}, Leverage: {leverage}")
            
            # Get current BTC position and value
            current_btc_position = 0
            current_btc_value = 0
            try:
                positions = self.trader.get_positions()
                for pos in positions:
                    if pos['symbol'] == symbol and float(pos['positionAmt']) != 0:
                        current_btc_position = float(pos['positionAmt'])
                        current_btc_value = abs(float(pos['notional']))
                        break
                        
                logger.info(f"Current BTC Position: {current_btc_position}")
                logger.info(f"Current BTC Value: {current_btc_value:.2f} USDT")
            except Exception as e:
                logger.warning(f"Error getting current position: {e}")
            
            # Get portfolio info
            account_info = self.trader.get_account_info()
            total_balance = float(account_info['totalWalletBalance'])
            available_balance = float(account_info['availableBalance'])
            
            # Calculate other positions value
            other_positions_value = 0
            sol_buying_state = False
            sol_selling_state = False
            btc_position_exists = False
            btc_position_value = 0
            
            try:
                positions = self.trader.get_positions()
                for pos in positions:
                    if pos['symbol'] != symbol and float(pos['positionAmt']) != 0:
                        pos_value = abs(float(pos['notional']))
                        other_positions_value += pos_value
                        
                        # Check SOL position direction
                        if 'SOL' in pos['symbol']:
                            sol_position_amt = float(pos['positionAmt'])
                            if sol_position_amt > 0:
                                sol_buying_state = True
                                logger.info(f"SOL LONG 포지션 발견: {pos['symbol']} {sol_position_amt}")
                            elif sol_position_amt < 0:
                                sol_selling_state = True
                                logger.info(f"SOL SHORT 포지션 발견: {pos['symbol']} {sol_position_amt}")
                    elif pos['symbol'] == symbol and float(pos['positionAmt']) != 0:
                        btc_position_exists = True
                        btc_position_value = abs(float(pos['notional']))
                        logger.info(f"BTC 포지션 발견: {pos['positionAmt']} (가치: {btc_position_value:.2f} USDT)")
                            
                logger.info(f"Other Positions Value: {other_positions_value:.2f} USDT")
                logger.info(f"SOL Buying State: {sol_buying_state}, SOL Selling State: {sol_selling_state}")
                logger.info(f"BTC Position Exists: {btc_position_exists}, Value: {btc_position_value:.2f} USDT")
            except Exception as e:
                logger.warning(f"Error calculating positions: {e}")
            
            # Calculate total portfolio value (현금 + BTC 마진 + SOL 마진)
            total_portfolio_value = available_balance
            logger.info(f"=== 포트폴리오 가치 계산 ===")
            logger.info(f"사용 가능 현금: {available_balance:.2f} USDT")
            logger.info(f"전체 잔고: {total_balance:.2f} USDT")
            
            # Get current price
            current_price = self.trader.get_current_price(symbol)
            
            # 포지션 크기 계산 로직
            target_margin_amount = 0
            
            if not btc_position_exists:
                # BTC 포지션이 없는 경우
                if sol_buying_state or sol_selling_state:
                    # SOL 포지션이 있으면 사용 가능 현금의 99%를 마진으로 사용
                    if available_balance > 0:
                        target_margin_amount = available_balance * 0.99
                        logger.info(f"BTC 없음 + SOL 있음 → 사용 가능 현금의 99%를 마진으로 사용")
                        logger.info(f"사용 가능 현금: {available_balance:.2f} USDT")
                        logger.info(f"목표 마진: {target_margin_amount:.2f} USDT")
                    else:
                        # 사용 가능 현금이 0이면 포지션 유지
                        target_margin_amount = 0
                        logger.info(f"BTC 없음 + SOL 있음 → 사용 가능 현금이 0이므로 포지션 유지")
                        logger.info(f"사용 가능 현금: {available_balance:.2f} USDT")
                        return 0  # 포지션 유지를 위해 0 반환
                else:
                    # SOL 포지션도 없으면 전체 잔고의 50%가 BTC에 들어가도록 조정
                    target_btc_margin = total_balance * 0.50
                    current_btc_margin = abs(current_btc_position) * current_price / leverage
                    
                    if target_btc_margin > current_btc_margin:
                        # 추가 매수 필요
                        additional_margin = target_btc_margin - current_btc_margin
                        target_margin_amount = min(additional_margin, available_balance)
                        logger.info(f"BTC 있음 + SOL 없음 → 전체 잔고의 50%({target_btc_margin:.2f} USDT)로 조정")
                        logger.info(f"현재 BTC 마진: {current_btc_margin:.2f} USDT")
                        logger.info(f"추가 필요 마진: {target_margin_amount:.2f} USDT")
                    else:
                        # 포지션 감소 필요
                        reduction_margin = current_btc_margin - target_btc_margin
                        target_margin_amount = reduction_margin  # 감소할 마진 금액
                        logger.info(f"BTC 있음 + SOL 없음 → 포지션 감소 필요")
                        logger.info(f"현재 BTC 마진: {current_btc_margin:.2f} USDT")
                        logger.info(f"목표 BTC 마진: {target_btc_margin:.2f} USDT")
                        logger.info(f"감소할 마진: {reduction_margin:.2f} USDT")
            else:
                # BTC 포지션이 있는 경우
                if sol_buying_state or sol_selling_state:
                    # SOL 포지션도 있으면 사용 가능 현금의 99%를 마진으로 사용
                    if available_balance > 0:
                        target_margin_amount = available_balance * 0.99
                        logger.info(f"BTC 있음 + SOL 있음 → 사용 가능 현금의 99%를 마진으로 사용")
                        logger.info(f"사용 가능 현금: {available_balance:.2f} USDT")
                        logger.info(f"목표 마진: {target_margin_amount:.2f} USDT")
                    else:
                        # 사용 가능 현금이 0이면 포지션 유지
                        target_margin_amount = 0
                        logger.info(f"BTC 있음 + SOL 있음 → 사용 가능 현금이 0이므로 포지션 유지")
                        logger.info(f"사용 가능 현금: {available_balance:.2f} USDT")
                        return 0  # 포지션 유지를 위해 0 반환
                else:
                    # SOL 포지션이 없으면 전체 잔고의 50%가 BTC에 들어가도록 조정
                    target_btc_margin = total_balance * 0.50
                    current_btc_margin = abs(current_btc_position) * current_price / leverage
                    
                    if target_btc_margin > current_btc_margin:
                        # 추가 매수 필요
                        additional_margin = target_btc_margin - current_btc_margin
                        target_margin_amount = min(additional_margin, available_balance)
                        logger.info(f"BTC 있음 + SOL 없음 → 전체 잔고의 50%({target_btc_margin:.2f} USDT)로 조정")
                        logger.info(f"현재 BTC 마진: {current_btc_margin:.2f} USDT")
                        logger.info(f"추가 필요 마진: {target_margin_amount:.2f} USDT")
                    else:
                        # 포지션 감소 필요
                        reduction_margin = current_btc_margin - target_btc_margin
                        target_margin_amount = reduction_margin  # 감소할 마진 금액
                        logger.info(f"BTC 있음 + SOL 없음 → 포지션 감소 필요")
                        logger.info(f"현재 BTC 마진: {current_btc_margin:.2f} USDT")
                        logger.info(f"목표 BTC 마진: {target_btc_margin:.2f} USDT")
                        logger.info(f"감소할 마진: {reduction_margin:.2f} USDT")
            
            # Calculate target position value and quantity based on leverage
            if target_margin_amount > 0:
                target_position_value = target_margin_amount * leverage
                target_quantity = target_position_value / current_price
                
                # For short positions, make quantity negative
                if signal == -3:
                    target_quantity = -target_quantity
                    
                logger.info(f"Target Position Value: {target_position_value:.2f} USDT ({leverage}배 레버리지)")
                logger.info(f"Target Quantity: {target_quantity:.6f}")
                
                # Return absolute value for quantity calculation
                return abs(target_quantity)
            else:
                logger.info("Target margin amount is 0 or negative")
                return 0
            
        except Exception as e:
            logger.error(f"Error in calculate_position_size: {e}")
            return 0
    
    def execute_trade(self, signal: Dict) -> bool:
        """
        매매 신호 실행
        
        Args:
            signal: 매매 신호 딕셔너리
        
        Returns:
            bool: 거래 성공 여부
        """
        try:
            signal_value = signal['signal']
            current_position = signal['current_position']
            
            # 현재 레버리지 확인 (포지션이 있는 경우)
            current_leverage = None
            if current_position != 0:
                try:
                    positions = self.trader.get_positions()
                    for pos in positions:
                        if pos['symbol'] == self.config['symbol']:
                            current_leverage = float(pos.get('leverage', 1))
                            break
                except Exception as e:
                    logger.warning(f"현재 레버리지 확인 실패: {e}")
                    current_leverage = None
            
            # 포지션이 있고 레버리지가 다르면 먼저 청산
            if current_position != 0 and current_leverage != abs(signal_value):
                logger.info(f"레버리지 변경 필요: {current_leverage}배 → {abs(signal_value)}배")
                logger.info("기존 포지션 청산 후 재진입")
                close_result = self.trader.close_position(self.config['symbol'])
                if not close_result:
                    logger.error("기존 포지션 청산 실패")
                    return False
                time.sleep(2)  # 청산 완료 대기
            
            # 레버리지 설정: 신호가 0(현금)일 때는 레버리지 설정을 건너뜀
            if signal_value != 0:
                leverage = abs(signal_value)
                self.trader.set_leverage(self.config['symbol'], leverage)
            
            # 포지션 크기 계산
            quantity = self.calculate_position_size(self.config['symbol'], signal_value)
            
            # 거래 실행
            trade_result = False
            if signal_value == 0:  # 청산
                if current_position != 0:
                    trade_result = self.trader.close_position(self.config['symbol'])
                    if trade_result:
                        self.entry_price = None
                        logger.info(f"포지션 청산 완료: {current_position}")
                else:
                    logger.info("청산할 포지션이 없음")
                    trade_result = True
                
                # 신호가 0일 때도 이메일 전송
                self.send_trade_notification(signal, trade_result)
                return trade_result  # 청산 후 바로 리턴
                
            if quantity <= 0:
                logger.info("포지션 크기가 0이므로 현재 포지션 유지")
                trade_result = True
                # 포지션 유지 시에도 이메일 전송
                self.send_trade_notification(signal, trade_result)
                return trade_result
            
            # For short positions, we need to handle the quantity properly
            if signal_value < 0:
                quantity = abs(quantity)  # Use absolute value for order placement
            
            # 거래 실행
            trade_result = False
            if signal_value == 0:  # 청산
                if current_position != 0:
                    trade_result = self.trader.close_position(self.config['symbol'])
                    if trade_result:
                        self.entry_price = None
                        logger.info(f"포지션 청산 완료: {current_position}")
                else:
                    logger.info("청산할 포지션이 없음")
                    trade_result = True
                    
            else:  # 진입/조정
                side = 'BUY' if signal_value > 0 else 'SELL'
                target_leverage = abs(signal_value)
                
                if current_position == 0:  # 신규 진입
                    trade_result = self.trader.place_market_order(
                        symbol=self.config['symbol'],
                        side=side,
                        quantity=quantity
                    )
                    if trade_result:
                        self.entry_price = signal['price']
                        logger.info(f"신규 포지션 진입 완료: {side} {quantity} ({target_leverage}배)")
                        
                elif (signal_value > 0 and current_position < 0) or (signal_value < 0 and current_position > 0):  # 반대 포지션
                    # 기존 포지션 청산
                    close_result = self.trader.close_position(self.config['symbol'])
                    if not close_result:
                        logger.error("기존 포지션 청산 실패")
                        return False
                    
                    # 청산 완료 확인
                    time.sleep(2)
                    positions = self.trader.get_positions()
                    for pos in positions:
                        if pos['symbol'] == self.config['symbol'] and float(pos['positionAmt']) != 0:
                            logger.error("포지션 청산이 완료되지 않았습니다.")
                            return False
                    
                    logger.info("기존 포지션 청산 완료 확인")
                    
                    # 새 포지션 진입
                    trade_result = self.trader.place_market_order(
                        symbol=self.config['symbol'],
                        side=side,
                        quantity=quantity
                    )
                    if trade_result:
                        self.entry_price = signal['price']
                        logger.info(f"포지션 전환 완료: {side} {quantity} ({target_leverage}배)")
                    else:
                        logger.error("새 포지션 진입 실패")
                        return False
                else:
                    # 같은 방향 포지션 처리
                    # 현재 포지션 크기와 방향 확인
                    current_quantity = abs(current_position)
                    is_same_direction = (signal_value > 0 and current_position > 0) or (signal_value < 0 and current_position < 0)
                    
                    if is_same_direction:
                        # 레버리지가 다르면 B안: 전체 청산 후 재진입
                        if current_leverage and current_leverage != target_leverage:
                            logger.info(f"레버리지 변경 감지: {current_leverage}배 → {target_leverage}배")
                            logger.info("전체 포지션 청산 후 재진입 실행")
                            
                            # 기존 포지션 청산
                            self.trader.close_position(self.config['symbol'])
                            # 새 포지션 진입
                            trade_result = self.trader.place_market_order(
                                symbol=self.config['symbol'],
                                side=side,
                                quantity=quantity
                            )
                            if trade_result:
                                self.entry_price = signal['price']
                                logger.info(f"레버리지 변경으로 포지션 재진입 완료: {side} {quantity} ({target_leverage}배)")
                                
                        else:
                            # C안: 포지션 크기 조정
                            logger.info(f"같은 방향 포지션 크기 조정: 현재 {current_quantity} → 목표 {quantity}")
                            
                            if quantity > current_quantity:
                                # 추가 매수
                                add_quantity = quantity - current_quantity
                                
                                # 🚨 마진 부족 체크 - 간단하게 주문 안 함
                                try:
                                    account_info = self.trader.get_account_info()
                                    available_balance = float(account_info['availableBalance'])
                                    current_price = signal['price']
                                    required_margin = (current_price * add_quantity) / target_leverage
                                    
                                    logger.info(f"💡 추가 매수 마진 체크:")
                                    logger.info(f"   - 추가 수량: {add_quantity:.6f}")
                                    logger.info(f"   - 필요 마진: {required_margin:.2f} USDT")
                                    logger.info(f"   - 사용 가능 잔고: {available_balance:.2f} USDT")
                                    
                                    if available_balance >= required_margin:
                                        logger.info("✅ 마진 충분 → 추가 매수 실행")
                                        trade_result = self.trader.place_market_order(
                                            symbol=self.config['symbol'],
                                            side=side,
                                            quantity=add_quantity
                                        )
                                        if trade_result:
                                            logger.info(f"포지션 추가 완료: +{add_quantity} (총 {quantity})")
                                        else:
                                            logger.warning("❌ 추가 매수 주문 실패")
                                            trade_result = True  # 기존 포지션은 유지
                                    else:
                                        logger.warning(f"⚠️ 마진 부족으로 추가 매수 건너뜀")
                                        logger.info(f"💡 현재 포지션 유지: {current_quantity:.6f}")
                                        trade_result = True  # 포지션 유지 (성공으로 처리)
                                        
                                except Exception as e:
                                    logger.error(f"마진 체크 실패: {e}")
                                    logger.info("💡 안전을 위해 현재 포지션 유지")
                                    trade_result = True
                            elif quantity < current_quantity:
                                # 잔고 부족으로 인한 목표 수량 감소인지 확인
                                try:
                                    # 계좌 정보 조회로 실제 사용 가능 잔고 확인
                                    account_info = self.trader.get_account_info()
                                    available_balance = float(account_info['availableBalance'])
                                    
                                    # 포지션 확대에 필요한 최소 마진 계산
                                    current_price = signal['price']
                                    required_margin = (current_price * (quantity - current_quantity)) / target_leverage
                                    
                                    logger.info(f"잔고 확인: 사용가능={available_balance:.4f}, 필요마진={required_margin:.4f}")
                                    
                                    # 🚨 소액 테스트 모드 오작동 방지: 목표 포지션이 현재의 10% 미만이면 강제 유지
                                    position_ratio = quantity / current_quantity if current_quantity > 0 else 0
                                    if position_ratio < 0.1:  # 목표가 현재의 10% 미만
                                        logger.warning(f"🚨 소액 테스트 모드 오작동 감지!")
                                        logger.warning(f"   현재 포지션: {current_quantity:.6f}")
                                        logger.warning(f"   목표 포지션: {quantity:.6f}")
                                        logger.warning(f"   포지션 비율: {position_ratio:.1%} (10% 미만)")
                                        logger.warning(f"   사용 가능 잔고: {available_balance:.4f} USDT")
                                        logger.info("💡 안전을 위해 현재 포지션 유지 (강제 감소 방지)")
                                        trade_result = True  # 포지션 유지
                                    # 잔고가 부족해서 목표 수량이 줄어든 경우
                                    elif available_balance < required_margin * 0.1:  # 10% 버퍼
                                        logger.warning("⚠️  잔고 부족으로 인한 포지션 크기 감소 감지")
                                        logger.info("💡 현재 포지션 유지 (포지션 감소 안함)")
                                        trade_result = True  # 성공으로 처리 (거래 안함)
                                    else:
                                        # 실제 신호에 의한 포지션 감소
                                        reduce_quantity = current_quantity - quantity
                                        opposite_side = 'SELL' if side == 'BUY' else 'BUY'
                                        trade_result = self.trader.place_market_order(
                                            symbol=self.config['symbol'],
                                            side=opposite_side,
                                            quantity=reduce_quantity
                                        )
                                        if trade_result:
                                            logger.info(f"포지션 감소 완료: -{reduce_quantity} (총 {quantity})")
                                            
                                except Exception as e:
                                    logger.warning(f"잔고 확인 실패: {e}")
                                    logger.info("💡 안전을 위해 현재 포지션 유지")
                                    trade_result = True  # 안전하게 거래 안함
                                    
                            else:
                                # 포지션 크기가 동일함 - 이때만 수익 잔고 추가매수 체크
                                logger.info("목표 포지션 크기와 현재 크기가 동일함")
                                
                                # 🎯 SOL + BTC 포지션 둘 다 있을 때 수익 잔고 추가매수 체크
                                sol_position_exists = False
                                btc_position_exists = False
                                
                                # Get current positions
                                positions = self.trader.get_positions()
                                for pos in positions:
                                    position_amt = float(pos.get('positionAmt', 0))
                                    if 'SOL' in pos['symbol'] and position_amt != 0:
                                        sol_position_exists = True
                                        logger.info(f"SOL 포지션 발견: {pos['symbol']} {position_amt}")
                                    if 'BTC' in pos['symbol'] and position_amt != 0:
                                        btc_position_exists = True
                                        logger.info(f"BTC 포지션 발견: {pos['symbol']} {position_amt}")
                                
                                # SOL + BTC 둘 다 있으면 수익 잔고 추가매수 모드
                                if sol_position_exists and btc_position_exists:
                                    logger.info("🎯 SOL + BTC 포지션 모두 존재 → 수익 잔고 추가매수 모드 활성화")
                                    
                                    try:
                                        # 현재 사용 가능한 잔고 확인
                                        account_info = self.trader.get_account_info()
                                        available_balance = float(account_info['availableBalance'])
                                        current_price = signal['price']
                                        
                                        # 추가 매수 가능 수량 계산 (잔고의 95% 사용, 안전 마진 고려)
                                        additional_margin = available_balance * 0.95
                                        additional_quantity = (additional_margin * target_leverage) / current_price
                                        
                                        logger.info(f"💰 수익 잔고 추가매수 계산:")
                                        logger.info(f"   - 사용 가능 잔고: {available_balance:.4f} USDT")
                                        logger.info(f"   - 추가 매수 마진: {additional_margin:.4f} USDT (95%)")
                                        logger.info(f"   - 추가 매수 수량: {additional_quantity:.6f} BTC")
                                        logger.info(f"   - 예상 총 포지션: {current_quantity + additional_quantity:.6f} BTC")
                                        
                                        # 최소 주문 금액 체크 (5 USDT)
                                        if additional_quantity * current_price >= 5.0:
                                            logger.info("🚀 수익 잔고 추가매수 실행!")
                                            trade_result = self.trader.place_market_order(
                                                symbol=self.config['symbol'],
                                                side=side,
                                                quantity=additional_quantity
                                            )
                                            if trade_result:
                                                logger.info(f"✅ 수익 잔고 추가매수 완료: +{additional_quantity:.6f} (총 {current_quantity + additional_quantity:.6f})")
                                            else:
                                                logger.warning("❌ 수익 잔고 추가매수 실패")
                                                trade_result = True  # 기존 포지션은 유지
                                        else:
                                            logger.info(f"💡 추가매수 금액이 최소 주문 금액(5 USDT) 미만: {additional_quantity * current_price:.2f} USDT")
                                            logger.info("현재 포지션 유지")
                                            trade_result = True
                                            
                                    except Exception as e:
                                        logger.error(f"수익 잔고 추가매수 계산 실패: {e}")
                                        logger.info("현재 포지션 유지")
                                        trade_result = True
                                        
                                else:
                                    # SOL 또는 BTC 중 하나 없음 - 일반적인 포지션 유지
                                    logger.info("⚠️ SOL 또는 BTC 포지션 중 하나 없음 → 일반 포지션 유지")
                                    trade_result = True
                    else:
                        logger.warning(f"예상치 못한 포지션 상태: signal={signal_value}, current={current_position}")
                        trade_result = False
            
            # 매매 결과 이메일 전송 (모든 경우에 발송)
            self.send_trade_notification(signal, trade_result)
            
            return trade_result
            
        except Exception as e:
            logger.error(f"거래 실행 실패: {e}")
            return False
    
    def run_strategy(self, max_iterations: int = None):
        """
        전략 실행 (수동 실행용)
        
        Args:
            max_iterations: 사용하지 않음 (하위 호환성 유지용)
        """
        try:
            # 시장 데이터 조회
            df = self.get_market_data()
            
            # 지표 계산
            df = self.calculate_indicators(df)
            
            # 신호 생성
            signal = self.generate_signals(df)
            
            # 거래 실행 (모든 신호에 대해 실행)
            self.execute_trade(signal)
            
        except Exception as e:
            logger.error(f"전략 실행 실패: {e}")

def load_optimized_params(params_file: str = None) -> Dict:
    """
    최적화된 파라미터 로드
    
    Args:
        params_file: 파라미터 파일 경로 (None이면 기본값 사용)
    
    Returns:
        Dict: 최적화된 파라미터
    """
    try:
        if params_file is None:
            params_file = "/home/aaa/trade_trump/model/best_return_params_20250618_084431.json"
        
        with open(params_file, 'r') as f:
            params = json.load(f)
        
        logger.info(f"최적화된 파라미터 로드 완료: {params_file}")
        return params
        
    except Exception as e:
        logger.error(f"파라미터 로드 실패: {e}")
        return None

def main():
    """메인 실행 함수"""
    try:
        # 로깅 설정
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # 최적화된 파라미터 로드
        params = load_optimized_params()
        if params is None:
            logger.error("파라미터 로드 실패")
            return
        
        # 전략 인스턴스 생성
        strategy = BTCTradingStrategy(params)
        
        # 현재 시간이 UTC 00:05 이후인지 확인
        now = datetime.utcnow()
        scheduled_time = now.replace(hour=0, minute=5, second=0, microsecond=0)
        
        if now > scheduled_time:
            # 이미 예정된 시간이 지났다면 즉시 실행
            logger.info("예정된 시간이 지나서 즉시 전략을 실행합니다.")
            strategy.run_strategy()
        
        # 30분 간격으로 실행되도록 스케줄 설정
        schedule.every(30).minutes.at(":05").do(strategy.run_strategy)
        
        logger.info("전략이 30분 간격으로 실행되도록 스케줄링되었습니다.")
        
        # 스케줄러 실행
        while True:
            schedule.run_pending()
            time.sleep(30)  # 30초마다 스케줄 체크
        
    except Exception as e:
        logger.error(f"전략 실행 실패: {e}")

if __name__ == "__main__":
    main() 