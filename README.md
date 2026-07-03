# AI Trading Bot — USD/JPY Signal Alert System 🤖📊

ระบบ AI สำหรับวิเคราะห์คู่เงิน USD/JPY แล้วส่งสัญญาณเทรดผ่าน **Telegram** พร้อม Entry, TP, SL ให้ไปเทรดเอง

## Features

- 📈 **LSTM Deep Learning** — เรียนรู้รูปแบบราคาจากข้อมูลย้อนหลัง
- 📊 **30+ Technical Indicators** — RSI, MACD, Bollinger Bands, ATR, EMA, etc.
- 🕯️ **Candlestick Pattern Detection** — Doji, Hammer, Engulfing, Morning/Evening Star
- 🏗️ **Market Structure** — Support/Resistance, Trend Detection
- 📱 **Telegram Alerts** — ส่งสัญญาณสวยๆ เข้า Telegram ทันที
- 🧪 **Backtesting** — ทดสอบ strategy กับข้อมูลย้อนหลัง
- ⚡ **Runs on Linux** — ไม่ต้องพึ่ง MetaTrader5, ใช้ yfinance ฟรี

## Quick Start

### 1. Install
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure
```bash
cp config/.env.example config/.env
# แก้ไข config/.env — ใส่ Telegram Bot Token + Chat ID
```

### 3. Train Model
```bash
python main.py train
```

### 4. Run Live Monitoring
```bash
python main.py run
```

### 5. Backtest
```bash
python main.py backtest
```

### 6. One-shot Signal Check
```bash
python main.py signal
```

## Setup Telegram Bot

1. พูดคุยกับ [@BotFather](https://t.me/BotFather) บน Telegram
2. สร้าง Bot ใหม่: `/newbot`
3. คัดลอก **Bot Token** ไปใส่ใน `config/.env`
4. ส่งข้อความอะไรก็ได้ให้ Bot
5. เปิด `https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates` เพื่อหา **Chat ID**
6. ใส่ Chat ID ใน `config/.env`

## Project Structure

```
bot-tradeusdjpy/
├── config/          # Settings & credentials
├── data/            # Data collection & storage
├── features/        # Technical indicators & patterns
├── models/          # LSTM model & signal generation
├── trading/         # Risk management
├── alerts/          # Telegram bot
├── monitoring/      # Logging
├── backtesting/     # Strategy backtesting
└── main.py          # Entry point
```

## ⚠️ Disclaimer

การเทรด Forex มีความเสี่ยงสูง ระบบ AI เป็นเพียงเครื่องมือช่วยวิเคราะห์ ไม่ใช่การรับประกันกำไร ควรศึกษาและตัดสินใจด้วยตัวเองเสมอ
