# Scores moving-average, RSI, MACD and volume rules to produce a BUY, SELL or HOLD decision.
class RuleEngine:

    def __init__(self):
        self.signals = []
        self.decision = "HOLD"
        self.confidence = 0

    # Tallies buy and sell scores from the latest indicators and records a message for each rule that fires.
    def analyze(self, data):
        self.signals = []
        buy_score = 0
        sell_score = 0

        # Reads the latest and previous rows and the indicator values used by the rules.
        latest = data.iloc[-1]
        prev = data.iloc[-2]

        sma_5 = latest['SMA_5']
        sma_20 = latest['SMA_20']
        prev_sma_5 = prev['SMA_5']
        prev_sma_20 = prev['SMA_20']
        rsi = latest['RSI']
        macd = latest['MACD']
        macd_signal = latest['MACD_Signal']
        volume = latest['Volume']
        avg_volume = data['Volume'].tail(20).mean()
        price = latest['Close']

        # Scores SMA crossovers and weights them more when volume is high.
        if prev_sma_5 <= prev_sma_20 and sma_5 > sma_20:
            if volume > avg_volume * 1.2:
                buy_score += 4
                self.signals.append("✅ BULLISH: SMA(5) crossed above SMA(20) with high volume")
            else:
                buy_score += 2
                self.signals.append("⚠️ SMA(5) crossed above SMA(20) but volume is low")

        elif prev_sma_5 >= prev_sma_20 and sma_5 < sma_20:
            sell_score += 4
            self.signals.append("❌ BEARISH: SMA(5) crossed below SMA(20)")

        # Scores the price position relative to the moving averages.
        if price > sma_5 and sma_5 > sma_20:
            buy_score += 2
            self.signals.append("✅ BULLISH: Price > SMA(5) > SMA(20) - Strong uptrend")
        elif price < sma_5 and sma_5 < sma_20:
            sell_score += 2
            self.signals.append("❌ BEARISH: Price < SMA(5) < SMA(20) - Strong downtrend")

        # Scores oversold, overbought and drifting RSI levels.
        if rsi < 35:
            buy_score += 3
            self.signals.append(f"✅ BULLISH: RSI is oversold ({rsi:.2f})")
        elif rsi > 65:
            sell_score += 3
            self.signals.append(f"❌ BEARISH: RSI is overbought ({rsi:.2f})")
        elif 45 <= rsi <= 55:
            self.signals.append(f"➖ NEUTRAL: RSI is neutral ({rsi:.2f})")
        elif rsi < 45:
            buy_score += 1
            self.signals.append(f"⚠️ RSI trending lower ({rsi:.2f})")
        else:
            sell_score += 1
            self.signals.append(f"⚠️ RSI trending higher ({rsi:.2f})")

        # Scores MACD crossovers and the MACD position against its signal line.
        if macd > macd_signal and prev['MACD'] <= prev['MACD_Signal']:
            buy_score += 3
            self.signals.append("✅ BULLISH: MACD crossed above signal line")
        elif macd < macd_signal and prev['MACD'] >= prev['MACD_Signal']:
            sell_score += 3
            self.signals.append("❌ BEARISH: MACD crossed below signal line")
        elif macd > macd_signal:
            buy_score += 1
            self.signals.append("✅ MACD above signal line")
        else:
            sell_score += 1
            self.signals.append("❌ MACD below signal line")

        # Scores unusually high volume in the direction of the day's price move.
        if volume > avg_volume * 1.5:
            self.signals.append("📊 High volume detected - Strong momentum")
            if price > prev['Close']:
                buy_score += 1
            else:
                sell_score += 1

        # Chooses BUY, SELL or HOLD from the scores and derives a confidence percentage.
        if buy_score > sell_score and buy_score >= 2:
            self.decision = "BUY"
            self.confidence = min(60 + (buy_score * 5), 95)

        elif sell_score > buy_score and sell_score >= 2:
            self.decision = "SELL"
            self.confidence = min(60 + (sell_score * 5), 95)

        else:
            self.decision = "HOLD"
            self.confidence = 50

        return self.decision, self.confidence, self.signals