import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================
# 設定
# ==========================

CSV_FILE = "stock.csv"

MIN_CYCLE = 10
MAX_CYCLE = 120

HOLD_DAYS = 20

TOP_CYCLE_COUNT = 5

# ==========================
# データ読込
# ==========================

df = pd.read_csv(CSV_FILE)

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date")

close = df["Close"]

# ==========================
# 周期検出
# ==========================

results = []

for lag in range(MIN_CYCLE, MAX_CYCLE + 1):

    corr = close.autocorr(lag=lag)

    if np.isnan(corr):
        continue

    results.append((lag, corr))

cycle_df = pd.DataFrame(
    results,
    columns=["cycle", "corr"]
)

cycle_df = cycle_df.sort_values(
    "corr",
    ascending=False
)

print("\n=== 周期候補 TOP10 ===")
print(cycle_df.head(10))

best_cycle = int(cycle_df.iloc[0]["cycle"])

print(f"\n採用周期: {best_cycle}日")

# ==========================
# 谷検出
# ==========================

df["cycle_ma"] = (
    close.rolling(best_cycle).mean()
)

df["deviation"] = (
    close - df["cycle_ma"]
)

buy_threshold = (
    df["deviation"].quantile(0.05)
)

df["buy_signal"] = (
    df["deviation"] <= buy_threshold
)

# ==========================
# バックテスト
# ==========================

trades = []

equity = 1.0
equity_curve = [equity]

last_exit = -1

for i in range(len(df)):

    if i <= last_exit:
        continue

    if not df.iloc[i]["buy_signal"]:
        continue

    exit_idx = i + HOLD_DAYS

    if exit_idx >= len(df):
        break

    buy_price = df.iloc[i]["Close"]
    sell_price = df.iloc[exit_idx]["Close"]

    ret = (
        sell_price - buy_price
    ) / buy_price

    trades.append(ret)

    equity *= (1 + ret)

    equity_curve.append(equity)

    last_exit = exit_idx

# ==========================
# 統計
# ==========================

returns = np.array(trades)

if len(returns) == 0:

    print("取引なし")
    exit()

win_rate = (returns > 0).mean()

avg_return = returns.mean()

total_return = equity - 1

# 最大ドローダウン

eq = np.array(equity_curve)

peak = np.maximum.accumulate(eq)

drawdown = (eq - peak) / peak

max_dd = drawdown.min()

# ==========================
# 結果表示
# ==========================

print("\n====================")
print("バックテスト結果")
print("====================")

print(f"周期                : {best_cycle}日")
print(f"取引回数            : {len(returns)}")
print(f"勝率                : {win_rate:.2%}")
print(f"平均利益率          : {avg_return:.2%}")
print(f"総利益率            : {total_return:.2%}")
print(f"最大ドローダウン    : {max_dd:.2%}")

# ==========================
# グラフ
# ==========================

plt.figure(figsize=(12, 6))

plt.plot(
    cycle_df["cycle"],
    cycle_df["corr"]
)

plt.title("Cycle Detection")
plt.xlabel("Cycle Length")
plt.ylabel("Autocorrelation")

plt.grid()

plt.show()

plt.figure(figsize=(12, 6))

plt.plot(eq)

plt.title("Equity Curve")

plt.grid()

plt.show()
