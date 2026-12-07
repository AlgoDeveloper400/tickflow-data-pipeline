from core.reporting import mpl_setup  # noqa: F401  (sets Agg + fast PNG before pyplot)
import matplotlib.pyplot as plt
from pathlib import Path

def plot_equity_curve(trades_df, symbol, out_dir, title_suffix=""):
    if trades_df.empty:
        return
    trades_df = trades_df.sort_values('date')
    plt.figure(figsize=(12, 6))
    plt.plot(trades_df['date'], trades_df['capital_after'], linewidth=2, label='Equity')
    wins   = trades_df[trades_df['pnl'] > 0]
    losses = trades_df[trades_df['pnl'] < 0]
    if not wins.empty:
        plt.scatter(wins['date'],   wins['capital_after'],   color='green', s=50, label='Win')
    if not losses.empty:
        plt.scatter(losses['date'], losses['capital_after'], color='red',   s=50, label='Loss')
    title = f'{symbol} Equity Curve'
    if title_suffix:
        title += f" ({title_suffix})"
    plt.title(title)
    plt.xlabel('Date')
    plt.ylabel('Capital ($)')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fname = f"{symbol}_equity_curve.png" if not title_suffix else f"{symbol}_{title_suffix.replace(' ', '_')}.png"
    plot_file = out_dir / fname
    plt.savefig(plot_file, dpi=150)
    plt.close()
    print(f"Equity curve saved to {plot_file}")