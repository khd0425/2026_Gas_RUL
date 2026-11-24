import pandas as pd
import matplotlib.pyplot as plt

csv_path = '/home/shtech/Projects/2026_GasDetection_Project/training_log_seq_mse.csv'
output_path = '/home/shtech/Projects/2026_GasDetection_Project/training_log_seq_mse_plot_improved.png'

df = pd.read_csv(csv_path)

fig, ax1 = plt.subplots(figsize=(12, 7))

color = 'tab:blue'
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss / MAE', color=color)
ax1.plot(df['epoch'], df['train_loss'], marker='o', color=color, label='train_loss')
ax1.plot(df['epoch'], df['val_mae'], marker='s', color=color, linestyle='--', label='val_mae')
ax1.tick_params(axis='y', labelcolor=color)
ax1.grid(True, alpha=0.3)

ax2 = ax1.twinx()
color = 'tab:red'
ax2.set_ylabel('val_mape_nonzero', color=color)
ax2.plot(df['epoch'], df['val_mape_nonzero'], marker='^', color=color, linestyle=':', label='val_mape_nonzero')
ax2.tick_params(axis='y', labelcolor=color)

# Combine legends
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

plt.title('training_log_seq_mse.csv - Epoch-wise Metrics')
fig.tight_layout()
plt.savefig(output_path, dpi=200)
print(f'Improved plot saved to {output_path}')
