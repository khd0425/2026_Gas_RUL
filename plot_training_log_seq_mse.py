import pandas as pd
import matplotlib.pyplot as plt

csv_path = '/home/shtech/Projects/2026_GasDetection_Project/training_log_seq_mse.csv'
output_path = '/home/shtech/Projects/2026_GasDetection_Project/training_log_seq_mse_plot.png'

df = pd.read_csv(csv_path)

plt.figure(figsize=(10, 6))

plt.plot(df['epoch'], df['train_loss'], marker='o', label='train_loss')
plt.plot(df['epoch'], df['val_mae'], marker='s', label='val_mae')
plt.plot(df['epoch'], df['val_mape_nonzero'], marker='^', label='val_mape_nonzero')

plt.xlabel('Epoch')
plt.ylabel('Metric Value')
plt.title('Training Log Seq MSE - Metrics per Epoch')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(output_path, dpi=150)
print(f'Plot saved to {output_path}')
