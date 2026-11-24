import os
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from PIL import Image

class CryogenicMultimodalSimulator:
    def __init__(self, output_dir="./synthetic_cryo_dataset", img_size=128, seed=42):
        self.output_dir = output_dir
        self.img_size = img_size
        self.rng = np.random.default_rng(seed)
        os.makedirs(output_dir, exist_ok=True)

    def generate_episode(self, episode_id=0, total_steps=100):
        ep_dir = os.path.join(self.output_dir, f"episode_{episode_id:03d}")
        paut_dir = os.path.join(ep_dir, "paut")
        ogi_dir = os.path.join(ep_dir, "ogi")
        os.makedirs(paut_dir, exist_ok=True)
        os.makedirs(ogi_dir, exist_ok=True)

        # 1. 온도 시계열 데이터 생성 (LN2 Thermal Cycle: 25°C <-> -196°C 반복 열충격 모사)
        t = np.arange(total_steps)
        cycle_period = self.rng.uniform(18, 25)
        # 냉각 및 승온 비대칭 열주기 파형
        base_temp = -85.5 + 110.5 * np.cos(2 * np.pi * t / cycle_period)
        thermal_shock = np.where((t % int(cycle_period)) < 3, -self.rng.uniform(15, 30), 0.0)
        sensor_drift = np.linspace(0, self.rng.uniform(-1.5, 1.5), total_steps)
        noise = self.rng.normal(0, 0.8, total_steps)

        temp_c = np.clip(base_temp + thermal_shock + sensor_drift + noise, -196.0, 25.0)
        delta_t = np.gradient(temp_c)  # 온도 변화율 (열충격 지표)

        # 2. 물리 기반 균열 성장 (Paris Law 근사: 열응력 구배가 클수록 균열 진전 가속)
        crack_length = np.zeros(total_steps)
        crack_length[0] = self.rng.uniform(0.5, 1.2)  # 초기 미세 결함 (mm)
        critical_crack = 10.0  # 위험 임계치 (Failure Threshold, mm)

        C_paris = self.rng.uniform(1.5e-4, 2.5e-4)
        m_paris = 3.0

        failure_step = total_steps - 1
        for i in range(1, total_steps):
            stress_factor = max(1.0, abs(delta_t[i]) * 0.35)
            # overflow 방지를 위해 계산 중 np.errstate 사용
            with np.errstate(over='ignore', invalid='ignore'):
                da = C_paris * (stress_factor * np.sqrt(np.pi * crack_length[i-1])) ** m_paris
                da = np.clip(da, 0, 1e3)  # 과도한 증가 방지
            crack_length[i] = crack_length[i-1] + da + self.rng.uniform(0.01, 0.04)
            # 임계치 이후 과도한 성장 방지
            crack_length[i] = min(crack_length[i], critical_crack * 2.0)
            if crack_length[i] >= critical_crack and failure_step == total_steps - 1:
                failure_step = i

        # 3. OGI 가스 누출률 (균열이 임계치의 55%를 넘으면 미세 누출 시작 -> 10~500 mL/min)
        leak_onset_crack = 5.5
        leak_rate_ml_min = np.zeros(total_steps)
        for i in range(total_steps):
            if crack_length[i] > leak_onset_crack:
                ratio = (crack_length[i] - leak_onset_crack) / (critical_crack - leak_onset_crack)
                ratio = np.clip(ratio, 0.0, 1.0)
                leak_rate_ml_min[i] = np.clip(10.0 + 490.0 * (ratio ** 1.6), 10.0, 500.0)

        # 고정 배경 (금속 탱크의 위치별 방사율 불균일성 모사)
        y_grid, x_grid = np.mgrid[0:self.img_size, 0:self.img_size]
        emissivity_bg = 0.35 + 0.15 * np.sin(x_grid / 18.0) * np.cos(y_grid / 22.0)
        emissivity_bg = gaussian_filter(emissivity_bg, sigma=3.0)

        # 누출 기점 (밸브 스템/용접부 좌표)
        src_x, src_y = self.img_size // 2, int(self.img_size * 0.72)
        wind_vx = self.rng.uniform(0.4, 1.2)  # 풍속 <= 5m/s 모사

        records = []
        for i in range(total_steps):
            rul = max(0, failure_step - i)

            # --- PAUT 영상 합성 (결정립 Grain Noise + 용접선 에코 + 성장하는 균열 신호) ---
            grain_noise = self.rng.normal(0.22, 0.08, (self.img_size, self.img_size))
            grain_noise = gaussian_filter(grain_noise, sigma=0.7)
            paut_img = np.clip(grain_noise, 0, 1)

            # 용접부 기준 반사 밴드
            paut_img[58:64, :] += 0.18
            # 균열 성장에 따른 고진폭 초음파 반사 신호 (길이 및 강도 비례)
            c_px = int(np.clip(crack_length[i] * 5.5, 3, 60))
            c_intensity = np.clip(0.35 + 0.06 * crack_length[i], 0.35, 0.98)
            cy, cx = 61, 35
            for k in range(c_px):
                yy = min(self.img_size - 2, cy + int(k * 0.4))
                xx = min(self.img_size - 2, cx + k)
                paut_img[yy-1:yy+2, xx-1:xx+2] = np.maximum(
                    paut_img[yy-1:yy+2, xx-1:xx+2], c_intensity
                )
            paut_img = gaussian_filter(paut_img, sigma=0.8)
            Image.fromarray((np.clip(paut_img, 0, 1) * 255).astype(np.uint8)).save(
                os.path.join(paut_dir, f"paut_{i:04d}.png")
            )

            # --- OGI 영상 합성 (배경 방사율 편차 + 저온 누출 냉각 + 가스 플룸 난류 확산) ---
            ogi_img = emissivity_bg + self.rng.normal(0, 0.025, (self.img_size, self.img_size))
            if leak_rate_ml_min[i] > 0:
                norm_leak = leak_rate_ml_min[i] / 500.0
                # 누출 기점 국부 표면 냉각 (Cold Spot)
                dist_src = np.sqrt((x_grid - src_x)**2 + (y_grid - src_y)**2)
                cold_spot = -0.25 * norm_leak * np.exp(-(dist_src**2) / (2 * 6.0**2))
                ogi_img += cold_spot

                # 이류-확산 가스 플룸 (상부 부상 + 바람 방향 이동 + 난류 와류)
                plume = np.zeros_like(ogi_img)
                for step_p in range(1, 45):
                    px = src_x + wind_vx * step_p + 3.5 * np.sin(0.25 * step_p + i * 0.6)
                    py = src_y - 1.3 * step_p
                    spread = 2.0 + 0.22 * step_p
                    amp = (0.12 + 0.45 * norm_leak) * np.exp(-0.03 * step_p)
                    plume += amp * np.exp(-((x_grid - px)**2 + (y_grid - py)**2) / (2 * spread**2))
                ogi_img += gaussian_filter(plume, sigma=1.2)

            Image.fromarray((np.clip(ogi_img, 0, 1) * 255).astype(np.uint8)).save(
                os.path.join(ogi_dir, f"ogi_{i:04d}.png")
            )

            records.append({
                "step": i,
                "temp_c": round(float(temp_c[i]), 3),
                "delta_t": round(float(delta_t[i]), 3),
                "crack_mm": round(float(crack_length[i]), 3),
                "leak_ml_min": round(float(leak_rate_ml_min[i]), 2),
                "rul": int(rul)
            })

        pd.DataFrame(records).to_csv(os.path.join(ep_dir, "sensor_rul_log.csv"), index=False)
        return ep_dir

if __name__ == "__main__":
    sim = CryogenicMultimodalSimulator(output_dir="./synthetic_cryo_dataset")
    for ep in range(10):  # 10개 수명주기 에피소드(총 1,000 타임스텝 멀티모달 세트) 생성
        sim.generate_episode(episode_id=ep, total_steps=100)
    print("멀티모달 가상 데이터셋 생성 완료.")