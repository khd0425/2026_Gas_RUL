import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image

IMG_W, IMG_H = 640, 480  # PAUT / OGI 공통 해상도 (고정)
PX_PER_MM = 16.0         # PAUT 표면 영상 스케일 (640px = 40mm, 480px = 30mm)
BG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "ogi_background_clean.png")


def _smooth_noise(rng, h, w, sigma):
    """저주파 난류 텍스처 (0~1 정규화). 작은 격자에서 생성 후 확대하여 빠르게 합성."""
    sh, sw = max(4, int(h / sigma)), max(4, int(w / sigma))
    n = rng.normal(0, 1, (sh, sw)).astype(np.float32)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    return (n - n.min()) / (np.ptp(n) + 1e-8)


class CryogenicMultimodalSimulator:
    """
    PAUT : 누출 부위 금속 표면의 크랙을 위에서 본 영상 (용접부 + 결정립 스페클 + 성장하는 균열)
    OGI  : 첨부 배경(탱크/배관 열화상) 위에 밸브 누출 지점에서 올라오는 가스 플룸 합성
    온도 : 크랙/누출 부위 주변의 국부 온도 (LN2 열충격 사이클)
    """

    def __init__(self, output_dir="./synthetic_cryo_dataset_640x480", bg_path=BG_PATH, seed=42, make_video=True, fps=10):
        self.output_dir = output_dir
        self.rng = np.random.default_rng(seed)
        self.make_video = make_video
        self.fps = fps
        os.makedirs(output_dir, exist_ok=True)

        # OGI 배경: 첨부 이미지를 640x480 흑백으로 변환
        bg = Image.open(bg_path).convert("L").resize((IMG_W, IMG_H), Image.LANCZOS)
        self.ogi_bg = np.asarray(bg, dtype=np.float32) / 255.0

        # 누출 기점: 하단 밸브 스템 (1024x765 원본 기준 약 (398, 578))
        self.src_x = int(398 / 1024 * IMG_W)
        self.src_y = int(578 / 765 * IMG_H)

        self.y_grid, self.x_grid = np.mgrid[0:IMG_H, 0:IMG_W].astype(np.float32)

    # ------------------------------------------------------------------ PAUT
    def _make_crack_paths(self):
        """용접부 중앙에서 양방향으로 뻗는 굴곡형 표면 크랙(+분기). 각 arm은 arc-length 순으로 점 배열."""
        weld_y = IMG_H // 2
        origin = np.array([IMG_W * self.rng.uniform(0.42, 0.58), weld_y + self.rng.uniform(-10, 10)])
        base_angle = np.deg2rad(self.rng.uniform(65, 115))  # 용접선에 대체로 횡방향

        def walk(start, angle, n_px, jitter=0.12):
            pts, p, a = [start], start.copy(), angle
            for _ in range(n_px):
                a += self.rng.normal(0, jitter)
                a = angle + 0.85 * (a - angle) if abs(a - angle) > 0.6 else a  # 과도한 선회 억제 (arm 진행 방향 기준)
                p = p + np.array([np.cos(a), np.sin(a)])
                pts.append(p.copy())
            return np.array(pts)

        max_px = int(10.0 * PX_PER_MM) + 5  # arm당 최대 10mm (총 20mm)
        arms = [walk(origin, base_angle, max_px), walk(origin, base_angle + np.pi, max_px)]

        # 짧은 분기 크랙 (각 arm 중간 지점에서 갈라짐)
        branches = []
        for arm in arms:
            for frac in self.rng.uniform(0.3, 0.8, size=self.rng.integers(1, 3)):
                k = int(frac * max_px)
                ang = base_angle + self.rng.choice([-1, 1]) * self.rng.uniform(0.5, 0.9) + (np.pi if arm is arms[1] else 0)
                branches.append((k, walk(arm[k], ang, int(self.rng.uniform(15, 45)), 0.2)))
        return weld_y, arms, branches

    def _render_paut(self, weld_y, arms, branches, crack_mm, grain_seed_img):
        rng = self.rng
        # 결정립 스페클(레일리 분포 근사) — 프레임마다 약간 변화
        speckle = np.abs(rng.normal(0, 1, (IMG_H // 2, IMG_W // 2)) + 1j * rng.normal(0, 1, (IMG_H // 2, IMG_W // 2)))
        speckle = cv2.resize(speckle.astype(np.float32), (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
        img = 0.16 + 0.07 * speckle + 0.10 * grain_seed_img

        # 용접 비드 및 열영향부(HAZ) 반사 밴드
        d = np.abs(self.y_grid - weld_y)
        img += 0.20 * np.exp(-(d ** 2) / (2 * 14.0 ** 2)) + 0.12 * np.exp(-(d ** 2) / (2 * 40.0 ** 2))

        # 크랙: 길이에 비례해 각 arm의 앞쪽 L/2 만큼 노출
        arm_px = int(np.clip(crack_mm / 2.0 * PX_PER_MM, 2, 10.0 * PX_PER_MM))
        crack = np.zeros((IMG_H, IMG_W), np.float32)
        width = 1 if crack_mm < 9 else 2  # 길이 증가에 따른 개구 확대
        for arm in arms:
            cv2.polylines(crack, [np.round(arm[:arm_px]).astype(np.int32).reshape(-1, 1, 2)], False, 1.0, width, cv2.LINE_AA)
        for k, br in branches:
            if k < arm_px:
                n = min(len(br), arm_px - k)
                cv2.polylines(crack, [np.round(br[:n]).astype(np.int32).reshape(-1, 1, 2)], False, 0.7, 1, cv2.LINE_AA)

        # 크랙 선단 회절 신호 (tip diffraction)
        for arm in arms:
            tx, ty = arm[min(arm_px, len(arm) - 1)]
            cv2.circle(crack, (int(tx), int(ty)), 3, 1.0, -1, cv2.LINE_AA)

        amp = np.clip(0.55 + 0.04 * crack_mm, 0.55, 0.98)
        crack_blur = cv2.GaussianBlur(crack, (0, 0), 1.2)
        halo = cv2.GaussianBlur(crack, (0, 0), 7.0)
        img = img * (1.0 - 0.35 * np.clip(halo * 3, 0, 1)) + amp * crack_blur  # 크랙 주변 음향 감쇠 + 고진폭 반사
        img = cv2.GaussianBlur(img, (0, 0), 0.8)
        return np.clip(img, 0, 1)

    # ------------------------------------------------------------------- OGI
    def _make_plume_state(self):
        tex = (0.25 * _smooth_noise(self.rng, IMG_H, IMG_W, 5) + 0.45 * _smooth_noise(self.rng, IMG_H, IMG_W, 14)
               + 0.30 * _smooth_noise(self.rng, IMG_H, IMG_W, 36))
        return {
            "tex": tex.astype(np.float32),
            "drift": self.rng.uniform(-0.25, 0.25),   # 높이당 횡방향 편향 (풍속 <= 5m/s 모사)
            "phase": self.rng.uniform(0, 2 * np.pi),
        }

    def _render_ogi(self, i, plume_state, leak_rate, temp_c):
        img = self.ogi_bg.copy()
        # 열화상 센서 노이즈 + 프레임 간 미세 게인 변동
        img = img * (1.0 + self.rng.normal(0, 0.004)) + self.rng.normal(0, 0.012, img.shape).astype(np.float32)

        if leak_rate > 0:
            norm = leak_rate / 500.0
            cold = float(np.clip((25.0 - temp_c) / 221.0, 0.0, 1.0))  # 국부 온도가 낮을수록 냉각 가스가 짙게 관측

            dy = self.src_y - self.y_grid
            above = np.clip(dy, 0, None)
            length = 120.0 + 280.0 * np.sqrt(norm)
            xc = (self.src_x + plume_state["drift"] * above
                  + 7.0 * np.sin(above / 45.0 - i * 0.35 + plume_state["phase"]) * (above / 200.0))
            sigma = (4.0 + 0.16 * above) * (1.0 + 0.5 * norm)
            env = np.exp(-((self.x_grid - xc) ** 2) / (2 * sigma ** 2)) * np.exp(-above / length)
            env *= np.clip(dy / 6.0, 0, 1)  # 기점 아래로는 가스 없음

            # 상승 이류하는 난류 텍스처 + 프레임별 보일링
            M = np.float32([[1, 0, 3.0 * np.sin(i * 0.4 + plume_state["phase"])], [0, 1, -4.0 * i]])
            tex = cv2.warpAffine(plume_state["tex"], M, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            tex = 0.85 * tex + 0.15 * _smooth_noise(self.rng, IMG_H, IMG_W, 8)
            density = env * np.clip(2.6 * (tex - 0.3), 0, 1.6)

            strength = 0.55 * norm ** 0.6 * (0.6 + 0.4 * cold)
            img = img * (1.0 - np.clip(strength * density, 0, 0.7))

            # 누출 기점 국부 냉각 (Cold Spot)
            dist2 = (self.x_grid - self.src_x) ** 2 + (self.y_grid - self.src_y) ** 2
            img -= 0.12 * norm * (0.5 + 0.5 * cold) * np.exp(-dist2 / (2 * 9.0 ** 2))

        return np.clip(img, 0, 1)

    # --------------------------------------------------------------- episode
    def generate_episode(self, episode_id=0, total_steps=100):
        ep_dir = os.path.join(self.output_dir, f"episode_{episode_id:03d}")
        paut_dir = os.path.join(ep_dir, "paut")
        ogi_dir = os.path.join(ep_dir, "ogi")
        os.makedirs(paut_dir, exist_ok=True)
        os.makedirs(ogi_dir, exist_ok=True)

        # 1. 크랙/누출 부위 국부 온도 시계열 (LN2 Thermal Cycle: 25°C <-> -196°C 반복 열충격 모사)
        t = np.arange(total_steps)
        cycle_period = self.rng.uniform(18, 25)
        base_temp = -85.5 + 110.5 * np.cos(2 * np.pi * t / cycle_period)
        thermal_shock = np.where((t % int(cycle_period)) < 3, -self.rng.uniform(15, 30), 0.0)
        sensor_drift = np.linspace(0, self.rng.uniform(-1.5, 1.5), total_steps)
        noise = self.rng.normal(0, 0.8, total_steps)

        temp_c = np.clip(base_temp + thermal_shock + sensor_drift + noise, -196.0, 25.0)
        delta_t = np.gradient(temp_c)  # 온도 변화율 (열충격 지표)

        # 2. 물리 기반 균열 성장 (Paris Law 근사)
        crack_length = np.zeros(total_steps)
        crack_length[0] = self.rng.uniform(0.5, 1.2)  # 초기 미세 결함 (mm)
        critical_crack = 10.0

        C_paris = self.rng.uniform(1.5e-4, 2.5e-4)
        m_paris = 3.0

        failure_step = total_steps - 1
        for i in range(1, total_steps):
            stress_factor = max(1.0, abs(delta_t[i]) * 0.35)
            with np.errstate(over='ignore', invalid='ignore'):
                da = C_paris * (stress_factor * np.sqrt(np.pi * crack_length[i - 1])) ** m_paris
                da = np.clip(da, 0, 1e3)
            crack_length[i] = crack_length[i - 1] + da + self.rng.uniform(0.01, 0.04)
            crack_length[i] = min(crack_length[i], critical_crack * 2.0)
            if crack_length[i] >= critical_crack and failure_step == total_steps - 1:
                failure_step = i

        # 3. OGI 가스 누출률 (균열이 임계치의 55%를 넘으면 미세 누출 시작 -> 10~500 mL/min)
        leak_onset_crack = 5.5
        leak_rate_ml_min = np.zeros(total_steps)
        for i in range(total_steps):
            if crack_length[i] > leak_onset_crack:
                ratio = np.clip((crack_length[i] - leak_onset_crack) / (critical_crack - leak_onset_crack), 0.0, 1.0)
                leak_rate_ml_min[i] = np.clip(10.0 + 490.0 * (ratio ** 1.6), 10.0, 500.0)

        weld_y, arms, branches = self._make_crack_paths()
        grain_img = _smooth_noise(self.rng, IMG_H, IMG_W, 6)  # 고정 결정립 구조
        plume_state = self._make_plume_state()

        writer = None
        if self.make_video:
            writer = cv2.VideoWriter(os.path.join(ep_dir, "ogi.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (IMG_W, IMG_H))

        records = []
        for i in range(total_steps):
            rul = max(0, failure_step - i)

            paut_img = self._render_paut(weld_y, arms, branches, crack_length[i], grain_img)
            Image.fromarray((paut_img * 255).astype(np.uint8)).save(os.path.join(paut_dir, f"paut_{i:04d}.png"))

            ogi_u8 = (self._render_ogi(i, plume_state, leak_rate_ml_min[i], temp_c[i]) * 255).astype(np.uint8)
            Image.fromarray(ogi_u8).save(os.path.join(ogi_dir, f"ogi_{i:04d}.png"))
            if writer is not None:
                writer.write(cv2.cvtColor(ogi_u8, cv2.COLOR_GRAY2BGR))

            records.append({
                "step": i,
                "temp_c": round(float(temp_c[i]), 3),
                "delta_t": round(float(delta_t[i]), 3),
                "crack_mm": round(float(crack_length[i]), 3),
                "leak_ml_min": round(float(leak_rate_ml_min[i]), 2),
                "rul": int(rul)
            })

        if writer is not None:
            writer.release()
        pd.DataFrame(records).to_csv(os.path.join(ep_dir, "sensor_rul_log.csv"), index=False)
        return ep_dir


if __name__ == "__main__":
    sim = CryogenicMultimodalSimulator(output_dir="./synthetic_cryo_dataset_640x480")
    for ep in range(10):  # 10개 수명주기 에피소드(총 1,000 타임스텝 멀티모달 세트) 생성
        sim.generate_episode(episode_id=ep, total_steps=100)
    print("멀티모달 가상 데이터셋 생성 완료 (PAUT/OGI 640x480).")
