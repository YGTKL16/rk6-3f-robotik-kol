# RK6-3F 6-Eksen + 3 Parmaklı Modüler Robot Kol — Tasarım Spesifikasyonu

## 1. Genel Mimari
RK6-3F, referans parçalardaki boyutlara sadık kalınarak **6 serbestlik dereceli (6-DOF) eklemli masaüstü robot kol** ve **120° simetrik tek-servo senkronize 3 parmaklı tutucu** olarak tasarlanmıştır. Tüm parçalar **0.2 mm 3D baskı toleransı** ile parametrik CadQuery olarak üretilmiştir; aynı link orijinleri OpenUSD (`rk6_3f.usda`), URDF (`rk6_3f.urdf`), Isaac Sim 6.2 ve Unreal Engine 5.8.4 dijital ikizleri arasında birebir paylaşılır.

## 2. Kinematik Zincir ve Eklem Parametreleri
Sıfır pozu (`q = [0, 0, 0, 0, 0, 0]`) tüm kolun `+Z` ekseni boyunca dikey yukarı baktığı konfigürasyondur. Home pozu `q_home = [0°, 28°, 68°, 0°, 84°, 0°]` çalışma masasına dik (`-Z`) kavrama yönündedir.

| Eklem | Tip | Ebeveyn → Çocuk | Ofset (mm) | Eksen | Limit (°) | Aktüatör |
|---|---|---|---|---|---|---|
| `j1_waist_yaw` | Revolute | `base_link → turntable_link` | `(0, 0, 50.0)` | `+Z` | `[-170, +170]` | MG996R |
| `j2_shoulder_pitch` | Revolute | `turntable_link → upper_arm_link` | `(0, 0, 38.0)` | `+Y` | `[-95, +95]` | MG996R |
| `j3_elbow_pitch` | Revolute | `upper_arm_link → forearm_link` | `(0, 0, 115.0)` | `+Y` | `[-130, +130]` | MG996R |
| `j4_forearm_roll` | Revolute | `forearm_link → wrist_pitch_link` | `(0, 0, 86.0)` | `+Z` | `[-170, +170]` | SG90 |
| `j5_wrist_pitch` | Revolute | `wrist_pitch_link → wrist_roll_link` | `(0, 0, 34.0)` | `+Y` | `[-110, +110]` | SG90 |
| `j6_wrist_roll` | Revolute | `wrist_roll_link → gripper_palm_link` | `(0, 0, 34.0)` | `+Z` | `[-180, +180]` | SG90 |
| `j_gripper_cam` | Revolute | `gripper_palm_link → cam_hub_link` | `(0, 0, 25.5)` | `+Z` | `[0, +90]` | SG90 (S7) |
| `j7_finger_1/2/3` | Revolute | `gripper_palm_link → finger_i_link` | `R=23.0, Z=22.0 @ 0°/120°/240°` | `-Y_local` | `[0, +36]` | Senkron Kam |

- **TCP ofseti (`gripper_palm_link` içinde)**: `(0, 0, 67.5 mm)`
- **Tutucu açıklığı**: `0°` açıkken `61.6 mm` iç ped açıklığı → `35°` kapalıda `11.5 mm` iç açıklık (`32 mm` küp / `Ø34 mm` silindir / `Ø36 mm` disk için optimum ~20° dik temas).

## 3. Üretim Listesi (BOM) ve Kütle Özeti
*(PLA %35 dolgu + 4 duvar efektif yoğunluk faktörü `0.55 × 1240 kg/m³` ile hesaplanmıştır)*

| Parça | Adet | Bbox (mm) | Hacim (cm³) | Tahmini Kütle (g) |
|---|---:|---|---:|---:|
| `p01_base_housing` | 1 | `130.1 × 96.4 × 45.0` | 198.32 | 135.25 |
| `p01b_base_bottom_plate` | 1 | `129.8 × 95.8 × 3.5` | 32.72 | 22.32 |
| `p02_turntable_shoulder` | 1 | `94.9 × 95.0 × 56.0` | 156.47 | 106.71 |
| `p03_upper_arm_truss` | 1 | `36.0 × 82.9 × 153.0` | 109.90 | 74.95 |
| `p04_forearm_housing` | 1 | `39.0 × 30.0 × 98.0` | 71.62 | 48.85 |
| `p05_wrist_pitch_bracket` | 1 | `28.0 × 53.3 × 47.2` | 24.93 | 17.00 |
| `p06_wrist_roll_carrier` | 1 | `36.0 × 20.0 × 39.0` | 14.41 | 9.83 |
| `p07_gripper_palm_base` | 1 | `58.2 × 60.0 × 28.2` | 46.40 | 31.65 |
| `p07b_gripper_palm_cap` | 1 | `55.3 × 57.0 × 4.0` | 4.79 | 3.26 |
| `p08_central_cam_hub` | 1 | `31.2 × 33.2 × 10.2` | 4.25 | 2.90 |
| `p09_finger_jaw` | 3 | `28.8 × 11.0 × 53.5` | 5.92 (×3) | 4.04 (×3) |
| **Donanım: MG996R Servo** | 3 | `40.7 × 19.7 × 42.9` | — | 55.0 (×3) |
| **Donanım: SG90 Servo** | 4 | `22.5 × 12.2 × 22.7` | — | 9.0 (×4) |
| **Toplam Robot Kol Kütlesi** | — | — | — | **665.8 g** (464.8 g PLA + 201.0 g Servo) |

## 4. Çift Motor Haberleşme Mimarisi
- **UDP 9900 (Telemetri, 60 Hz)**: Isaac Sim (veya standalone web driver) → UE5 & Web Dashboard (`joints_deg`, `tcp_pos_m`, `props`, `mode`, `phase`).
- **UDP 9901 (Komut)**: Web Dashboard / İstemci → Isaac Sim (`set_mode`, `set_joints`, `set_ik`, `reset`).
- **Seri Port (`ArduinoSerialBridge`)**: `S,p1,p2,p3,p4,p5,p6,pg\n` (`0..180°` PWM formatında gerçek Arduino/ESP32 sürücüsüne hazır).
