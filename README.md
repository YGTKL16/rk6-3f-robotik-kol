# RK6-3F — 6 Eksenli & 3 Parmaklı Modüler Robot Kol Dijital İkizi

Referans fiziksel kol ölçülerinden (`~130×96 mm` taban, `Ø95 mm` döner tabla, `151 mm` üçgen kafesli üst kol, `102 mm` / `Ø15.5 mm` delikli ön kol, `40 mm` bilek) türetilmiş **3D baskıya hazır parametrik CAD (CadQuery)** + **NVIDIA Isaac Sim 6.2** + **Unreal Engine 5.8.4** + **Smooth RL (MuJoCo DAgger)** dijital ikizi ve **tarayıcıda doğrudan çalışan etkileşimli 3B Web Stüdyosu**.

## Canlı 3D Web Stüdyosu (GitHub Pages)

- **[RK6-3F Tam Serbest 3D Hareket Stüdyosu](https://ygtkl16.github.io/rk6-3f-robotik-kol/)** — 3B Gizmo sürükleme & döndürme, canlı 6-DOF Damped-LS Jacobian IK, `WASD/QE` 3B uçuş, 3-obje kavrama/bırakma fiziği, özel Quintic rota kaydedici ve Arduino/ESP32 seri çerçeve çıkışı (`RK6-3F_Serbest_Studio.html`)
- **[RK6-3F Kinematik & Parça İnceleyici](https://ygtkl16.github.io/rk6-3f-robotik-kol/RK6-3F_Kinematik.html)** — Montaj aşamaları, patlatılmış görünüm ve parça/kinematik inceleme ekranı

![RK6-3F Serbest 3D Studio](docs/renders/studio_preview.png)

![RK6-3F Tam Montaj](docs/renders/v2/stage07_full_assembly.png)

## Proje Yapısı
- `RK6-3F_Serbest_Studio.html` — Tek dosya, %100 çevrimdışı / GitHub Pages uyumlu serbest 3B hareket stüdyosu (`scripts/build_free_html.py` ile üretilir)
- `RK6-3F_Kinematik.html` — Etkileşimli kinematik & parça inceleyici HTML
- `cad/` — Parametrik CadQuery parçalar (`p01..p10`), detaylı `MG996R` & `SG90` modelleri (`cad/servos.py`), `STEP`/`STL` çıktıları ve `bom_and_inertia.json`
- `robot/` — `rk6_3f.urdf`, `robot/usd/rk6_3f.usda` (OpenUSD Physics Articulation) ve UE5 GLB mesh paketleri (`assets/meshes/ue5/`)
- `control/` — Analitik FK/IK (`kinematics.py`), Pick-and-Place durum makinesi (`pick_and_place.py`), UDP protokolü (`protocol.py`) ve Arduino/ESP32 seri köprüsü (`serial_bridge.py`)
- `rl/` & `colab/` — MuJoCo tabanlı Smooth RL & DAgger eğitim ortamı (`rk6_mujoco_env.py`, `kinematic_env.py`, `policy.py`, `checkpoints/rk6_smooth_policy.pt`) ve Colab paketi
- `isaac_sim/` — Isaac Sim 6.2 PhysX fizik sahnesi + `omni.ui` kontrol penceresi
- `ue5_project/` — Unreal Engine 5.8.4 projesi, otomatik GLB/sahne kurucu ve 60 Hz UDP canlı köprüsü
- `ui/` — Tarayıcı kontrol paneli (`http://127.0.0.1:8765`)
- `scripts/` — Tek komutluk derleme, HTML üretimi ve başlatma betikleri

## Kurulum ve Derleme

```bash
# 1. CAD (STEP/STL), CAD QA, GLB/URDF/OpenUSD ve kinematik/protokol testlerini çalıştır:
./scripts/build_all.sh

# 2. UE 5.8.4 sahnesini (.uasset + /Game/Maps/RK6_Workbench_Twin) otomatik oluştur ve FK parity doğrula:
./scripts/setup_ue5_project.sh
```

## Çalıştırma Modları

1. **Önerilen Çift Motor Modu (Isaac Headless Fizik + UE5 Görsel İkiz + Web Panel):**
   ```bash
   ./scripts/run_twin_isaac_headless_ue5.sh
   ```
2. **Sadece Isaac Sim GUI + Web Panel:**
   ```bash
   ./scripts/run_isaac_gui.sh
   ```
3. **Sadece UE5 + Standalone Python Kinematik Sürücü + Web Panel:**
   ```bash
   ./scripts/run_ue5_standalone.sh
   ```
4. **Isaac Sim Headless Fizik Doğrulama Testi:**
   ```bash
   python3 isaac_sim/run_digital_twin.py --headless --mode verify
   ```

## 3D Baskı Notları
- Malzeme: PLA / PETG (`0.20 mm` katman yüksekliği, `%35` gyroid dolgu, `4` duvar).
- Tüm servo yuvaları `0.20 mm` kenar toleranslıdır (`3× MG996R`, `4× SG90`).
- `p09_finger_jaw.stl` dosyasından **3 adet** basılır; parmak uçlarına yüksek sürtünme için ince silikon/TPU ped eklenmesi önerilir.
