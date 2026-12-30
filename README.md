# KIB4014 combined dashboard

## Install and run (Windows)
From this folder, create/activate a venv if needed, then:
`python -m pip install -r requirements.txt`
`streamlit run app.py`

## Modes
- Historical datasets: upload `stance_preprocessed.zip` for static RMS and gyroscope-magnitude SD; other ZIPs can be inspected and previewed.
- Live sensor: run on the Windows laptop with Bluetooth enabled and the XIAO MG24 advertising as `XIAO_MG24_Sensor_02`. The live receiver uses service 1841, notify FFF1, write FFF2, and the `im02` 5-sample/180-byte packet format from the supplied firmware.
- Live recording is saved to `recordings/live_imu_recording.csv`.

## Important
The historical static analysis expects cleaned filtered channels `ax_filtered` ... `gz_filtered` and `time_s`. The live recorder saves raw `ax` ... `gz`; apply the team's agreed filtering/calibration pipeline before comparing live recordings with preprocessed results.
The [2,8) second static window is provisional and must be verified against event labels/observation notes.
