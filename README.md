# TransReliant – T410 Feeder Bus Reliability and Delay Prediction System

## 1. Project Overview

TransReliant is an operational monitoring and decision-support system developed for the RapidKL T410 feeder bus route. It integrates GTFS Static, GTFS-Realtime, GPS-derived stop observations, weather information and nominal MRT departure information.

The system supports:
- Live vehicle-position collection and GPS-to-stop matching.
- Next-stop bus arrival delay prediction using a trained HistGradientBoostingRegressor.
- Recursive multi-stop arrival forecasting.
- Historical bus reliability assessment.
- Empirical MRT transfer-risk estimation.
- Operational and analytical visualisation through a Streamlit dashboard.

The application uses Python for data collection and processing, SQLite for persistent storage, a saved scikit-learn model for prediction, and Streamlit for the dashboard.

## 2. System Requirements

- Windows 10 or Windows 11.
- Python installed and accessible through the `py` launcher.
- Internet connection for live GTFS and weather data collection.
- The submitted SQLite database and trained model.
- Python packages listed in `requirements.txt`.

The trained model was serialized using **scikit-learn 1.7.2**. Keep this version to maintain compatibility with the saved model.

## 3. Project Structure

```text
TransReliant_sourcecode/
├── config/
│   └── settings.py
├── data/
│   ├── models/
│   │   └── t410_next_stop_histgradientboosting_final.joblib
│   ├── processed/
│   │   ├── t410_next_stop_delay_training_dataset.csv
│   │   ├── mrt_taman_connaught_dated_nominal_timetable.csv
│   │   ├── mrt_taman_connaught_station_offsets.csv
│   │   ├── t410_rolling_origin_evaluation_rows.csv
│   │   └── reliability and supporting analytical datasets
│   └── transit_reliant.db
├── src/
│   ├── dashboard/
│   ├── data_collection/
│   ├── historical/
│   ├── prediction/
│   └── transfer_risk/
├── database.py
├── check_live_setup.py
├── run_live_system.py
├── run_live_system.bat
├── start_transreliant.bat
├── requirements.txt
└── README.md
```

The database and model are supplied as runtime assets. The processed datasets are included as supporting data and reproducibility materials. The application does not retrain the model during normal operation.

## 4. Installation

Open PowerShell in the extracted project root directory.

Install the dependencies:

```powershell
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

Use the same Python installation for dependency installation and application startup.

## 5. Pre-Startup Verification

Before starting the application, run the read-only setup check:

```powershell
py check_live_setup.py
```

The check verifies the Python/scikit-learn version, the presence of the model and database, and the availability of important database records used by the live system.

Resolve any reported errors before starting the application. Warnings may indicate that live observations or optional operational coverage are not yet available.

## 6. Running TransReliant

### 6.1 Start the complete system

Double-click:

`start_transreliant.bat`

Alternatively, run it from PowerShell:

```powershell
.\start_transreliant.bat
```

This batch file opens two command windows:
1. **TransReliant Live Services** – runs `run_live_system.py`.
2. **TransReliant Dashboard** – launches the Streamlit dashboard.

Keep both windows open while using the system. The live services window must remain open for continuous data collection, matching, forecasting and transfer-risk calculation.

### 6.2 What the live supervisor does

The live supervisor automatically coordinates the background processes. No separate manual startup of the collector or GPS matcher is required.

It manages:
- GTFS Static feed refresh (default 04:00 Malaysia time).
- Live weather collection and scheduled historical weather refresh.
- Continuous GTFS-Realtime vehicle-position collection.
- Continuous causal GPS-to-stop matching.
- Recursive bus arrival forecasting when new matched operational observations become available.
- Empirical transfer-risk calculation after forecast generation.
- Restarting collector or matcher workers if they unexpectedly exit.

The collector interval defaults to 30 seconds. The live matcher polls for new observations at a 2-second interval.

### 6.3 Start live services without the dashboard

If only the background services are required, double-click:

`run_live_system.bat`

Alternatively:

```powershell
py run_live_system.py
```

To launch the dashboard separately in another PowerShell window:

```powershell
py -m streamlit run src/dashboard/dashboard.py
```

### 6.4 Stop the system

Press `Ctrl + C` in the **TransReliant Live Services** window to stop the live supervisor and its managed workers. Stop the dashboard separately if it was launched in another window.

Windows must remain awake and connected to the internet for continuous collection and scheduled refreshes.

## 7. Database and Model

### SQLite database

The primary operational database is:

`data/transit_reliant.db`

It stores the operational records used by the dashboard and live processing components, including vehicle observations, static GTFS information, matched stop observations, weather records, forecasts, residual calibration data, nominal MRT departure opportunities and transfer-risk estimates.

**Do not delete or replace the supplied database when running the submitted system.** It contains the existing operational data and configuration required by the application.

### Database module

`database.py` is a required application module. It provides the shared SQLite database access layer, schema definitions and database operations used by the collector and other system components. It is not merely an optional script for creating an empty database.

The submitted `data/transit_reliant.db` is the populated database used by the application. Do not run database-initialisation or reset operations against it unless you intentionally want to modify the database.

### Trained model

The saved model is located at:

`data/models/t410_next_stop_histgradientboosting_final.joblib`

The live prediction component loads this trained HistGradientBoosting pipeline. Model training is not performed during normal application startup.

## 8. Analytical Components

### 8.1 Next-stop delay prediction

The trained HistGradientBoostingRegressor predicts the arrival delay at the immediate next scheduled stop using the 20-feature input configuration. Numerical and categorical preprocessing is incorporated into the saved model pipeline.

### 8.2 Recursive bus arrival forecasting

The prediction engine propagates predicted delay information across subsequent scheduled stops to produce a multi-stop forecast. Recursive forecasts are distinct from one-step predictions and may accumulate prediction error over longer horizons.

### 8.3 Historical reliability assessment

The reliability component calculates Schedule Adherence (SA), Travel-Time Consistency (TC), On-Time Performance (OTP) and Delay Consistency (DC), which are combined into a composite Reliability Index.

Sample-sufficiency checks are used to flag assessments with inadequate observations. The Reliability Index is a comparative score, not a probability.

### 8.4 Empirical MRT transfer-risk estimation

The transfer-risk component uses historical forecast residuals, predicted bus arrival information, configured walking-time assumptions and nominal MRT departure opportunities to estimate transfer risk.

The estimates use nominal frequency-derived train departure opportunities rather than live MRT train tracking. They should be interpreted as empirical decision-support estimates, not verified passenger-level missed-connection probabilities.

## 9. Data Sources and Limitations

The system uses GTFS Static, GTFS-Realtime, GPS-derived vehicle observations, weather information and nominal MRT timetable information.

Important limitations include:
- The implementation focuses on the T410 feeder bus route.
- GPS-derived arrival times are estimates and are not independently verified physical arrival measurements.
- GPS matching coverage depends on the availability and quality of vehicle-position observations.
- Recursive forecasts may accumulate errors across subsequent stops.
- The Reliability Index is a comparative score rather than a probability.
- Transfer-risk estimates depend on historical residual calibration, nominal MRT departure assumptions and configured walking-time assumptions.
- The system does not use live MRT vehicle tracking or passenger-level ground-truth missed-connection records.

TransReliant is intended to support operational monitoring and decision-making. It does not automatically control bus dispatch or guarantee successful passenger transfers.

## 10. Logs and Troubleshooting

Runtime logs are written to the `logs/` directory. Important files include:
- `live_supervisor.log`
- `collector.log`
- `gps_matcher_live.log`

If the system does not start:
1. Confirm that dependencies were installed using the same Python interpreter used to launch the system.
2. Run `py check_live_setup.py` and review any errors.
3. Confirm that `data/transit_reliant.db` and the trained model file exist.
4. Review the terminal output and files under `logs/`.
5. Confirm that the computer has an active internet connection for external data collection.

Do not replace the supplied database or model when troubleshooting ordinary startup issues.
