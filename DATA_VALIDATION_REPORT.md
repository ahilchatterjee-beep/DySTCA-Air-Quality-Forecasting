# Data checks for the manuscript revision

The verification run used the two CSVs identified by SHA-256 in [the experiment manifest](EXPERIMENT_MANIFEST.json). The CSV pipeline builds samples directly from timestamp and station keys. Window selection applies to features, labels and station histories together.

| Data | Training windows | Validation windows | Test windows | Stations | Input hours | Forecast hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Delhi | 5,998 | 1,094 | 1,095 | 6 | 168 | 24 |
| Greece | 30,500 | 6,383 | 6,386 | 31 | 168 | 24 |

Delhi has 8,760 hourly timestamps. The chronological partition excludes 191 window origins at each boundary. Feature and target scalers use training windows only. The PM₂.₅ series for Anand Vihar, Connaught Place and Rohini coincide, as do the series for Dwarka, IGI Airport and Okhla Phase III. The six locations have distinct meteorological histories. These two target profiles limit inference about spatial generalization.

Greek observations are split chronologically before within-split interpolation from three-hourly timestamps to hourly values. The validation and test targets include interpolated values. The scaler fits use training observations only. Annual and seasonal conclusions should account for this resampling. The source wind field in m/s is converted to km/h.

The test suite checks both endpoints of each partition, tensor shapes and raw wind alignment. Older serialized caches are optional legacy artifacts. The revised runner uses the CSVs independently of those caches.

