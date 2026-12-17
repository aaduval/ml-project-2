"""Table formats shared by the label builder, the dataset and the evaluation (see report/6_results_guide.md#terms).

Label table: data/v2/labels_elev5/<station>/<YYYY-MM-DD>.parquet, one row per second of the UTC day (86,400 rows).

    station          str      station name, e.g. "ACRAS1-8"
    t                int64    frame time: UNIX seconds (UTC) at which the station heard the sound
    label            int8     POSITIVE (1), NEGATIVE (0) or DONT_CARE (-1)
    passage_id       int32    passage of the nearest propeller aircraft that makes the frame positive, -1 if none
    prop_dist_m      float32  slant range at emission time to the nearest airborne propeller aircraft (NaN if none)
    prop_elev_deg    float32  angle above the horizon of the aircraft of passage_id, else of the nearest propeller
    any_dist_m       float32  same for the nearest aircraft of any class
    jet_dist_m       float32  same for jets
    heli_dist_m      float32  same for helicopters
    unknown_dist_m   float32  same for aircraft of unknown type
    ground_ignored   bool     negative frame that would be don't-care if objects on the ground counted

Passage table: data/v2/labels_elev5/<station>/<YYYY-MM-DD>_passages.parquet, one row per passage.

    station          str
    passage_id       int32    unique within the station-day
    icao24           str      aircraft address
    type_designator  str      ICAO type designator (may be null if filled from a description only)
    description      str      ICAO Doc 8643 description code, e.g. "L1T"
    engine           str      "piston", "turboprop" or "electric"
    start_t, end_t   int64    first and last positive frame time (inclusive), UNIX seconds
    duration_s       int32    end_t - start_t + 1
    min_dist_m       float32  closest slant range during the passage
    elev_closest_deg float32  angle above the horizon at that moment
    truncated        bool     the passage touches the start or the end of the day

Aircraft table (audit): data/v2/derived/aircraft/<YYYY-MM-DD>.parquet, one row per aircraft and station heard
during the day within 12 km horizontally (LabelConfig.consider_radius_m). Never committed (aircraft addresses).

    station          str
    icao24           str      aircraft address
    adsb_type_code   str      most frequent type code sent over ADS-B (null if none)
    type_designator  str      designator after lookup (Doc 8643, else OpenSky)
    description      str      ICAO Doc 8643 description code, e.g. "L1T" (null if not found)
    cls              str      "propeller", "jet", "helicopter" or "unknown"
    engine           str      "piston", "turboprop" or "electric" for propeller aircraft, else null
    type_source      str      "adsb", "opensky_type", "opensky_class" or "none" (aircraft_types.SOURCE_*)
    min_dist_m       float64  closest slant range at emission time during the day
    min_dist_air_m   float64  same, airborne positions only (NaN if always on the ground)
    heard_s          int64    seconds of the day at which the aircraft is placed (any distance)

Detections table (model output, input of the evaluation): columns station (str), t (int64), probability (float).
"""

POSITIVE, NEGATIVE, DONT_CARE = 1, 0, -1

LABEL_COLUMNS = (
    "station",
    "t",
    "label",
    "passage_id",
    "prop_dist_m",
    "prop_elev_deg",
    "any_dist_m",
    "jet_dist_m",
    "heli_dist_m",
    "unknown_dist_m",
    "ground_ignored",
)
PASSAGE_COLUMNS = (
    "station",
    "passage_id",
    "icao24",
    "type_designator",
    "description",
    "engine",
    "start_t",
    "end_t",
    "duration_s",
    "min_dist_m",
    "elev_closest_deg",
    "truncated",
)
AIRCRAFT_COLUMNS = (
    "station",
    "icao24",
    "adsb_type_code",
    "type_designator",
    "description",
    "cls",
    "engine",
    "type_source",
    "min_dist_m",
    "min_dist_air_m",
    "heard_s",
)
DETECTION_COLUMNS = ("station", "t", "probability")
