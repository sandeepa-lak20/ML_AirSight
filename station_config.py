
# ==================================================
# AirSight - Beijing Station Configuration
# ==================================================
#
# Historical station coordinates.
#
# Source:
# A Hybrid Spatiotemporal Deep Model Based on
# CNN and LSTM for Air Pollution Prediction (2022)
# https://doi.org/10.3390/su14095104
#
# Coordinate format: (latitude, longitude)
#
# These coordinates are used to request gridded
# API estimates, not direct station measurements.
# ==================================================

STATION_COORDINATES = {
    "Aotizhongxin": (39.982, 116.397),
    "Changping": (40.217, 116.230),
    "Dingling": (40.292, 116.220),
    "Dongsi": (39.929, 116.417),
    "Guanyuan": (39.929, 116.339),
    "Gucheng": (39.914, 116.184),
    "Huairou": (40.328, 116.628),
    "Nongzhanguan": (39.937, 116.461),
    "Shunyi": (40.127, 116.655),
    "Tiantan": (39.886, 116.407),
    "Wanliu": (39.987, 116.287),
    "Wanshouxigong": (39.878, 116.352),
}


def get_station_coordinates(station):

    if station not in STATION_COORDINATES:
        raise ValueError(
            f"Unsupported station: {station}"
        )

    return STATION_COORDINATES[station]
