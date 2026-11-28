"""Kit and fixture tables for taskspec, copied from the contestant pack so nothing outside classical/ is read
at run time: fasteners/manifest.json (13 parts), fixture/fixture_v3.json (7 seats), cell/cell.json (fixture
nominal pose), variation.NEAREST_MARGIN. All lengths in mm unless named _m; fixture-local xy in mm.
"""
from __future__ import annotations

# part id -> kind, nominal thread size M, shank diameter d, length L, head height, across flats af,
# hole (nut bore / washer inner diameter), outer diameter od (washer), thickness t, volume (m3).
PARTS: dict[str, dict] = {
    'bolt_m16x50': {'kind': 'bolt', 'm': 16, 'd': 16.0, 'L': 50.0, 'head': 10.0, 'af': 24.0, 'vol': 1.3506720370144269e-05},
    'bolt_m24x70': {'kind': 'bolt', 'm': 24, 'd': 24.0, 'L': 70.0, 'head': 15.0, 'af': 36.0, 'vol': 4.370114477095258e-05},
    'bolt_m30x100': {'kind': 'bolt', 'm': 30, 'd': 30.0, 'L': 100.0, 'head': 18.7, 'af': 46.0, 'vol': 9.490373532744971e-05},
    'nut_m24': {'kind': 'nut', 'm': 24, 'af': 36.0, 't': 21.5, 'hole': 24.0, 'vol': 1.5643124184423482e-05},
    'nut_m30': {'kind': 'nut', 'm': 30, 'af': 46.0, 't': 25.6, 'hole': 30.0, 'vol': 3.0943432321609676e-05},
    'nut_m36': {'kind': 'nut', 'm': 36, 'af': 55.0, 't': 31.0, 'hole': 36.0, 'vol': 5.319270146594983e-05},
    'washer_m33': {'kind': 'washer', 'm': 33, 'hole': 34.0, 'od': 60.0, 't': 5.0, 'vol': 9.593588329578878e-06},
    'nut_m12': {'kind': 'nut', 'm': 12, 'af': 18.0, 't': 10.8, 'hole': 12.0, 'vol': 1.989409780364766e-06},
    'nut_m16': {'kind': 'nut', 'm': 16, 'af': 24.0, 't': 14.8, 'hole': 16.0, 'vol': 4.786632351201268e-06},
    'nut_m20': {'kind': 'nut', 'm': 20, 'af': 30.0, 't': 18.0, 'hole': 20.0, 'vol': 9.09465618040512e-06},
    'washer_m12': {'kind': 'washer', 'm': 12, 'hole': 13.0, 'od': 24.0, 't': 2.5, 'vol': 7.988114701933952e-07},
    'washer_m16': {'kind': 'washer', 'm': 16, 'hole': 17.0, 'od': 30.0, 't': 3.0, 'vol': 1.4390382494368315e-06},
    'washer_m20': {'kind': 'washer', 'm': 20, 'hole': 21.0, 'od': 37.0, 't': 3.0, 'vol': 2.1856423919119326e-06},
}

# seat id -> kind (tray | hole | pocket), size (bore diameter or pocket across flats), mouth chamfer, depth,
# fixture-local centre xy, the kit part it is made for.
SEATS: dict[str, dict] = {
    'tray': {'kind': 'tray', 'xy': (-73.5, 0.0), 'half': (47.5, 111.0)},
    'bore_m24': {'kind': 'hole', 'size': 28.0, 'chamfer': 8.0, 'depth': 75.0, 'xy': (7.2, 86.0), 'part': 'bolt_m24x70'},
    'bore_m16': {'kind': 'hole', 'size': 20.0, 'chamfer': 8.0, 'depth': 55.0, 'xy': (7.2, 3.5), 'part': 'bolt_m16x50'},
    'bore_m30': {'kind': 'hole', 'size': 35.0, 'chamfer': 8.0, 'depth': 105.0, 'xy': (7.2, -82.5), 'part': 'bolt_m30x100'},
    'hex_m30': {'kind': 'pocket', 'size': 51.0, 'chamfer': 4.0, 'depth': 13.0, 'xy': (77.35, 77.5), 'part': 'nut_m30'},
    'hex_m36': {'kind': 'pocket', 'size': 60.0, 'chamfer': 4.0, 'depth': 15.0, 'xy': (77.35, -5.0), 'part': 'nut_m36'},
    'hex_m24': {'kind': 'pocket', 'size': 41.0, 'chamfer': 4.0, 'depth': 10.0, 'xy': (77.35, -82.5), 'part': 'nut_m24'},
}

FIXTURE_NOMINAL = (0.594, 0.009, -90.0)  # world x, y (m), yaw (deg)
NEAREST_MARGIN = 0.03  # m, variation.NEAREST_MARGIN: a 'nearest' phrasing is used only with this lead
REFERENCE_ORIGIN = (0.66, 0.15)  # task-file fixture origin; the engine shifts spawns to FIXTURE_NOMINAL
