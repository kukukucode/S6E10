"""Frozen row-local delay transforms; raw features and missingness are preserved."""
from .audit import FEATURES
from .features import raw_features

VARIANTS = ('raw', 'delay_structure')
ADDED_FEATURES = ('arrival_minus_departure', 'departure_delayed',
                  'arrival_delayed', 'arrival_delay_missing')


def delay_features(fit, valid, test, variant):
    if variant not in VARIANTS:
        raise ValueError('Unknown delay variant')
    frames = raw_features(fit, valid, test)
    if variant == 'raw':
        return frames
    for frame in frames:
        departure = frame[f'f{FEATURES.index("Departure Delay in Minutes"):02d}']
        arrival = frame[f'f{FEATURES.index("Arrival Delay in Minutes"):02d}']
        values = (arrival - departure,
                  departure.gt(0).astype('float32').mask(departure.isna()),
                  arrival.gt(0).astype('float32').mask(arrival.isna()),
                  arrival.isna().astype('int8'))
        # Missing delays must not silently become "no delay".
        for i, value in enumerate(values, start=len(FEATURES)):
            frame[f'f{i:02d}'] = value
    return frames
