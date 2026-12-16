import os
import pandas as pd
from pathlib import Path

def create_dataset_structure(base_path="data/bengaluru_lakes"):
    base_path = Path(base_path)
    (base_path / "images").mkdir(parents=True, exist_ok=True)

    # Metadata for 8 key Bengaluru lakes
    columns = [
        'lake_name', 'lat', 'lon', 'before_year', 'after_year',
        'folder', 'status', 'notes', 'geographic_boundaries'
    ]
    data = [
        [
            'Bellandur Lake', 12.9285, 77.6631, 1990, 2024,
            'bellandur', 'deteriorated',
            'Bengaluru\'s largest lake. Heavy sewage inflow and industrial pollution, famous for foam and fire events.',
            '{"type": "Polygon", "coordinates": [[[77.64, 12.91], [77.68, 12.91], [77.68, 12.94], [77.64, 12.94], [77.64, 12.91]]]}'
        ],
        [
            'Varthur Lake', 12.9418, 77.7471, 1990, 2024,
            'varthur', 'deteriorated',
            'Second largest lake. Suffering from severe encroachment and pollution from the Bellandur-Varthur valley.',
            '{"type": "Polygon", "coordinates": [[[77.72, 12.93], [77.76, 12.93], [77.76, 12.95], [77.72, 12.95], [77.72, 12.93]]]}'
        ],
        [
            'Ulsoor Lake', 12.9822, 77.6166, 1985, 2024,
            'ulsoor', 'maintained',
            'One of the oldest lakes. Managed by the Madras Sappers (Army) and the municipality. Significant recreational center.',
            '{"type": "Polygon", "coordinates": [[[77.60, 12.97], [77.63, 12.97], [77.63, 12.99], [77.60, 12.99], [77.60, 12.97]]]}'
        ],
        [
            'Hebbal Lake', 13.0458, 77.5901, 1985, 2024,
            'hebbal', 'restored',
            'Successfully restored in the early 2000s under the Indo-Norwegian project. Prime bird-watching spot.',
            '{"type": "Polygon", "coordinates": [[[77.57, 13.03], [77.61, 13.03], [77.61, 13.06], [77.57, 13.06], [77.57, 13.03]]]}'
        ],
        [
            'Jakkur Lake', 13.0761, 77.6086, 2000, 2024,
            'jakkur', 'restored',
            'Model for community-led restoration using decentralized sewage treatment and wetland preservation.',
            '{"type": "Polygon", "coordinates": [[[77.59, 13.06], [77.62, 13.06], [77.62, 13.09], [77.59, 13.09], [77.59, 13.06]]]}'
        ],
        [
            'Nagawara Lake', 13.0415, 77.6111, 1995, 2024,
            'nagawara', 'commercialized',
            'Highly commercialized under a private-public partnership (Lumbini Gardens), leading to access issues.',
            '{"type": "Polygon", "coordinates": [[[77.59, 13.03], [77.63, 13.03], [77.63, 13.05], [77.59, 13.05], [77.59, 13.03]]]}'
        ],
        [
            'Agara Lake', 12.9234, 77.6469, 1995, 2024,
            'agara', 'restored',
            'Centrally located lake in HSR Layout. Underwent major rejuvenation and is now a popular park.',
            '{"type": "Polygon", "coordinates": [[[77.63, 12.91], [77.66, 12.91], [77.66, 12.93], [77.63, 12.93], [77.63, 12.91]]]}'
        ],
        [
            'Madiwala Lake', 12.9189, 77.6101, 1990, 2024,
            'madiwala', 'maintained',
            'Critical wetland area. Home to many migratory birds. Faces pressure from rapid urbanization in BTM Layout.',
            '{"type": "Polygon", "coordinates": [[[77.59, 12.90], [77.63, 12.90], [77.63, 12.93], [77.59, 12.93], [77.59, 12.90]]]}'
        ]
    ]
    df = pd.DataFrame(data, columns=columns)
    df.to_csv(base_path / "metadata.csv", index=False)
    print(f"Updated metadata for {len(data)} Bengaluru lakes.")

if __name__ == "__main__":
    create_dataset_structure()
