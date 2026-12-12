from app import (
    app,
    init_db,
    VIDEO_SOURCES,
    ZONES,
    _try_load_ae_model,
    _load_gallery_from_db
)

print("=" * 60)
print("AcuTrack - Cloud Initialization")
print("=" * 60)

print("Initializing database...")
init_db(VIDEO_SOURCES, ZONES)

print("Loading autoencoder...")
_try_load_ae_model()

print("Loading database gallery...")
_load_gallery_from_db()

print("AcuTrack cloud initialization complete.")
