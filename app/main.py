"""Application entry point for the facial biometric attendance system."""

import argparse
import logging
import sys

from app import config
from app.screens import campus_entry, class_start, class_end
from app.utils.db import init_db


def setup_logging() -> None:
    """Configure application-wide logging."""
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL),
        format=config.LOG_FORMAT,
    )


def main() -> None:
    setup_logging()
    logger = logging.getLogger(__name__)

    parser = argparse.ArgumentParser(
        description="Multi-Stage Facial Biometric Attendance System"
    )
    parser.add_argument(
        "screen",
        choices=["campus-entry", "class-start", "class-end", "all"],
        help="Which checkpoint screen to launch",
    )
    parser.add_argument(
        "--camera", type=int, default=None,
        help="Override camera index for the selected screen",
    )
    args = parser.parse_args()

    # Ensure database tables exist
    init_db(str(config.DB_PATH))

    screen_map = {
        "campus-entry": (campus_entry.run, config.CAMERA_CAMPUS_ENTRY),
        "class-start": (class_start.run, config.CAMERA_CLASS_START),
        "class-end": (class_end.run, config.CAMERA_CLASS_END),
    }

    if args.screen == "all":
        logger.info("Launching all checkpoint screens sequentially")
        for name, (run_fn, default_cam) in screen_map.items():
            cam = args.camera if args.camera is not None else default_cam
            logger.info("Starting screen: %s (camera %d)", name, cam)
            run_fn(camera_id=cam, db_path=str(config.DB_PATH))
    else:
        run_fn, default_cam = screen_map[args.screen]
        cam = args.camera if args.camera is not None else default_cam
        logger.info("Starting screen: %s (camera %d)", args.screen, cam)
        run_fn(camera_id=cam, db_path=str(config.DB_PATH))


if __name__ == "__main__":
    main()
