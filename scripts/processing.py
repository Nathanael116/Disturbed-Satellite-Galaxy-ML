import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import logging
import multiprocessing
import tqdm
tqdm.tqdm = lambda *args, **kwargs: iter(args[0])

# Project logging setup
from src.config import LoggerConfig
from src.utils import setup_global_logger


def process_snapshot(snapshot_id: int) -> None:
    """Process a single snapshot in a worker process.

    Each subprocess must reinitialize the global logger to ensure
    correct handler configuration (especially for file rotation).

    Args:
        snapshot_id: Snapshot index identifier.
    """
    # IMPORTANT: reinitialize logger inside subprocess
    setup_global_logger(LoggerConfig())

    from src.core import DataPackaging  # Local import to avoid multiprocessing issues

    pack = DataPackaging()
    snapshot_name = f"snapshot_{snapshot_id:03d}"

    logging.info("%s: start", snapshot_name)

    try:
        pack.get_data(f"data/{snapshot_name}")
        logging.info("%s: completed successfully", snapshot_name)

    except Exception as exc:
        logging.error(
            "%s: failed - %s",
            snapshot_name,
            str(exc),
            exc_info=True,
        )


if __name__ == "__main__":
    """Entry point for batch snapshot processing.

    This script performs:
    - Parallel feature extraction using multiprocessing
    - Progress tracking via tqdm
    - Centralized logging (console + rotating file)

    Notes:
        - Logger is initialized once in the main process
        - Each worker process reinitializes logger independently
        - tqdm is driven by imap for non-blocking progress updates
    """

    # Initialize global logger (main process)
    logger = setup_global_logger(LoggerConfig())

    # Parallel configuration
    cpu_count = multiprocessing.cpu_count()
    process_num = min(cpu_count, 8)

    # Task definition
    snapshot_ids = list(range(0, 2))
    total_tasks = len(snapshot_ids)

    logging.info(
        "Start multiprocessing: workers=%d, tasks=%d",
        process_num,
        total_tasks,
    )

    # Multiprocessing with progress bar
    from tqdm import tqdm as main_tqdm
    with multiprocessing.Pool(processes=process_num) as pool:
        for _ in main_tqdm(
            pool.imap(process_snapshot, snapshot_ids),
            total=total_tasks,
            desc="Processing snapshots",
            unit="snapshot",
            colour="cyan"
        ):
            pass

    logging.info("All snapshot processing completed")