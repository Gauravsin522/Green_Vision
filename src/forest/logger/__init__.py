"""
Forest Logger Module

Handles the logging setup using Python's built-in logging module.
Generates a time-stamped log file in the 'logs/' directory.
"""

import logging
import os
from from_root import from_root  # type: ignore
from datetime import datetime

# ⏰ Create a log file name based on the current date and time
LOG_FILE = f'{datetime.now().strftime("%m_%d%Y_%H_%M_%S")}.log'

# 📁 Define the full logs directory path using from_root() for project-wide consistency
logs_path = os.path.join(from_root(), 'logs', LOG_FILE)

# ✅ Ensure the logs directory exists before writing logs
os.makedirs(logs_path, exist_ok=True)

# 📄 Define the full path of the actual log file
LOG_FILE_PATH = os.path.join(logs_path, LOG_FILE)

# 🛠️ Configure logging: file output, format, and logging level
logging.basicConfig(
    filename=LOG_FILE_PATH,
    format='[%(asctime)s] 📝 %(name)s - ⚙️ %(levelname)s - %(message)s',
    level=logging.DEBUG
)
