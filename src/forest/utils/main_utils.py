import os
import sys
import numpy as np
import dill  # type: ignore
import yaml
from src.forest.exception import ForestException
from src.forest.logger import logging


def read_yaml_file(file_path: str) -> dict:
    """
    📘 Read a YAML configuration file and return its contents.

    Args:
        file_path (str): Path to the YAML file.

    Returns:
        dict: Parsed contents of the YAML file.

    Raises:
        ForestException: If the file cannot be read or parsed.
    """
    try:
        with open(file_path, 'rb') as yaml_file:
            return yaml.safe_load(yaml_file)
    except Exception as e:
        raise ForestException(e, sys) from e


def write_yaml_file(file_path: str, content: object, replace: bool = False) -> None:
    """
    ✍️ Write content to a YAML file. Optionally replaces an existing file.

    Args:
        file_path (str): Destination file path.
        content (object): Data to write (dict, list, etc.).
        replace (bool, optional): If True, deletes and recreates the file. Defaults to False.

    Raises:
        ForestException: If writing fails.
    """
    try:
        # Remove file if replacing
        if replace and os.path.exists(file_path):
            os.remove(file_path)

        # Ensure the directory exists
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        # Dump content into the YAML file
        with open(file_path, 'w') as file:
            yaml.dump(content, file)

    except Exception as e:
        raise ForestException(e, sys) from e


def load_object(file_path: str) -> object:
    """
    🔁 Load a serialized Python object from a Dill file.

    Args:
        file_path (str): Path to the serialized file.

    Returns:
        object: Deserialized Python object.

    Raises:
        ForestException: If loading fails.
    """
    logging.info("📥 Entered `load_object` method in utils module.")
    try:
        with open(file_path, 'rb') as file_obj:
            obj = dill.load(file_obj)
        logging.info("✅ Exited `load_object` successfully.")
        return obj
    except Exception as e:
        raise ForestException(e, sys) from e


def save_object(file_path: str, obj: object) -> None:
    """
    💾 Save a Python object using Dill serialization.

    Args:
        file_path (str): Destination file path.
        obj (object): Object to serialize and store.

    Raises:
        ForestException: If saving fails.
    """
    logging.info("📝 Entered `save_object` method in utils module.")
    try:
        # Ensure the directory exists
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        # Serialize and write object
        with open(file_path, 'wb') as file_obj:
            dill.dump(obj, file_obj)
        logging.info("✅ Exited `save_object` successfully.")
    except Exception as e:
        raise ForestException(e, sys) from e


def save_numpy_array_data(file_path: str, array: np.ndarray) -> None:
    """
    📊 Save a NumPy array to a binary file.

    Args:
        file_path (str): Destination file path.
        array (np.ndarray): Numpy array to be saved.

    Raises:
        ForestException: If saving fails.
    """
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'wb') as file_obj:
            np.save(file_obj, array)
    except Exception as e:
        raise ForestException(e, sys) from e


def load_numpy_array_data(file_path: str) -> np.ndarray:
    """
    📈 Load a NumPy array from a binary file.

    Args:
        file_path (str): Path to the binary `.npy` file.

    Returns:
        np.ndarray: Loaded NumPy array.

    Raises:
        ForestException: If loading fails.
    """
    try:
        with open(file_path, 'rb') as file_obj:
            return np.load(file_obj)
    except Exception as e:
        raise ForestException(e, sys) from e


def create_directories(path_to_directories: list[str], verbose: bool = True) -> None:
    """
    🗂️ Create multiple directories if they don't exist.

    Args:
        path_to_directories (list[str]): List of paths to create.
        verbose (bool, optional): If True, logs each created path. Defaults to True.
    """
    for path in path_to_directories:
        os.makedirs(path, exist_ok=True)
        if verbose:
            logging.info(f"📁 Created directory: {path}")
