import os
import sys
import numpy as np
import dill  # type: ignore
import yaml
from src.forest.exception import ForestException
from src.forest.logger import logging

def read_yaml_file(file_path: str) -> dict:
    """
    Reads a YAML file and returns its contents as a dictionary.

    Parameters:
    - file_path (str): Path to the YAML file.

    Returns:
    - dict: Parsed YAML content.
    """
    try:
        with open(file_path, 'rb') as yaml_file:
            return yaml.safe_load(yaml_file)
    except Exception as e:
        raise ForestException(e, sys) from e


def write_yaml_file(file_path: str, content: object, replace: bool = False) -> None:
    """
    Writes content to a YAML file. Optionally replaces existing file.

    Parameters:
    - file_path (str): Path to the YAML file.
    - content (object): Data to write.
    - replace (bool): If True, replaces existing file. Default is False.
    """
    try:
        if replace and os.path.exists(file_path):
            os.remove(file_path)

        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        with open(file_path, 'w') as file:
            yaml.dump(content, file)
    except Exception as e:
        raise ForestException(e, sys) from e


def load_object(file_path: str) -> object:
    """
    Loads a Python object from a serialized Dill file.

    Parameters:
    - file_path (str): Path to the Dill file.

    Returns:
    - object: Deserialized Python object.
    """
    logging.info("Entered the load_object method of utils module.")
    try:
        with open(file_path, 'rb') as file_obj:
            obj = dill.load(file_obj)
        logging.info("Exited the load_object method of utils module.")
        return obj
    except Exception as e:
        raise ForestException(e, sys) from e


def save_object(file_path: str, obj: object) -> None:
    """
    Saves a Python object to a file using Dill serialization.

    Parameters:
    - file_path (str): Path to save the object.
    - obj (object): Python object to serialize.
    """
    logging.info("Entered the save_object method of utils module.")
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'wb') as file_obj:
            dill.dump(obj, file_obj)
        logging.info("Exited the save_object method of utils module.")
    except Exception as e:
        raise ForestException(e, sys) from e


def save_numpy_array_data(file_path: str, array: np.ndarray) -> None:
    """
    Saves a NumPy array to a binary file.

    Parameters:
    - file_path (str): Path to save the array.
    - array (np.ndarray): NumPy array to save.
    """
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'wb') as file_obj:
            np.save(file_obj, array)
    except Exception as e:
        raise ForestException(e, sys) from e


def load_numpy_array_data(file_path: str) -> np.ndarray:
    """
    Loads a NumPy array from a binary file.

    Parameters:
    - file_path (str): Path to the saved array file.

    Returns:
    - np.ndarray: Loaded NumPy array.
    """
    try:
        with open(file_path, 'rb') as file_obj:
            return np.load(file_obj)
    except Exception as e:
        raise ForestException(e, sys) from e


def create_directories(path_to_directories: list[str], verbose: bool = True) -> None:
    """
    Creates multiple directories. Logs each creation if verbose is True.

    Parameters:
    - path_to_directories (list[str]): List of directory paths to create.
    - verbose (bool): If True, logs each directory creation.
    """
    for path in path_to_directories:
        os.makedirs(path, exist_ok=True)
        if verbose:
            logging.info(f"Created directory at: {path}")
